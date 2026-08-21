"""Walk-forward validation.

Three **disjoint, ordered** windows per fold (FinRL's separation, VectorBT's
splitters):

    |--train--|--validate--|--trade--|

* ``train``    — fit parameters and models. Fitting only.
* ``validate`` — select among candidates. Selection only.
* ``trade``    — measure. Never seen before it is traded.

Four leakage controls, each corresponding to a known failure:

1. Windows are disjoint and ordered. No overlap, no shuffling.
2. Selection uses ``validate`` only. Choosing by ``trade`` performance is choosing
   the test set, and it is the most common way ML research overstates.
3. A **purge gap** separates windows, sized to the feature warm-up, so a feature
   computed at the start of one window cannot read the end of the previous one.
4. ``trade`` results are the only reported out-of-sample performance.

Fold-to-fold *dispersion* is a primary output, not a footnote: a strategy whose
performance varies wildly across folds has not been validated, it has been sampled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import numpy as np

from core.domain.market import Candle

__all__ = ["Fold", "WalkForwardResult", "expanding_folds", "rolling_folds", "run_walk_forward"]


@dataclass(frozen=True, slots=True)
class Fold:
    """One train/validate/trade split, as index ranges."""

    index: int
    train: tuple[int, int]
    validate: tuple[int, int]
    trade: tuple[int, int]
    purge_bars: int

    def __post_init__(self) -> None:
        # Overlap here would silently leak; assert rather than trust construction.
        if self.train[1] > self.validate[0]:
            raise ValueError(f"fold {self.index}: train overlaps validate")
        if self.validate[1] > self.trade[0]:
            raise ValueError(f"fold {self.index}: validate overlaps trade")

    def slice(self, candles: Sequence[Candle], window: str) -> Sequence[Candle]:
        start, end = getattr(self, window)
        return candles[start:end]

    def describe(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "train": list(self.train),
            "validate": list(self.validate),
            "trade": list(self.trade),
            "purge_bars": self.purge_bars,
        }


def rolling_folds(
    n_bars: int,
    *,
    train_bars: int,
    validate_bars: int,
    trade_bars: int,
    purge_bars: int = 0,
    max_folds: int | None = None,
) -> list[Fold]:
    """Fixed-width windows rolled forward. Each fold sees a constant history length."""
    folds: list[Fold] = []
    span = train_bars + purge_bars + validate_bars + purge_bars + trade_bars
    if span > n_bars:
        return folds
    start = 0
    index = 0
    while start + span <= n_bars:
        train_end = start + train_bars
        validate_start = train_end + purge_bars
        validate_end = validate_start + validate_bars
        trade_start = validate_end + purge_bars
        trade_end = trade_start + trade_bars
        folds.append(
            Fold(
                index=index,
                train=(start, train_end),
                validate=(validate_start, validate_end),
                trade=(trade_start, trade_end),
                purge_bars=purge_bars,
            )
        )
        start += trade_bars
        index += 1
        if max_folds is not None and len(folds) >= max_folds:
            break
    return folds


def expanding_folds(
    n_bars: int,
    *,
    initial_train_bars: int,
    validate_bars: int,
    trade_bars: int,
    purge_bars: int = 0,
    max_folds: int | None = None,
) -> list[Fold]:
    """Anchored windows that grow. Each fold sees all history to date."""
    folds: list[Fold] = []
    index = 0
    train_end = initial_train_bars
    while True:
        validate_start = train_end + purge_bars
        validate_end = validate_start + validate_bars
        trade_start = validate_end + purge_bars
        trade_end = trade_start + trade_bars
        if trade_end > n_bars:
            break
        folds.append(
            Fold(
                index=index,
                train=(0, train_end),
                validate=(validate_start, validate_end),
                trade=(trade_start, trade_end),
                purge_bars=purge_bars,
            )
        )
        train_end = trade_end
        index += 1
        if max_folds is not None and len(folds) >= max_folds:
            break
    return folds


@dataclass
class WalkForwardResult:
    """Per-fold out-of-sample results plus their dispersion."""

    folds: list[Fold] = field(default_factory=list)
    trade_metrics: list[dict[str, Any]] = field(default_factory=list)
    validate_metrics: list[dict[str, Any]] = field(default_factory=list)
    selected_params: list[dict[str, Any]] = field(default_factory=list)
    equity_curve: list[tuple[int, Decimal]] = field(default_factory=list)

    @property
    def fold_count(self) -> int:
        return len(self.folds)

    def metric_series(self, name: str) -> list[float]:
        return [float(m.get(name, 0.0)) for m in self.trade_metrics]

    def aggregate(self, name: str) -> dict[str, float]:
        """Distribution of one metric across folds. Never a single number."""
        values = np.array(self.metric_series(name), dtype=np.float64)
        if len(values) == 0:
            return {}
        return {
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "p05": float(np.percentile(values, 5)),
            "p95": float(np.percentile(values, 95)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "positive_folds": int((values > 0).sum()),
            "fold_count": len(values),
        }

    @property
    def consistency(self) -> float:
        """Fraction of folds with a positive out-of-sample Sortino.

        Consistency across folds is the signal. The *mean* across folds is much
        weaker evidence than it appears, because one exceptional fold can carry it.
        """
        values = self.metric_series("sortino")
        if not values:
            return 0.0
        return sum(1 for v in values if v > 0) / len(values)

    def summary(self) -> dict[str, Any]:
        return {
            "folds": self.fold_count,
            "consistency": round(self.consistency, 4),
            "sortino": self.aggregate("sortino"),
            "max_drawdown": self.aggregate("max_drawdown"),
            "total_return": self.aggregate("total_return"),
            "trade_count": self.aggregate("trade_count"),
            "sufficient_folds": self.fold_count >= 8,
        }


def run_walk_forward(
    candles: Sequence[Candle],
    folds: Sequence[Fold],
    *,
    fit_and_select: Callable[[Sequence[Candle], Sequence[Candle]], dict[str, Any]],
    evaluate: Callable[[Sequence[Candle], dict[str, Any]], dict[str, Any]],
) -> WalkForwardResult:
    """Execute a walk-forward run.

    ``fit_and_select`` receives ``(train, validate)`` and returns the chosen
    parameters. It never sees the trade window. ``evaluate`` then measures those
    parameters on the trade window.

    The signature is what enforces the discipline: there is no argument through
    which the trade window could reach selection.
    """
    result = WalkForwardResult(folds=list(folds))
    for fold in folds:
        train = fold.slice(candles, "train")
        validate = fold.slice(candles, "validate")
        trade = fold.slice(candles, "trade")
        if not train or not validate or not trade:
            continue
        params = fit_and_select(train, validate)
        result.selected_params.append(params)
        result.validate_metrics.append(evaluate(validate, params))
        result.trade_metrics.append(evaluate(trade, params))
    return result
