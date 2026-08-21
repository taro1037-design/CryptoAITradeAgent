"""Monte Carlo and robustness testing.

A strategy that survives walk-forward has passed one path through history.
Robustness testing asks how much of that survival was luck.

The output is always a **distribution** — median, IQR, 5th/95th percentile, worst
case. Point estimates are not reportable output: a dashboard showing a single Sharpe
is showing the least informative summary of the available evidence, and it
systematically overstates (ADR-013).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import numpy as np

from core.domain.trading import TradeRecord

__all__ = [
    "Distribution",
    "RobustnessReport",
    "block_bootstrap_returns",
    "bootstrap_trades",
    "parameter_neighbourhood",
]


@dataclass(frozen=True, slots=True)
class Distribution:
    """A metric's distribution across resamples or configurations."""

    name: str
    values: tuple[float, ...]

    @property
    def median(self) -> float:
        return float(np.median(self.values)) if self.values else 0.0

    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.values else 0.0

    @property
    def p05(self) -> float:
        return float(np.percentile(self.values, 5)) if self.values else 0.0

    @property
    def p25(self) -> float:
        return float(np.percentile(self.values, 25)) if self.values else 0.0

    @property
    def p75(self) -> float:
        return float(np.percentile(self.values, 75)) if self.values else 0.0

    @property
    def p95(self) -> float:
        return float(np.percentile(self.values, 95)) if self.values else 0.0

    @property
    def worst(self) -> float:
        return float(np.min(self.values)) if self.values else 0.0

    @property
    def best(self) -> float:
        return float(np.max(self.values)) if self.values else 0.0

    @property
    def excludes_zero_at_95(self) -> bool:
        """Whether the 5th percentile is above zero.

        The honest bar for "this sample is distinguishable from noise". Most
        candidates fail it, which is the suite working.
        """
        return self.p05 > 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.name,
            "median": round(self.median, 6),
            "mean": round(self.mean, 6),
            "p05": round(self.p05, 6),
            "p25": round(self.p25, 6),
            "p75": round(self.p75, 6),
            "p95": round(self.p95, 6),
            "worst": round(self.worst, 6),
            "best": round(self.best, 6),
            "samples": len(self.values),
            "excludes_zero_at_95": self.excludes_zero_at_95,
        }


def bootstrap_trades(
    trades: Sequence[TradeRecord],
    *,
    n_samples: int = 1000,
    starting_cash: Decimal = Decimal(100_000),
    seed: int = 42,
) -> dict[str, Distribution]:
    """Resample the trade sequence with replacement.

    Answers: how much of the realised result depended on the particular *order* and
    *selection* of trades that happened to occur? A strategy whose bootstrapped
    return distribution straddles zero has not demonstrated an edge, however good
    the single realised path looked.
    """
    if not trades:
        return {}
    rng = np.random.default_rng(seed)
    pnls = np.array([float(t.net_pnl) for t in trades], dtype=np.float64)
    start = float(starting_cash)

    returns: list[float] = []
    drawdowns: list[float] = []
    for _ in range(n_samples):
        sample = rng.choice(pnls, size=len(pnls), replace=True)
        equity = start + np.cumsum(sample)
        returns.append((equity[-1] - start) / start if start else 0.0)
        peaks = np.maximum.accumulate(np.concatenate([[start], equity]))
        with np.errstate(divide="ignore", invalid="ignore"):
            dd = np.where(peaks > 0, (peaks - np.concatenate([[start], equity])) / peaks, 0.0)
        drawdowns.append(float(np.nanmax(dd)))

    return {
        "total_return": Distribution("total_return", tuple(returns)),
        "max_drawdown": Distribution("max_drawdown", tuple(drawdowns)),
    }


def block_bootstrap_returns(
    returns: Sequence[float],
    *,
    block_size: int = 20,
    n_samples: int = 1000,
    seed: int = 42,
) -> Distribution:
    """Resample contiguous blocks, preserving serial dependence.

    Plain bootstrap destroys autocorrelation and so overstates confidence for any
    series with momentum or volatility clustering — which is every financial series.
    Block resampling is the honest version.
    """
    values = np.asarray(returns, dtype=np.float64)
    if len(values) < block_size or block_size <= 0:
        return Distribution("block_bootstrap_return", ())
    rng = np.random.default_rng(seed)
    n_blocks = len(values) // block_size

    totals: list[float] = []
    for _ in range(n_samples):
        starts = rng.integers(0, len(values) - block_size, size=n_blocks)
        sample = np.concatenate([values[s : s + block_size] for s in starts])
        totals.append(float(np.prod(1.0 + sample) - 1.0))
    return Distribution("block_bootstrap_return", tuple(totals))


def parameter_neighbourhood(
    base_params: dict[str, float],
    evaluate: Callable[[dict[str, float]], float],
    *,
    perturbation: float = 0.15,
    steps: int = 2,
) -> dict[str, Any]:
    """Perturb each parameter and measure the response.

    A sharp peak in parameter space is an overfit: the neighbouring configurations
    would have been chosen just as plausibly, and they perform far worse. Smooth
    degradation is what a real effect looks like.
    """
    base_score = evaluate(base_params)
    neighbourhood: list[float] = [base_score]
    per_param: dict[str, list[float]] = {}

    for name, value in base_params.items():
        scores: list[float] = []
        for step in range(-steps, steps + 1):
            if step == 0:
                continue
            factor = 1.0 + perturbation * step / steps
            perturbed = dict(base_params)
            perturbed[name] = value * factor
            score = evaluate(perturbed)
            scores.append(score)
            neighbourhood.append(score)
        per_param[name] = scores

    dist = Distribution("neighbourhood_score", tuple(neighbourhood))
    degradation = (
        (base_score - dist.median) / abs(base_score) if base_score not in (0, 0.0) else 0.0
    )
    return {
        "base_score": base_score,
        "distribution": dist.to_dict(),
        "per_parameter": per_param,
        "relative_degradation": round(degradation, 6),
        # A base that towers over its neighbourhood is a spike, not a plateau.
        "is_sharp_peak": degradation > 0.5,
    }


@dataclass
class RobustnessReport:
    """Aggregated robustness evidence and the gates it must clear."""

    distributions: dict[str, Distribution] = field(default_factory=dict)
    sweeps: dict[str, dict[str, Any]] = field(default_factory=dict)
    neighbourhood: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add_sweep(self, name: str, metric: str, values: Sequence[float]) -> None:
        self.sweeps[name] = Distribution(metric, tuple(values)).to_dict()

    @property
    def gates(self) -> dict[str, bool]:
        """The promotion gates. All must hold."""
        ret = self.distributions.get("total_return")
        return {
            "bootstrap_excludes_zero": bool(ret and ret.excludes_zero_at_95),
            "not_a_sharp_peak": not self.neighbourhood.get("is_sharp_peak", False),
            "survives_pessimistic_fills": all(
                sweep.get("worst", 0.0) > -1.0 for sweep in self.sweeps.values()
            ),
        }

    @property
    def passed(self) -> bool:
        return all(self.gates.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "gates": self.gates,
            "distributions": {k: v.to_dict() for k, v in self.distributions.items()},
            "sweeps": self.sweeps,
            "neighbourhood": self.neighbourhood,
            "notes": self.notes,
        }
