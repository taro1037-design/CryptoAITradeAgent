"""Risk-adjusted performance metrics.

Every metric is downside-aware or drawdown-aware. Raw return appears only as a
descriptive field, never as an objective: an optimiser handed raw return finds
unbounded risk, reliably (TESTING_STRATEGY.md sec. 5).

Nothing here establishes profitability. These measure a realised sample under stated
assumptions; whether the sample generalises is a separate question no metric answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np
from numpy.typing import NDArray

from core.domain.trading import TradeRecord

__all__ = ["PerformanceMetrics", "compute_metrics", "max_drawdown"]

FloatArray = NDArray[np.float64]
HOURS_PER_YEAR = 8760.0


def _returns_from_equity(equity: FloatArray) -> FloatArray:
    if len(equity) < 2:
        return np.array([], dtype=np.float64)
    prior = equity[:-1]
    # A zero or negative equity point makes a percentage return meaningless; treat
    # it as zero rather than emitting an infinity that poisons every downstream stat.
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(prior > 0, np.diff(equity) / prior, 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def max_drawdown(equity: FloatArray) -> tuple[float, int, int]:
    """Return ``(max_drawdown_fraction, peak_index, trough_index)``."""
    if len(equity) == 0:
        return 0.0, 0, 0
    running_peak = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns = np.where(running_peak > 0, (running_peak - equity) / running_peak, 0.0)
    drawdowns = np.nan_to_num(drawdowns, nan=0.0, posinf=0.0, neginf=0.0)
    trough = int(np.argmax(drawdowns))
    peak = int(np.argmax(equity[: trough + 1])) if trough > 0 else 0
    return float(drawdowns[trough]), peak, trough


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """A realised sample's risk-adjusted characteristics."""

    total_return: float
    annualised_return: float
    volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    max_drawdown_duration_bars: int
    win_rate: float
    profit_factor: float
    expectancy: float
    trade_count: int
    avg_win: float
    avg_loss: float
    largest_win: float
    largest_loss: float
    total_fees: float
    exposure_fraction: float
    var_95: float
    cvar_95: float
    bars: int

    @property
    def is_reportable(self) -> bool:
        """Whether the sample is large enough to say anything at all.

        Below ~30 trades the metrics are dominated by noise. Reporting a Sharpe from
        four trades is not a result, and the flag exists so the reporting layer can
        refuse to present one as if it were.
        """
        return self.trade_count >= 30

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_return": round(self.total_return, 6),
            "annualised_return": round(self.annualised_return, 6),
            "volatility": round(self.volatility, 6),
            "sharpe": round(self.sharpe, 4),
            "sortino": round(self.sortino, 4),
            "calmar": round(self.calmar, 4),
            "max_drawdown": round(self.max_drawdown, 6),
            "max_drawdown_duration_bars": self.max_drawdown_duration_bars,
            "win_rate": round(self.win_rate, 4),
            "profit_factor": round(self.profit_factor, 4),
            "expectancy": round(self.expectancy, 6),
            "trade_count": self.trade_count,
            "avg_win": round(self.avg_win, 6),
            "avg_loss": round(self.avg_loss, 6),
            "largest_win": round(self.largest_win, 6),
            "largest_loss": round(self.largest_loss, 6),
            "total_fees": round(self.total_fees, 6),
            "exposure_fraction": round(self.exposure_fraction, 4),
            "var_95": round(self.var_95, 6),
            "cvar_95": round(self.cvar_95, 6),
            "bars": self.bars,
            "is_reportable": self.is_reportable,
        }


def compute_metrics(
    equity_curve: list[tuple[int, Decimal]],
    trades: list[TradeRecord],
    *,
    starting_cash: Decimal,
    periods_per_year: float = HOURS_PER_YEAR,
    total_fees: Decimal = Decimal(0),
    bars_in_position: int = 0,
) -> PerformanceMetrics:
    equity = np.array([float(v) for _, v in equity_curve], dtype=np.float64)
    returns = _returns_from_equity(equity)
    start = float(starting_cash)
    final = float(equity[-1]) if len(equity) else start

    total_return = (final - start) / start if start > 0 else 0.0
    volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    annualised_vol = volatility * float(np.sqrt(periods_per_year))
    mean_return = float(np.mean(returns)) if len(returns) else 0.0
    annualised_return = mean_return * periods_per_year

    sharpe = annualised_return / annualised_vol if annualised_vol > 0 else 0.0

    downside = returns[returns < 0]
    downside_vol = (
        float(np.std(downside, ddof=1)) * float(np.sqrt(periods_per_year))
        if len(downside) > 1
        else 0.0
    )
    sortino = annualised_return / downside_vol if downside_vol > 0 else 0.0

    dd, peak_idx, trough_idx = max_drawdown(equity)
    calmar = annualised_return / dd if dd > 0 else 0.0

    pnls = [float(t.net_pnl) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))

    var_95 = float(np.percentile(returns, 5)) if len(returns) else 0.0
    tail = returns[returns <= var_95] if len(returns) else np.array([])
    cvar_95 = float(np.mean(tail)) if len(tail) else 0.0

    return PerformanceMetrics(
        total_return=total_return,
        annualised_return=annualised_return,
        volatility=annualised_vol,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=dd,
        max_drawdown_duration_bars=max(0, trough_idx - peak_idx),
        win_rate=len(wins) / len(pnls) if pnls else 0.0,
        # An infinite profit factor (no losses at all) is a small-sample artefact,
        # not a discovery. Cap it so it cannot dominate an objective function.
        profit_factor=(
            gross_win / gross_loss if gross_loss > 0 else (10.0 if gross_win > 0 else 0.0)
        ),
        expectancy=float(np.mean(pnls)) if pnls else 0.0,
        trade_count=len(trades),
        avg_win=float(np.mean(wins)) if wins else 0.0,
        avg_loss=float(np.mean(losses)) if losses else 0.0,
        largest_win=max(wins) if wins else 0.0,
        largest_loss=min(losses) if losses else 0.0,
        total_fees=float(total_fees),
        exposure_fraction=bars_in_position / len(equity) if len(equity) else 0.0,
        var_95=var_95,
        cvar_95=cvar_95,
        bars=len(equity),
    )


def objective_score(metrics: PerformanceMetrics, *, min_trades: int = 30) -> float:
    """A composite selection objective. Higher is better.

    Shaped after Freqtrade's ``MultiMetricHyperOptLoss``. The low-trade-count
    penalty is the load-bearing part: an optimiser left alone finds a configuration
    with four trades and a spectacular Sharpe, and it does so reliably. Penalising
    thin samples is a direct structural defence against fitting noise.
    """
    if metrics.trade_count == 0:
        return -1e6

    base = metrics.sortino if metrics.sortino != 0 else metrics.sharpe
    drawdown_penalty = 1.0 / (1.0 + metrics.max_drawdown * 10.0)
    profit_factor_term = float(np.log(max(metrics.profit_factor, 0.01) + 1.0))
    trade_penalty = min(1.0, metrics.trade_count / min_trades)

    return base * drawdown_penalty * profit_factor_term * trade_penalty
