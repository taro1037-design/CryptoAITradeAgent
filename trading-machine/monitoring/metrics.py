"""Metrics, health, and reporting (Phase 12).

Two principles shape what is measured:

* **Near-misses, not just failures.** How close we came to each limit is what makes
  calibration visible. A limit never approached protects nothing; one approached
  constantly is about to fire. Both are invisible in a system that records only
  breaches.

* **Distributions, not point estimates.** Performance is reported with its
  uncertainty. A single Sharpe number is the least informative summary of the
  available evidence and it systematically overstates (ADR-013).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum, unique
from typing import Any

import numpy as np

from core.domain.enums import TradingState
from core.domain.portfolio import Portfolio
from core.domain.trading import TradeRecord

__all__ = ["HealthReport", "HealthStatus", "MetricsRegistry", "PerformanceSnapshot"]


@unique
class HealthStatus(StrEnum):
    OK = "OK"
    DEGRADED = "DEGRADED"
    UNHEALTHY = "UNHEALTHY"

    @property
    def is_tradeable(self) -> bool:
        return self is HealthStatus.OK


@dataclass
class MetricsRegistry:
    """Counters, gauges, and bounded histograms."""

    _counters: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _gauges: dict[str, float] = field(default_factory=dict)
    _histograms: dict[str, deque[float]] = field(
        default_factory=lambda: defaultdict(lambda: deque(maxlen=10_000))
    )

    def increment(self, name: str, amount: int = 1, **labels: str) -> None:
        self._counters[self._key(name, labels)] += amount

    def gauge(self, name: str, value: float, **labels: str) -> None:
        self._gauges[self._key(name, labels)] = value

    def observe(self, name: str, value: float, **labels: str) -> None:
        self._histograms[self._key(name, labels)].append(value)

    @staticmethod
    def _key(name: str, labels: dict[str, str]) -> str:
        if not labels:
            return name
        rendered = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{rendered}}}"

    def counter(self, name: str, **labels: str) -> int:
        return self._counters.get(self._key(name, labels), 0)

    def histogram(self, name: str, **labels: str) -> dict[str, float]:
        values = np.array(self._histograms.get(self._key(name, labels), ()), dtype=np.float64)
        if len(values) == 0:
            return {}
        return {
            "count": float(len(values)),
            "mean": float(np.mean(values)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": dict(sorted(self._counters.items())),
            "gauges": dict(sorted(self._gauges.items())),
            "histograms": {
                name: self.histogram(name)
                for name in sorted(self._histograms)
                if self._histograms[name]
            },
        }


@dataclass(frozen=True, slots=True)
class PerformanceSnapshot:
    """Live performance. Every metric is downside- or drawdown-aware."""

    equity: Decimal
    cash: Decimal
    unrealized_pnl: Decimal
    realized_pnl: Decimal
    fees_paid: Decimal
    funding_paid: Decimal
    peak_equity: Decimal
    drawdown: Decimal
    gross_exposure: Decimal
    net_exposure: Decimal
    leverage: Decimal
    open_positions: int
    trade_count: int
    win_rate: float
    profit_factor: float
    expectancy: float
    sharpe: float
    sortino: float
    is_reportable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "equity": str(self.equity),
            "cash": str(self.cash),
            "unrealized_pnl": str(self.unrealized_pnl),
            "realized_pnl": str(self.realized_pnl),
            "fees_paid": str(self.fees_paid),
            "funding_paid": str(self.funding_paid),
            "peak_equity": str(self.peak_equity),
            "drawdown": f"{float(self.drawdown):.4%}",
            "gross_exposure": str(self.gross_exposure),
            "net_exposure": str(self.net_exposure),
            "leverage": f"{float(self.leverage):.2f}x",
            "open_positions": self.open_positions,
            "trade_count": self.trade_count,
            "win_rate": round(self.win_rate, 4),
            "profit_factor": round(self.profit_factor, 4),
            "expectancy": round(self.expectancy, 6),
            "sharpe": round(self.sharpe, 4),
            "sortino": round(self.sortino, 4),
            # Below ~30 trades the ratios are dominated by noise. The flag exists so
            # the reporting layer can refuse to present them as if they were results.
            "is_reportable": self.is_reportable,
        }


def build_performance(
    portfolio: Portfolio,
    trades: list[TradeRecord],
    *,
    equity_curve: list[tuple[int, Decimal]] | None = None,
    starting_cash: Decimal | None = None,
    periods_per_year: float = 8760.0,
) -> PerformanceSnapshot:
    from research.backtesting.metrics import compute_metrics

    curve = equity_curve or [(int(portfolio.ts), portfolio.equity)]
    start = starting_cash if starting_cash is not None else portfolio.peak_equity
    metrics = compute_metrics(
        curve, trades, starting_cash=start or Decimal(1), periods_per_year=periods_per_year
    )
    return PerformanceSnapshot(
        equity=portfolio.equity,
        cash=portfolio.cash,
        unrealized_pnl=portfolio.unrealized_pnl,
        realized_pnl=portfolio.realized_pnl,
        fees_paid=portfolio.fees_paid,
        funding_paid=portfolio.funding_paid,
        peak_equity=portfolio.peak_equity,
        drawdown=portfolio.drawdown,
        gross_exposure=portfolio.gross_exposure,
        net_exposure=portfolio.net_exposure,
        leverage=portfolio.leverage,
        open_positions=portfolio.position_count,
        trade_count=metrics.trade_count,
        win_rate=metrics.win_rate,
        profit_factor=metrics.profit_factor,
        expectancy=metrics.expectancy,
        sharpe=metrics.sharpe,
        sortino=metrics.sortino,
        is_reportable=metrics.is_reportable,
    )


@dataclass
class HealthReport:
    """Component health. ``status`` gates trading."""

    components: dict[str, HealthStatus] = field(default_factory=dict)
    details: dict[str, str] = field(default_factory=dict)

    def record(self, component: str, status: HealthStatus, detail: str = "") -> None:
        self.components[component] = status
        if detail:
            self.details[component] = detail

    @property
    def status(self) -> HealthStatus:
        """The worst component's status. Health does not average out."""
        if not self.components:
            return HealthStatus.OK
        if any(s is HealthStatus.UNHEALTHY for s in self.components.values()):
            return HealthStatus.UNHEALTHY
        if any(s is HealthStatus.DEGRADED for s in self.components.values()):
            return HealthStatus.DEGRADED
        return HealthStatus.OK

    @property
    def unhealthy(self) -> tuple[str, ...]:
        return tuple(
            sorted(k for k, v in self.components.items() if v is not HealthStatus.OK)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "tradeable": self.status.is_tradeable,
            "components": {k: v.value for k, v in sorted(self.components.items())},
            "details": dict(sorted(self.details.items())),
            "unhealthy": list(self.unhealthy),
        }


def assess_health(
    *,
    trading_state: TradingState,
    data_staleness_ns: int,
    max_staleness_ns: int,
    clock_drift_ns: int,
    max_drift_warn_ns: int,
    max_drift_halt_ns: int,
    venue_reachable: bool,
    reconciliation_clean: bool,
    open_inflight_orders: int,
    model_degraded: bool = False,
) -> HealthReport:
    """Assess system health from the signals that gate trading."""
    report = HealthReport()

    report.record(
        "trading_state",
        HealthStatus.OK if trading_state is TradingState.ACTIVE else HealthStatus.DEGRADED,
        f"state={trading_state.value}",
    )

    if data_staleness_ns > max_staleness_ns:
        report.record(
            "market_data", HealthStatus.UNHEALTHY,
            f"stale by {data_staleness_ns / 1e9:.1f}s",
        )
    elif data_staleness_ns > max_staleness_ns // 2:
        report.record("market_data", HealthStatus.DEGRADED, "approaching staleness deadline")
    else:
        report.record("market_data", HealthStatus.OK)

    drift = abs(clock_drift_ns)
    if drift > max_drift_halt_ns:
        # A system that does not know what time it is cannot honour a time-boxed order.
        report.record("clock", HealthStatus.UNHEALTHY, f"drift {drift / 1e9:.2f}s")
    elif drift > max_drift_warn_ns:
        report.record("clock", HealthStatus.DEGRADED, f"drift {drift / 1e9:.2f}s")
    else:
        report.record("clock", HealthStatus.OK)

    report.record(
        "venue",
        HealthStatus.OK if venue_reachable else HealthStatus.UNHEALTHY,
        "" if venue_reachable else "venue unreachable",
    )
    report.record(
        "reconciliation",
        HealthStatus.OK if reconciliation_clean else HealthStatus.UNHEALTHY,
        "" if reconciliation_clean else "state does not match the venue",
    )
    report.record(
        "orders",
        HealthStatus.OK if open_inflight_orders == 0 else HealthStatus.DEGRADED,
        f"{open_inflight_orders} in flight" if open_inflight_orders else "",
    )
    # A degraded model is never unhealthy: the system is designed to run without it.
    report.record(
        "models",
        HealthStatus.DEGRADED if model_degraded else HealthStatus.OK,
        "advisory unavailable; running deterministic baseline" if model_degraded else "",
    )
    return report
