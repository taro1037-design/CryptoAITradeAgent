"""The trading kernel.

One kernel serves RESEARCH, PAPER, and LIVE (ADR-002). Everything above the venue
port is identical object code; only the venue adapter, the data source, and the
clock are substituted.

**Wiring-time coherence is validated at construction** (Lumibot's rule): a
historical data source paired with a live venue, or a TestClock paired with a real
adapter, raises here rather than producing plausible nonsense at run time.

The message topology is what makes the risk gate unbypassable. The kernel registers
the risk engine as the sole publisher of risk verdicts and the execution engine as
the sole publisher of order events, so nothing else can reach those endpoints.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from core.clock import Clock, LiveClock, TestClock
from core.configuration import AppConfig
from core.domain.enums import Environment, TradingState
from core.domain.identifiers import InstrumentId
from core.domain.market import Instrument
from core.domain.portfolio import Portfolio
from core.domain.primitives import UnixNanos
from core.events import InMemoryEventStore, MessageBus
from core.state import Cache
from execution.broker.engine import ExecutionEngine
from execution.broker.port import VenuePort
from execution.reconciliation.reconciler import Reconciler
from monitoring.metrics import MetricsRegistry, assess_health, build_performance
from risk.kill_switch import KillSwitch, ProtectionRegistry, TriggerReason
from risk.limits import RiskEngine

__all__ = ["Kernel", "KernelWiringError"]

logger = logging.getLogger(__name__)


class KernelWiringError(RuntimeError):
    """An incoherent component combination, caught at construction.

    Incoherent wiring must fail loudly rather than produce results that look
    plausible and are not.
    """


@dataclass
class Kernel:
    """Owns lifecycle, wiring, and the environment context."""

    config: AppConfig
    venue: VenuePort
    clock: Clock

    cache: Cache = field(init=False)
    bus: MessageBus = field(init=False)
    event_store: InMemoryEventStore = field(init=False)
    risk_engine: RiskEngine = field(init=False)
    execution_engine: ExecutionEngine = field(init=False)
    reconciler: Reconciler = field(init=False)
    kill_switch: KillSwitch = field(init=False)
    protections: ProtectionRegistry = field(init=False)
    metrics: MetricsRegistry = field(init=False)

    _started: bool = field(default=False, init=False)
    _reconciled: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._validate_wiring()

        self.event_store = InMemoryEventStore()
        self.bus = MessageBus(self.event_store)
        self.cache = Cache(staleness_deadline_ns=self.config.data.staleness_deadline_ns)
        self.metrics = MetricsRegistry()

        self.protections = ProtectionRegistry(self.clock, self.bus)
        self.kill_switch = KillSwitch(clock=self.clock, bus=self.bus)
        self.risk_engine = RiskEngine(
            self.config.risk,
            self.clock,
            bus=self.bus,
            protections=self.protections,
            environment=self.config.environment,
        )
        self.execution_engine = ExecutionEngine(
            self.venue, self.cache, self.clock, bus=self.bus
        )
        self.reconciler = Reconciler(
            self.cache,
            self.clock,
            bus=self.bus,
            position_tolerance=self.config.execution.position_mismatch_tolerance,
            inflight_timeout_ns=self.config.execution.inflight_timeout_ns,
        )
        self.cache.set_cash(self.config.starting_cash, self.config.quote_currency)

    def _validate_wiring(self) -> None:
        """Refuse incoherent combinations at construction."""
        environment = self.config.environment

        if environment is Environment.LIVE:
            if not self.config.live_trading_enabled:
                raise KernelWiringError(
                    "LIVE requires live_trading_enabled=true; live trading is never "
                    "enabled implicitly"
                )
            if self.venue.is_simulated:
                raise KernelWiringError(
                    "LIVE paired with a simulated venue. This would report fills that "
                    "never happened as if they were real."
                )
            if isinstance(self.clock, TestClock):
                raise KernelWiringError(
                    "LIVE paired with a TestClock. Live trading against a clock that "
                    "does not advance would leave every time-boxed order frozen."
                )
        elif not self.venue.is_simulated:
            raise KernelWiringError(
                f"{environment.value} paired with a live venue. Only LIVE may reach "
                "a real exchange."
            )

        if environment is Environment.RESEARCH and isinstance(self.clock, LiveClock):
            raise KernelWiringError(
                "RESEARCH paired with a LiveClock. Research must be driven by its "
                "data, or results are not reproducible."
            )
        if environment is Environment.PAPER and isinstance(self.clock, TestClock):
            raise KernelWiringError(
                "PAPER paired with a TestClock. Paper trading exists to exercise real "
                "data timing; a test clock would defeat its purpose."
            )

    # --- lifecycle -----------------------------------------------------------------
    def add_instrument(self, instrument: Instrument) -> None:
        self.cache.add_instrument(instrument)

    async def start(self) -> bool:
        """Start the kernel. Returns False if reconciliation is not clean.

        **Trading is not enabled until reconciliation completes.** A system that
        starts trading before it knows its position is placing orders against a
        fictional portfolio.
        """
        if self._started:
            return self._reconciled

        mass_status = await self.venue.mass_status()
        report = self.reconciler.reconcile(mass_status)
        self._reconciled = report.is_clean
        self._started = True

        if not report.is_clean:
            self.kill_switch.halt(
                TriggerReason.RECONCILIATION_MISMATCH,
                f"{len(report.mismatches)} unreconciled discrepancies",
            )
            self.risk_engine.set_trading_state(TradingState.HALTED)
            logger.error("startup reconciliation failed: %s", report.mismatches)
            return False

        server_time = await self.venue.server_time()
        if server_time is not None:
            drift = int(self.clock.timestamp_ns()) - int(server_time)
            self.metrics.gauge("clock_drift_ns", float(drift))
            if abs(drift) > self.config.risk.max_clock_drift_halt_ns:
                self.risk_engine.set_trading_state(TradingState.HALTED)
                return False

        self.risk_engine.set_trading_state(TradingState.ACTIVE)
        return True

    async def stop(self, *, cancel_open_orders: bool = True) -> dict[str, Any]:
        """Shut down, optionally cancelling resting orders.

        Residual exposure is reported rather than silently abandoned: whatever
        executed is still exposure, and the next start must be able to find it.
        """
        cancelled = 0
        if cancel_open_orders:
            cancelled = await self.execution_engine.flatten_all()
        residual = [
            {
                "instrument": str(p.instrument_id),
                "side": p.side.value,
                "quantity": str(p.quantity),
                "economics_proven": p.economics_proven,
            }
            for p in self.cache.open_positions()
        ]
        await self.venue.close()
        return {
            "cancelled_orders": cancelled,
            "residual_positions": residual,
            "trading_state": self.risk_engine.trading_state.value,
        }

    # --- introspection -------------------------------------------------------------
    @property
    def reconciled(self) -> bool:
        """Whether local state matches the venue. Nothing may trade before it does."""
        return self._reconciled

    @property
    def is_tradeable(self) -> bool:
        """Whether new exposure may be added. Not the same as "may trade at all":
        a system in REDUCING must still be able to place the orders that reduce."""
        return self._reconciled and self.risk_engine.trading_state.allows_increase

    def health(
        self,
        *,
        instrument_ids: tuple[InstrumentId, ...] = (),
        model_degraded: bool = False,
    ) -> Any:
        """Assess health.

        ``model_degraded`` means the AI plane is enabled but failing. AI disabled by
        configuration is the intended default posture, not a degradation — every
        strategy is required to work without it (ADR-010).
        """
        now = self.clock.timestamp_ns()
        staleness = 0
        for instrument_id in instrument_ids or tuple(
            i.instrument_id for i in self.cache.instruments
        ):
            snapshot = self.cache.snapshot(instrument_id, now, self.config.data.timeframe)
            staleness = max(staleness, snapshot.staleness_ns)
        return assess_health(
            trading_state=self.risk_engine.trading_state,
            data_staleness_ns=staleness,
            max_staleness_ns=self.config.risk.max_data_staleness_ns,
            clock_drift_ns=int(self.metrics.snapshot()["gauges"].get("clock_drift_ns", 0)),
            max_drift_warn_ns=self.config.risk.max_clock_drift_warn_ns,
            max_drift_halt_ns=self.config.risk.max_clock_drift_halt_ns,
            venue_reachable=True,
            reconciliation_clean=self._reconciled,
            open_inflight_orders=len(self.cache.in_flight_orders()),
            model_degraded=self.config.ai.enabled and model_degraded,
        )

    def portfolio_breaches(self, portfolio: Portfolio) -> tuple[str, ...]:
        """Aggregate limits the *current* book exceeds, independent of any order.

        The risk engine validates orders. Nothing it can do stops a book that was
        inside its limits at approval time and drifted outside them afterwards —
        prices move, and an approved position grows. Measuring the portfolio itself
        is the only way to see that (V-09).
        """
        limits = self.config.risk
        breaches: list[str] = []
        if portfolio.gross_exposure > limits.max_gross_exposure:
            breaches.append(
                f"gross exposure {portfolio.gross_exposure:.2f} exceeds "
                f"{limits.max_gross_exposure:.2f}"
            )
        if abs(portfolio.net_exposure) > limits.max_net_exposure:
            breaches.append(
                f"net exposure {abs(portfolio.net_exposure):.2f} exceeds "
                f"{limits.max_net_exposure:.2f}"
            )
        for position in portfolio.open_positions:
            exposure = portfolio.exposure_for(position.instrument_id)
            if exposure > limits.max_exposure_per_instrument:
                breaches.append(
                    f"{position.instrument_id} exposure {exposure:.2f} exceeds "
                    f"{limits.max_exposure_per_instrument:.2f}"
                )
        if portfolio.leverage > limits.max_account_leverage:
            breaches.append(
                f"leverage {portfolio.leverage:.2f}x exceeds "
                f"{limits.max_account_leverage:.2f}x"
            )
        return tuple(breaches)

    def supervise(self, *, daily_realized_pnl: Decimal = Decimal(0)) -> TradingState:
        """Run the automatic kill-switch triggers against current state.

        This must be called on every cycle. ``KillSwitch.evaluate`` implements the
        drawdown, daily-loss, clock-drift and reconciliation triggers, and before
        this existed nothing in any runtime invoked it — every automatic protection
        was reachable only from a test (V-10).
        """
        now = self.clock.timestamp_ns()
        portfolio = self.cache.portfolio(now)
        limits = self.config.risk
        equity = portfolio.equity
        daily_loss_pct = (
            -daily_realized_pnl / equity if equity > 0 and daily_realized_pnl < 0 else Decimal(0)
        )
        breaches = self.portfolio_breaches(portfolio)
        state = self.kill_switch.evaluate(
            drawdown=portfolio.drawdown,
            daily_loss_pct=daily_loss_pct,
            max_drawdown_pct=limits.max_drawdown_pct,
            daily_loss_limit_pct=limits.daily_loss_limit_pct,
            clock_drift_ns=int(self.metrics.snapshot()["gauges"].get("clock_drift_ns", 0)),
            max_clock_drift_halt_ns=limits.max_clock_drift_halt_ns,
            reconciliation_ok=self._reconciled,
            exposure_breach="; ".join(breaches),
        )
        # A momentary breach must not latch the system off. A single bar 0.04%
        # over a per-instrument cap once put the runtime into REDUCING for the
        # rest of the session, holding a position it then had no way to exit.
        # HALTED is deliberately excluded: clearing a halt needs a named human.
        if not breaches and state is TradingState.REDUCING:
            self.kill_switch.try_auto_recover(
                cooldown_ns=limits.auto_recover_cooldown_ns,
                conditions_clear=(
                    self._reconciled
                    and portfolio.drawdown <= limits.max_drawdown_pct
                    and daily_loss_pct <= limits.daily_loss_limit_pct
                ),
            )
        state = self.kill_switch.state
        if state is not self.risk_engine.trading_state:
            self.risk_engine.set_trading_state(state)
        return state

    def performance(self) -> Any:
        now = self.clock.timestamp_ns()
        return build_performance(
            self.cache.portfolio(now),
            self.execution_engine.closed_trades,
            starting_cash=self.config.starting_cash,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "config": self.config.summary(),
            "started": self._started,
            "reconciled": self._reconciled,
            "tradeable": self.is_tradeable,
            "cache": self.cache.stats(),
            "risk": self.risk_engine.stats(),
            "execution": self.execution_engine.stats.to_dict(),
            "kill_switch": self.kill_switch.stats(),
            "portfolio_breaches": list(
                self.portfolio_breaches(self.cache.portfolio(self.clock.timestamp_ns()))
            ),
            "bus": self.bus.stats(),
        }


def build_clock(environment: Environment, *, initial_ns: int | UnixNanos = 0) -> Clock:
    """The right clock for an environment. Wiring errors start here."""
    return TestClock(initial_ns) if environment is Environment.RESEARCH else LiveClock()
