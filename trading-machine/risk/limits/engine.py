"""The risk engine — Gate B.

This is the mandatory hop (ADR-001). It is not a library a strategy calls; it is
the only subscriber to the intent endpoint and the only publisher to the command
endpoint. There is no reference a strategy could hold that would let it skip this.

Two properties beyond the individual checks:

**Ordered, short-circuiting evaluation.** Checks run in a fixed order and stop at
the first denial, but every check that ran records its inputs and result — passes
included. Near-misses are what make limit calibration visible.

**Incremental collateral locking.** When a batch of intents is evaluated, each
approval locks its collateral so the next candidate sees the reduced balance.
Without it, N orders that each individually fit are all approved and collectively
over-allocate (Hummingbot's ``BudgetChecker``).
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from core.clock import Clock
from core.configuration import RiskConfig
from core.domain.enums import DenyReason, Environment, RiskDecisionType, TradingState
from core.domain.identifiers import InstrumentId, StrategyId
from core.domain.market import Instrument, MarketSnapshot
from core.domain.portfolio import Portfolio
from core.domain.primitives import Quantity, UnixNanos
from core.domain.trading import CheckResult, OrderIntent, RiskDecision
from core.events import Event, EventType, MessageBus, Severity
from risk.kill_switch.switch import ProtectionRegistry
from risk.limits.checks import (
    CheckContext,
    CollateralCheck,
    DataFreshnessCheck,
    DrawdownCheck,
    ExposureCheck,
    InstrumentCheck,
    LeverageCheck,
    MarkIntegrityCheck,
    MaxPositionsCheck,
    NotionalCheck,
    PrecisionCheck,
    RateLimitCheck,
    ReduceOnlyCheck,
    RiskCheck,
    SanityCheck,
    SpreadCheck,
    TradingStateCheck,
)

__all__ = ["RiskEngine"]

_NANOS_PER_MINUTE = 60_000_000_000

# Order matters. Cheap refusals first (state, locks, instrument status), then venue
# conformance, then portfolio-level limits, then collateral, then sanity as the
# backstop against a bug in everything above.
DEFAULT_CHECKS: tuple[RiskCheck, ...] = (
    TradingStateCheck(),
    InstrumentCheck(),
    DataFreshnessCheck(),
    PrecisionCheck(),
    ReduceOnlyCheck(),
    NotionalCheck(),
    MaxPositionsCheck(),
    MarkIntegrityCheck(),
    ExposureCheck(),
    LeverageCheck(),
    DrawdownCheck(),
    CollateralCheck(),
    RateLimitCheck(),
    SpreadCheck(),
    SanityCheck(),
)


class RiskEngine:
    """Validates intents. The only component permitted to authorise an order."""

    OWNER = "risk_engine"

    def __init__(
        self,
        config: RiskConfig,
        clock: Clock,
        *,
        bus: MessageBus | None = None,
        protections: ProtectionRegistry | None = None,
        checks: Sequence[RiskCheck] | None = None,
        environment: Environment = Environment.PAPER,
        bypass: bool = False,
    ) -> None:
        # ``bypass`` exists so the execution engine can be unit-tested in isolation.
        # It is refused outside RESEARCH: a flag that can disable the gate in an
        # environment holding real or simulated money is a flag that eventually does.
        if bypass and environment is not Environment.RESEARCH:
            raise ValueError(
                f"risk bypass is only permitted in RESEARCH, not {environment.value}. "
                "The gate is structural; disabling it in a trading environment is not "
                "a supported configuration."
            )
        self.config = config
        self.clock = clock
        self.bus = bus
        self.protections = protections or ProtectionRegistry(clock, bus)
        self.checks = tuple(checks) if checks is not None else DEFAULT_CHECKS
        self.environment = environment
        self.bypass = bypass

        self._trading_state = TradingState.ACTIVE
        self._locked_collateral = Decimal(0)
        self._recent_orders: dict[StrategyId, deque[int]] = defaultdict(deque)
        self._recent_orders_global: deque[int] = deque()
        self._daily_pnl: Decimal = Decimal(0)
        self._cluster_map: dict[InstrumentId, str] = {}
        self._venue_healthy = True
        self._model_healthy = True

        self.evaluated = 0
        self.denied = 0
        self.reduced = 0
        self.denials_by_reason: dict[DenyReason, int] = defaultdict(int)
        self.check_utilisation: dict[str, float] = {}

        if bus is not None:
            # Claim the endpoints. A second claimant fails at wiring time.
            for event_type in (
                EventType.RISK_CHECK_PASSED,
                EventType.RISK_CHECK_FAILED,
                EventType.RISK_CHECK_STARTED,
            ):
                bus.register_publisher(event_type, self.OWNER)

    # --- state -------------------------------------------------------------------
    @property
    def trading_state(self) -> TradingState:
        return self._trading_state

    def set_trading_state(self, state: TradingState) -> None:
        self._trading_state = state

    def set_venue_health(self, healthy: bool) -> None:
        self._venue_healthy = healthy

    def set_model_health(self, healthy: bool) -> None:
        self._model_healthy = healthy

    def set_daily_pnl(self, pnl: Decimal) -> None:
        self._daily_pnl = pnl

    def assign_cluster(self, instrument_id: InstrumentId, cluster: str) -> None:
        """Assign an instrument to a correlation cluster.

        Clusters are recomputed on a schedule and **pinned for the duration of a
        research run**, so the cluster definition itself cannot leak future
        correlation into a past decision.
        """
        self._cluster_map[instrument_id] = cluster

    def reset_collateral_lock(self) -> None:
        self._locked_collateral = Decimal(0)

    # --- evaluation ---------------------------------------------------------------
    def evaluate(
        self,
        intent: OrderIntent,
        *,
        instrument: Instrument | None,
        snapshot: MarketSnapshot,
        portfolio: Portfolio,
        lock_collateral: bool = False,
    ) -> RiskDecision:
        """Evaluate one intent. Always returns a verdict — never raises for a refusal."""
        self.evaluated += 1
        now = self.clock.timestamp_ns()
        results: list[CheckResult] = []

        if self.bypass:
            return self._approve(intent, intent.quantity, results, now, reduced=False)

        self._emit(
            EventType.RISK_CHECK_STARTED,
            intent,
            {"intent_id": str(intent.intent_id), "quantity": str(intent.quantity)},
        )

        if instrument is None:
            return self._deny(
                intent, DenyReason.UNKNOWN_INSTRUMENT,
                f"instrument {intent.instrument_id} not in cache", results, now,
            )

        lock = self.protections.find_lock(
            instrument_id=intent.instrument_id, strategy_id=intent.strategy_id, ts=now
        )
        if lock is not None:
            results.append(
                CheckResult(
                    name="protection_lock", passed=False,
                    reason=DenyReason.PROTECTION_LOCK, detail=lock.describe(),
                )
            )
            return self._deny(
                intent, DenyReason.PROTECTION_LOCK, lock.describe(), results, now
            )
        results.append(CheckResult(name="protection_lock", passed=True, detail="no active lock"))

        reference = snapshot.reference_price
        if reference is None:
            return self._deny(
                intent, DenyReason.STALE_DATA, "no reference price available", results, now
            )

        ctx = CheckContext(
            intent=intent,
            instrument=instrument,
            snapshot=snapshot,
            portfolio=portfolio,
            config=self.config,
            trading_state=self._trading_state,
            ts=now,
            reference_price=reference.value,
            orders_last_minute=self._count_recent(self._recent_orders[intent.strategy_id], now),
            orders_last_minute_global=self._count_recent(self._recent_orders_global, now),
            locked_collateral=self._locked_collateral,
            cluster_exposure=self._cluster_exposure(intent.instrument_id, portfolio),
            daily_realized_pnl=self._daily_pnl,
            venue_healthy=self._venue_healthy,
            model_healthy=self._model_healthy,
        )

        quantity = intent.quantity
        reduced = False

        for check in self.checks:
            # Each check evaluates the *current* (possibly already reduced) quantity,
            # so reductions compose rather than being applied to a stale figure.
            scoped = ctx if quantity == intent.quantity else _with_quantity(ctx, quantity)
            result, adjusted = check.evaluate(scoped)
            results.append(result)
            if result.utilisation is not None:
                self.check_utilisation[check.name] = max(
                    self.check_utilisation.get(check.name, 0.0), result.utilisation
                )
            if not result.passed:
                assert result.reason is not None
                return self._deny(intent, result.reason, result.detail, results, now)
            if adjusted is not None and adjusted.value < quantity.value:
                quantity = adjusted
                reduced = True

        if quantity.is_zero:
            return self._deny(
                intent, DenyReason.BELOW_MIN_SIZE,
                "approved quantity reduced to zero", results, now,
            )

        if lock_collateral:
            self._locked_collateral += instrument.notional(
                quantity, instrument.make_price(reference.value)
            ) * (Decimal(1) + instrument.taker_fee)

        self._record_submission(intent.strategy_id, now)
        return self._approve(intent, quantity, results, now, reduced=reduced)

    def evaluate_batch(
        self,
        intents: Sequence[OrderIntent],
        *,
        instruments: dict[InstrumentId, Instrument],
        snapshots: dict[InstrumentId, MarketSnapshot],
        portfolio: Portfolio,
    ) -> list[RiskDecision]:
        """Evaluate a batch with incremental collateral locking.

        Each approval reduces the balance the next candidate sees. Without this,
        several individually-affordable orders are approved and collectively
        over-allocate.
        """
        self.reset_collateral_lock()
        decisions: list[RiskDecision] = []
        for intent in intents:
            decisions.append(
                self.evaluate(
                    intent,
                    instrument=instruments.get(intent.instrument_id),
                    snapshot=snapshots.get(
                        intent.instrument_id,
                        MarketSnapshot(
                            instrument_id=intent.instrument_id, as_of=self.clock.timestamp_ns()
                        ),
                    ),
                    portfolio=portfolio,
                    lock_collateral=True,
                )
            )
        self.reset_collateral_lock()
        return decisions

    # --- helpers -------------------------------------------------------------------
    def _cluster_exposure(self, instrument_id: InstrumentId, portfolio: Portfolio) -> Decimal:
        cluster = self._cluster_map.get(instrument_id)
        if cluster is None:
            return Decimal(0)
        return sum(
            (
                portfolio.exposure_for(p.instrument_id)
                for p in portfolio.open_positions
                if self._cluster_map.get(p.instrument_id) == cluster
            ),
            Decimal(0),
        )

    @staticmethod
    def _count_recent(entries: deque[int], now: UnixNanos) -> int:
        cutoff = int(now) - _NANOS_PER_MINUTE
        while entries and entries[0] < cutoff:
            entries.popleft()
        return len(entries)

    def _record_submission(self, strategy_id: StrategyId, now: UnixNanos) -> None:
        self._recent_orders[strategy_id].append(int(now))
        self._recent_orders_global.append(int(now))

    def _emit(
        self,
        event_type: EventType,
        intent: OrderIntent,
        payload: dict[str, Any],
        severity: Severity = Severity.INFO,
    ) -> None:
        if self.bus is None:
            return
        self.bus.publish(
            Event.create(
                event_type,
                timestamp=self.clock.timestamp_ns(),
                source=self.OWNER,
                correlation_id=str(intent.decision_id),
                payload=payload,
                severity=severity,
            ),
            publisher=self.OWNER,
        )

    def _approve(
        self,
        intent: OrderIntent,
        quantity: Quantity,
        results: list[CheckResult],
        now: UnixNanos,
        *,
        reduced: bool,
    ) -> RiskDecision:
        if reduced:
            self.reduced += 1
        decision = RiskDecision(
            intent_id=intent.intent_id,
            decision=(
                RiskDecisionType.ALLOW_REDUCED if reduced else RiskDecisionType.ALLOW
            ),
            checks_run=tuple(results),
            approved_quantity=quantity,
            detail=f"{len(results)} checks passed",
            ts_evaluated=now,
        )
        self._emit(
            EventType.RISK_CHECK_PASSED,
            intent,
            {
                "intent_id": str(intent.intent_id),
                "decision": decision.decision.value,
                "approved_quantity": str(quantity),
                "checks": len(results),
            },
        )
        return decision

    def _deny(
        self,
        intent: OrderIntent,
        reason: DenyReason,
        detail: str,
        results: list[CheckResult],
        now: UnixNanos,
    ) -> RiskDecision:
        """A denial is an event, never a silent return code.

        A system that denies orders silently is a system whose risk configuration is
        wrong in ways nobody will discover.
        """
        self.denied += 1
        self.denials_by_reason[reason] += 1
        decision = RiskDecision(
            intent_id=intent.intent_id,
            decision=RiskDecisionType.DENY,
            checks_run=tuple(results),
            deny_reason=reason,
            detail=detail,
            ts_evaluated=now,
        )
        self._emit(
            EventType.RISK_CHECK_FAILED,
            intent,
            {
                "intent_id": str(intent.intent_id),
                "instrument": str(intent.instrument_id),
                "strategy": str(intent.strategy_id),
                "reason": reason.value,
                "detail": detail,
                "checks_run": [c.name for c in results],
            },
            severity=Severity.WARNING,
        )
        return decision

    def stats(self) -> dict[str, Any]:
        return {
            "evaluated": self.evaluated,
            "denied": self.denied,
            "reduced": self.reduced,
            "approval_rate": (
                round((self.evaluated - self.denied) / self.evaluated, 4)
                if self.evaluated
                else 0.0
            ),
            "denials_by_reason": {k.value: v for k, v in sorted(
                self.denials_by_reason.items(), key=lambda kv: -kv[1]
            )},
            # How close we came to each limit. A limit never approached is
            # protecting nothing; one approached constantly is about to fire.
            "peak_utilisation": {
                k: round(v, 4)
                for k, v in sorted(self.check_utilisation.items(), key=lambda kv: -kv[1])
            },
            "trading_state": self._trading_state.value,
            "protections": self.protections.stats(),
        }


def _with_quantity(ctx: CheckContext, quantity: Quantity) -> CheckContext:
    """Rebuild a context around a reduced quantity, preserving everything else."""
    return CheckContext(
        intent=ctx.intent.model_copy(update={"quantity": quantity}),
        instrument=ctx.instrument,
        snapshot=ctx.snapshot,
        portfolio=ctx.portfolio,
        config=ctx.config,
        trading_state=ctx.trading_state,
        ts=ctx.ts,
        reference_price=ctx.reference_price,
        orders_last_minute=ctx.orders_last_minute,
        orders_last_minute_global=ctx.orders_last_minute_global,
        locked_collateral=ctx.locked_collateral,
        cluster_exposure=ctx.cluster_exposure,
        daily_realized_pnl=ctx.daily_realized_pnl,
        venue_healthy=ctx.venue_healthy,
        model_healthy=ctx.model_healthy,
    )
