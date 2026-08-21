"""Kill switch and protections.

Two mechanisms, both graduated rather than binary:

**Protections** observe outcomes and return a **time-boxed lock with a reason**
(Freqtrade's ``IProtection``). The system degrades for a bounded, auditable interval
and recovers on its own. A lock carries its reason all the way to the operator
console: "locked until 14:32" is not actionable; "3 stoplosses in 20 minutes, locked
until 14:32" is.

**The kill switch** transitions ``TradingState``. ``HALTED`` requires human
authorisation to clear, because the conditions that cause it are the ones where
automation has already demonstrated it does not understand the situation.
``REDUCING`` may clear automatically after a cooldown, because it is a graduated
response to a soft breach rather than evidence of a broken system.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum, unique
from typing import Any

from core.clock import Clock
from core.domain.enums import CloseType, DenyReason, TradingState
from core.domain.identifiers import InstrumentId, StrategyId, VenueId
from core.domain.primitives import UnixNanos
from core.events import Event, EventType, MessageBus, Severity

__all__ = ["KillSwitch", "Lock", "LockScope", "ProtectionRegistry", "TriggerReason"]


@unique
class LockScope(StrEnum):
    INSTRUMENT = "INSTRUMENT"
    STRATEGY = "STRATEGY"
    VENUE = "VENUE"
    GLOBAL = "GLOBAL"


@unique
class TriggerReason(StrEnum):
    MANUAL = "MANUAL"
    DAILY_LOSS = "DAILY_LOSS"
    DRAWDOWN = "DRAWDOWN"
    RECONCILIATION_MISMATCH = "RECONCILIATION_MISMATCH"
    CLOCK_DRIFT = "CLOCK_DRIFT"
    CORRUPTED_STATE = "CORRUPTED_STATE"
    RATE_CEILING = "RATE_CEILING"
    VENUE_UNREACHABLE = "VENUE_UNREACHABLE"
    REGIME_EXTREME = "REGIME_EXTREME"
    EXPOSURE_BREACH = "EXPOSURE_BREACH"
    UNEXPLAINED_POSITION = "UNEXPLAINED_POSITION"


@dataclass(frozen=True, slots=True)
class Lock:
    """A time-boxed trading restriction with a stated reason."""

    scope: LockScope
    key: str
    until: UnixNanos
    reason: str
    source: str

    def is_active_at(self, ts: UnixNanos) -> bool:
        return int(ts) < int(self.until)

    def describe(self) -> str:
        return f"{self.scope.value}:{self.key} locked until {self.until.to_iso()} — {self.reason}"


class ProtectionRegistry:
    """Tracks outcomes and issues time-boxed locks.

    Locks are persisted by the state store so a restart does not clear them: a bot
    that forgets its cooldown on restart will restart-loop straight back into
    whatever it was protecting itself from.
    """

    def __init__(self, clock: Clock, bus: MessageBus | None = None) -> None:
        self._clock = clock
        self._bus = bus
        self._locks: list[Lock] = []
        self._stoploss_events: dict[str, deque[int]] = defaultdict(deque)
        self._rejection_events: dict[str, deque[int]] = defaultdict(deque)

    # --- lock management ---------------------------------------------------------
    def add_lock(self, lock: Lock) -> None:
        self._locks.append(lock)
        if self._bus is not None:
            self._bus.publish(
                Event.create(
                    EventType.SYSTEM_WARNING,
                    timestamp=self._clock.timestamp_ns(),
                    source="protections",
                    correlation_id=f"lock:{lock.scope.value}:{lock.key}",
                    payload={
                        "scope": lock.scope.value,
                        "key": lock.key,
                        "until": int(lock.until),
                        "reason": lock.reason,
                    },
                    severity=Severity.WARNING,
                )
            )

    def lock_instrument(
        self, instrument_id: InstrumentId, until: UnixNanos, reason: str, source: str = "protection"
    ) -> None:
        self.add_lock(Lock(LockScope.INSTRUMENT, str(instrument_id), until, reason, source))

    def lock_global(self, until: UnixNanos, reason: str, source: str = "protection") -> None:
        self.add_lock(Lock(LockScope.GLOBAL, "*", until, reason, source))

    def active_locks(self, ts: UnixNanos | None = None) -> tuple[Lock, ...]:
        now = ts if ts is not None else self._clock.timestamp_ns()
        self._locks = [lock for lock in self._locks if lock.is_active_at(now)]
        return tuple(self._locks)

    def find_lock(
        self,
        *,
        instrument_id: InstrumentId | None = None,
        strategy_id: StrategyId | None = None,
        venue: VenueId | None = None,
        ts: UnixNanos | None = None,
    ) -> Lock | None:
        """The first active lock that applies, or None."""
        now = ts if ts is not None else self._clock.timestamp_ns()
        keys = {
            LockScope.GLOBAL: "*",
            LockScope.INSTRUMENT: str(instrument_id) if instrument_id else None,
            LockScope.STRATEGY: str(strategy_id) if strategy_id else None,
            LockScope.VENUE: str(venue) if venue else None,
        }
        for lock in self.active_locks(now):
            expected = keys.get(lock.scope)
            if expected is not None and lock.key == expected:
                return lock
        return None

    def clear_all(self) -> None:
        self._locks.clear()

    # --- outcome observation ------------------------------------------------------
    def record_exit(
        self,
        instrument_id: InstrumentId,
        close_type: CloseType,
        *,
        guard_count: int,
        window_ns: int,
        lock_ns: int,
        cooldown_ns: int = 0,
    ) -> Lock | None:
        """Record a position exit and apply the stop-loss guard.

        N stop-losses in a window locks the instrument. The window is rolling, so a
        slow bleed does not accumulate into a permanent lock.
        """
        now = int(self._clock.timestamp_ns())
        key = str(instrument_id)

        if cooldown_ns > 0:
            self.lock_instrument(
                instrument_id,
                UnixNanos(now + cooldown_ns),
                f"cooldown after {close_type.value}",
                source="cooldown",
            )

        if close_type is not CloseType.STOP_LOSS:
            return None

        events = self._stoploss_events[key]
        events.append(now)
        while events and events[0] < now - window_ns:
            events.popleft()

        if len(events) >= guard_count:
            lock = Lock(
                scope=LockScope.INSTRUMENT,
                key=key,
                until=UnixNanos(now + lock_ns),
                reason=(
                    f"{len(events)} stop-losses within {window_ns / 1e9 / 60:.0f} minutes"
                ),
                source="stoploss_guard",
            )
            self.add_lock(lock)
            events.clear()
            return lock
        return None

    def record_rejection(
        self, instrument_id: InstrumentId, *, guard_count: int, window_ns: int, lock_ns: int
    ) -> Lock | None:
        """Repeated venue rejections lock the instrument.

        Repeated rejections usually mean our model of the venue's rules is wrong,
        and continuing to submit is noise that hides real problems.
        """
        now = int(self._clock.timestamp_ns())
        key = str(instrument_id)
        events = self._rejection_events[key]
        events.append(now)
        while events and events[0] < now - window_ns:
            events.popleft()
        if len(events) >= guard_count:
            lock = Lock(
                scope=LockScope.INSTRUMENT,
                key=key,
                until=UnixNanos(now + lock_ns),
                reason=f"{len(events)} venue rejections within {window_ns / 1e9:.0f}s",
                source="rejection_guard",
            )
            self.add_lock(lock)
            events.clear()
            return lock
        return None

    def stats(self) -> dict[str, Any]:
        locks = self.active_locks()
        return {
            "active_locks": len(locks),
            "locks": [lock.describe() for lock in locks],
        }


@dataclass
class KillSwitch:
    """Owns ``TradingState`` transitions.

    Manual triggers are available in every environment and are exercised on a
    schedule: a kill switch that has never been pulled is a kill switch that does
    not work.
    """

    clock: Clock
    bus: MessageBus | None = None
    state: TradingState = TradingState.ACTIVE
    history: list[dict[str, Any]] = field(default_factory=list)
    _reducing_since: int | None = field(default=None, repr=False)

    def _transition(
        self, new_state: TradingState, reason: TriggerReason, detail: str, **payload: Any
    ) -> None:
        if new_state is self.state:
            return
        previous = self.state
        self.state = new_state
        now = self.clock.timestamp_ns()
        self._reducing_since = int(now) if new_state is TradingState.REDUCING else None

        record = {
            "ts": int(now),
            "from": previous.value,
            "to": new_state.value,
            "reason": reason.value,
            "detail": detail,
            **payload,
        }
        self.history.append(record)

        if self.bus is not None:
            self.bus.publish(
                Event.create(
                    EventType.KILL_SWITCH if new_state is TradingState.HALTED
                    else EventType.TRADING_STATE_CHANGED,
                    timestamp=now,
                    source="kill_switch",
                    correlation_id=f"state:{int(now)}",
                    payload=record,
                    severity=(
                        Severity.CRITICAL
                        if new_state is TradingState.HALTED
                        else Severity.WARNING
                    ),
                )
            )

    # --- triggers -----------------------------------------------------------------
    def halt(self, reason: TriggerReason, detail: str = "", **payload: Any) -> None:
        """Stop new decisions. Barriers and reconciliation continue."""
        self._transition(TradingState.HALTED, reason, detail, **payload)

    def reduce(self, reason: TriggerReason, detail: str = "", **payload: Any) -> None:
        """Deny exposure-increasing orders; permit reducing ones."""
        if self.state is TradingState.HALTED:
            return  # never relax from HALTED automatically
        self._transition(TradingState.REDUCING, reason, detail, **payload)

    def flatten(self, reason: TriggerReason, detail: str = "", **payload: Any) -> None:
        """Actively close open positions through the normal risk-validated path."""
        if self.state is TradingState.HALTED:
            return
        self._transition(TradingState.FLATTENING, reason, detail, **payload)

    def evaluate(
        self,
        *,
        drawdown: Decimal,
        daily_loss_pct: Decimal,
        max_drawdown_pct: Decimal,
        daily_loss_limit_pct: Decimal,
        clock_drift_ns: int = 0,
        max_clock_drift_halt_ns: int = 10_000_000_000,
        reconciliation_ok: bool = True,
        venue_reachable: bool = True,
        exposure_breach: str = "",
    ) -> TradingState:
        """Evaluate automatic triggers, most severe first.

        Ordering matters: a reconciliation mismatch must not be masked by a
        drawdown breach that would only reduce.

        ``exposure_breach`` describes an aggregate limit the *current* portfolio
        exceeds, as opposed to one an incoming order would exceed. The two are
        different failures: the risk engine checks orders, and an order-time check
        cannot stop a book that drifted past its cap because prices moved after the
        orders were approved (V-09).
        """
        if not reconciliation_ok:
            self.halt(
                TriggerReason.RECONCILIATION_MISMATCH,
                "position or order state does not match the venue",
            )
            return self.state
        if abs(clock_drift_ns) > max_clock_drift_halt_ns:
            self.halt(
                TriggerReason.CLOCK_DRIFT,
                f"clock drift {clock_drift_ns / 1e9:.1f}s beyond halt threshold",
                drift_ns=clock_drift_ns,
            )
            return self.state
        if drawdown > max_drawdown_pct:
            self.flatten(
                TriggerReason.DRAWDOWN,
                f"drawdown {drawdown:.2%} exceeds {max_drawdown_pct:.2%}",
                drawdown=str(drawdown),
            )
            return self.state
        if daily_loss_pct > daily_loss_limit_pct:
            self.flatten(
                TriggerReason.DAILY_LOSS,
                f"daily loss {daily_loss_pct:.2%} exceeds {daily_loss_limit_pct:.2%}",
            )
            return self.state
        if not venue_reachable:
            self.reduce(TriggerReason.VENUE_UNREACHABLE, "venue unreachable")
            return self.state
        if exposure_breach:
            self.reduce(TriggerReason.EXPOSURE_BREACH, exposure_breach)
            return self.state
        return self.state

    # --- recovery -------------------------------------------------------------------
    def resume(self, *, authorised_by: str, reconciliation_ok: bool = True) -> bool:
        """Clear ``HALTED``. Requires explicit human authorisation."""
        if self.state is not TradingState.HALTED:
            return False
        if not authorised_by.strip():
            raise ValueError(
                "resuming from HALTED requires a named authoriser; automation must not "
                "clear a halt it did not understand"
            )
        if not reconciliation_ok:
            return False
        self._transition(
            TradingState.ACTIVE, TriggerReason.MANUAL, f"resumed by {authorised_by}"
        )
        return True

    def try_auto_recover(self, *, cooldown_ns: int, conditions_clear: bool) -> bool:
        """Clear ``REDUCING`` automatically once the condition has passed.

        A cooldown is required so the system does not oscillate around a threshold.
        """
        if self.state is not TradingState.REDUCING or not conditions_clear:
            return False
        if self._reducing_since is None:
            return False
        if int(self.clock.timestamp_ns()) - self._reducing_since < cooldown_ns:
            return False
        self._transition(
            TradingState.ACTIVE, TriggerReason.MANUAL, "conditions cleared after cooldown"
        )
        return True

    @property
    def deny_reason(self) -> DenyReason | None:
        if self.state is TradingState.HALTED:
            return DenyReason.TRADING_HALTED
        if self.state in (TradingState.REDUCING, TradingState.FLATTENING):
            return DenyReason.TRADING_STATE_REDUCING
        return None

    def stats(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "transitions": len(self.history),
            "last_transition": self.history[-1] if self.history else None,
        }
