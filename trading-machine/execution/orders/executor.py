"""Position executor with autonomous barriers.

Adapted from Hummingbot's ``PositionExecutor``. The executor owns one position's
full lifecycle and — critically — **enforces its own barriers on its own loop**.

Four properties, each load-bearing:

1. **The barriers belong to the position, not the strategy.** If the strategy
   stalls, crashes, or is starved of data, the executor still enforces its stop.
   This is a fail-safe property, not a convenience.

2. **Priority order is explicit, with a status re-check between each.** Once a
   barrier fires, no later barrier runs. Without the re-checks, two barriers can
   fire on the same tick and issue two exit orders.

3. **The dust guard.** A residual below the venue minimum *cannot be exited*;
   attempting it produces an infinite loop of rejected orders. Barriers only engage
   on a position that can actually be acted upon.

4. **Bounded retries as a loop invariant**, evaluated after every control task
   rather than scattered through the code.

Barrier exits are risk-validated like any other order. In ``HALTED`` the risk gate
admits reduce-only exits specifically so this protection continues.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum, unique
from typing import Any

from core.clock import Clock
from core.domain.enums import CloseType, OrderSide, PositionSide
from core.domain.identifiers import ClientOrderId, InstrumentId, StrategyId
from core.domain.market import Instrument
from core.domain.primitives import Price, Quantity, UnixNanos

__all__ = ["BarrierConfig", "ExecutorStatus", "PositionExecutor"]


@unique
class ExecutorStatus(StrEnum):
    NOT_STARTED = "NOT_STARTED"
    RUNNING = "RUNNING"
    SHUTTING_DOWN = "SHUTTING_DOWN"
    TERMINATED = "TERMINATED"


@dataclass(frozen=True, slots=True)
class BarrierConfig:
    """Exit conditions, evaluated in priority order.

    All are optional: an executor with no barriers is a position the strategy alone
    manages, which is a legitimate (if less safe) choice made explicitly.
    """

    stop_loss_pct: Decimal | None = None
    take_profit_pct: Decimal | None = None
    trailing_stop_pct: Decimal | None = None
    trailing_activation_pct: Decimal | None = None
    time_limit_ns: int | None = None

    def __post_init__(self) -> None:
        for name in ("stop_loss_pct", "take_profit_pct", "trailing_stop_pct"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.time_limit_ns is not None and self.time_limit_ns <= 0:
            raise ValueError("time_limit_ns must be positive")

    @property
    def has_any(self) -> bool:
        return any(
            v is not None
            for v in (
                self.stop_loss_pct, self.take_profit_pct,
                self.trailing_stop_pct, self.time_limit_ns,
            )
        )


@dataclass
class PositionExecutor:
    """Manages one position's barriers and exit."""

    executor_id: str
    instrument: Instrument
    strategy_id: StrategyId
    side: PositionSide
    entry_price: Price
    quantity: Quantity
    ts_opened: UnixNanos
    clock: Clock
    barriers: BarrierConfig = field(default_factory=BarrierConfig)
    max_retries: int = 3

    status: ExecutorStatus = ExecutorStatus.RUNNING
    close_type: CloseType | None = None
    exit_order_id: ClientOrderId | None = None
    _peak_price: Decimal | None = field(default=None, repr=False)
    _trailing_armed: bool = field(default=False, repr=False)
    _retries: int = field(default=0, repr=False)
    _held_quantity: Decimal = field(default=Decimal(0), repr=False)

    # --- properties -------------------------------------------------------------------
    @property
    def instrument_id(self) -> InstrumentId:
        return self.instrument.instrument_id

    @property
    def is_active(self) -> bool:
        return self.status in (ExecutorStatus.RUNNING, ExecutorStatus.SHUTTING_DOWN)

    @property
    def exit_side(self) -> OrderSide:
        return OrderSide.SELL if self.side is PositionSide.LONG else OrderSide.BUY

    @property
    def can_be_exited(self) -> bool:
        """Whether the position is large enough for the venue to accept an exit.

        A residual below the venue minimum cannot be exited. Pretending otherwise
        produces an infinite retry loop against a venue that will always reject.
        """
        if self.quantity.value < self.instrument.min_size:
            return False
        notional = self.quantity.value * self.entry_price.value
        return notional >= self.instrument.min_notional

    def unrealized_pct(self, mark: Decimal) -> Decimal:
        if self.entry_price.value == 0:
            return Decimal(0)
        return (
            (mark - self.entry_price.value)
            / self.entry_price.value
            * Decimal(self.side.sign)
        )

    # --- control loop ------------------------------------------------------------------
    def on_tick(self, mark_price: Decimal) -> CloseType | None:
        """Evaluate barriers once. Returns the triggering ``CloseType``, or None.

        Priority: stop loss, then trailing stop, then take profit, then time limit.
        Status is re-checked between each so only one barrier can fire per tick.
        """
        if self.status is not ExecutorStatus.RUNNING:
            return None

        self._track_peak(mark_price)

        # The dust guard: barriers engage only on an actionable position. A time
        # limit still applies, because an un-exitable dust position should still be
        # marked done rather than tracked forever.
        if self.can_be_exited:
            for check in (
                self._check_stop_loss,
                self._check_trailing_stop,
                self._check_take_profit,
            ):
                # Each barrier returns immediately via _begin_shutdown, so at most
                # one can fire per tick. Without the early return, two barriers
                # could both trigger and the executor would issue two exit orders.
                triggered = check(mark_price)
                if triggered is not None:
                    return self._begin_shutdown(triggered)

        triggered = self._check_time_limit()
        if triggered is not None:
            return self._begin_shutdown(triggered)
        return None

    def _track_peak(self, mark: Decimal) -> None:
        """Track the best price seen, for the trailing stop."""
        if self._peak_price is None:
            self._peak_price = mark
        elif self.side is PositionSide.LONG:
            self._peak_price = max(self._peak_price, mark)
        else:
            self._peak_price = min(self._peak_price, mark)

        if (
            self.barriers.trailing_stop_pct is not None
            and not self._trailing_armed
        ):
            activation = self.barriers.trailing_activation_pct
            # Arm only once the position is in profit by the activation threshold,
            # so a trailing stop cannot fire on entry noise.
            if activation is None or self.unrealized_pct(mark) >= activation:
                self._trailing_armed = True

    def _check_stop_loss(self, mark: Decimal) -> CloseType | None:
        if self.barriers.stop_loss_pct is None:
            return None
        if self.unrealized_pct(mark) <= -self.barriers.stop_loss_pct:
            return CloseType.STOP_LOSS
        return None

    def _check_trailing_stop(self, mark: Decimal) -> CloseType | None:
        if (
            self.barriers.trailing_stop_pct is None
            or not self._trailing_armed
            or self._peak_price is None
            or self._peak_price == 0
        ):
            return None
        retracement = (
            (self._peak_price - mark) / self._peak_price * Decimal(self.side.sign)
        )
        if retracement >= self.barriers.trailing_stop_pct:
            return CloseType.TRAILING_STOP
        return None

    def _check_take_profit(self, mark: Decimal) -> CloseType | None:
        if self.barriers.take_profit_pct is None:
            return None
        if self.unrealized_pct(mark) >= self.barriers.take_profit_pct:
            return CloseType.TAKE_PROFIT
        return None

    def _check_time_limit(self) -> CloseType | None:
        if self.barriers.time_limit_ns is None:
            return None
        age = int(self.clock.timestamp_ns()) - int(self.ts_opened)
        if age >= self.barriers.time_limit_ns:
            return CloseType.TIME_LIMIT
        return None

    def _begin_shutdown(self, close_type: CloseType) -> CloseType:
        self.status = ExecutorStatus.SHUTTING_DOWN
        self.close_type = close_type
        return close_type

    # --- lifecycle ---------------------------------------------------------------------
    def early_stop(self, close_type: CloseType = CloseType.EARLY_STOP) -> CloseType:
        """Stop on external instruction (a strategy exit, or a risk flatten)."""
        if self.status is ExecutorStatus.RUNNING:
            self._begin_shutdown(close_type)
        return self.close_type or close_type

    def record_exit_attempt(self) -> bool:
        """Register an exit attempt. Returns False once retries are exhausted.

        Bounded retry as a loop invariant: past the limit the executor terminates as
        FAILED rather than retrying forever against a venue that keeps refusing.
        """
        self._retries += 1
        if self._retries > self.max_retries:
            self.status = ExecutorStatus.TERMINATED
            self.close_type = CloseType.FAILED
            return False
        return True

    def on_exit_filled(self, filled: Quantity) -> None:
        self.quantity = Quantity(
            max(Decimal(0), self.quantity.value - filled.value), self.quantity.precision
        )
        if self.quantity.is_zero:
            self.status = ExecutorStatus.TERMINATED

    def force_stop_with_position_hold(self) -> dict[str, Any]:
        """Terminate immediately under a shutdown deadline.

        Hummingbot's shutdown-deadline fallback. When the budget expires the control
        loop is about to lose its market registrations, so the only safe move is to
        stop synchronously and hand any residual exposure to the position store for
        recovery on the next start.

        Two things must both be true afterwards: **exposure survives the process**,
        and **the abnormal end stays visible**. Most systems get one of the two.
        """
        self._held_quantity = self.quantity.value
        self.close_type = (
            CloseType.POSITION_HOLD if self._held_quantity > 0 else CloseType.FAILED
        )
        self.status = ExecutorStatus.TERMINATED
        return {
            "executor_id": self.executor_id,
            "instrument": str(self.instrument_id),
            "strategy": str(self.strategy_id),
            "side": self.side.value,
            "held_quantity": str(self._held_quantity),
            "entry_price": str(self.entry_price),
            "close_type": self.close_type.value,
            "ts_opened": int(self.ts_opened),
        }

    @property
    def held_quantity(self) -> Decimal:
        return self._held_quantity

    def info(self) -> dict[str, Any]:
        return {
            "executor_id": self.executor_id,
            "instrument": str(self.instrument_id),
            "side": self.side.value,
            "quantity": str(self.quantity),
            "entry": str(self.entry_price),
            "status": self.status.value,
            "close_type": self.close_type.value if self.close_type else None,
            "retries": self._retries,
            "can_be_exited": self.can_be_exited,
            "trailing_armed": self._trailing_armed,
        }
