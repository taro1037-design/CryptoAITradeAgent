"""The execution engine.

Takes risk-approved orders to the venue and folds the venue's answers back into
state. It is the only component that talks to a ``VenuePort``.

The retry policy is the whole point (ADR-006):

* A **deterministic refusal** is never retried. The venue understood and refused;
  retrying identically fails identically.
* An **unknown outcome** on a write is *never* blind-retried. The order may or may
  not exist. It is marked in-flight and resolved by reconciliation. A blind retry
  here is how one intended position becomes two.

Client order IDs are deterministic, so a repeat submission of the same logical
order is idempotent at the venue: either the venue rejects the duplicate (telling
us the first landed) or accepts it (telling us the first did not).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from core.clock import Clock
from core.domain.enums import CloseType, OrderStatus, PositionSide
from core.domain.identifiers import (
    ClientOrderId,
    DecisionId,
    PositionId,
    StrategyId,
    derive_id,
)
from core.domain.primitives import Price, Quantity
from core.domain.trading import Fill, Order, OrderIntent, Position, RiskDecision, TradeRecord
from core.events import Event, EventType, MessageBus, Severity
from core.state import Cache
from data.market.interfaces import VenueError
from execution.broker.port import OrderRequest, VenuePort
from execution.orders.state_machine import (
    InvalidTransition,
    OrderEvent,
    apply_event,
    apply_fill,
)

__all__ = ["ExecutionEngine", "ExecutionStats"]

logger = logging.getLogger(__name__)


@dataclass
class ExecutionStats:
    submitted: int = 0
    accepted: int = 0
    rejected: int = 0
    canceled: int = 0
    filled: int = 0
    partial_fills: int = 0
    unknown_outcome: int = 0
    deterministic_refusals: int = 0
    invalid_transitions: int = 0
    trades_closed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "submitted": self.submitted,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "canceled": self.canceled,
            "filled": self.filled,
            "partial_fills": self.partial_fills,
            "unknown_outcome": self.unknown_outcome,
            "deterministic_refusals": self.deterministic_refusals,
            "invalid_transitions": self.invalid_transitions,
            "trades_closed": self.trades_closed,
        }


class ExecutionEngine:
    """Routes approved orders to a venue and maintains order and position state."""

    OWNER = "execution_engine"

    def __init__(
        self,
        venue: VenuePort,
        cache: Cache,
        clock: Clock,
        *,
        bus: MessageBus | None = None,
    ) -> None:
        self._venue = venue
        self._cache = cache
        self._clock = clock
        self._bus = bus
        self.stats = ExecutionStats()
        self.closed_trades: list[TradeRecord] = []
        # position -> the decision that opened it. Without this the causal chain
        # breaks at the position boundary: a closed trade could not be traced back
        # to the reasoning that produced it, so its outcome could not be attributed
        # to anything (V-04, AUDIT 9).
        self._position_decisions: dict[PositionId, DecisionId] = {}
        # A fill arrives long after its submission, on a different callback. Without
        # this map the fill would start a new correlation chain and the decision
        # would no longer be traceable end to end (design principle 6).
        self._correlations: dict[ClientOrderId, str] = {}

        if bus is not None:
            for event_type in (
                EventType.ORDER_SUBMITTED,
                EventType.ORDER_ACCEPTED,
                EventType.ORDER_REJECTED,
                EventType.ORDER_CANCELED,
                EventType.PARTIAL_FILL,
                EventType.FULL_FILL,
                EventType.POSITION_UPDATED,
                EventType.POSITION_CLOSED,
            ):
                bus.register_publisher(event_type, self.OWNER)

    @property
    def venue(self) -> VenuePort:
        return self._venue

    # --- submission -------------------------------------------------------------------
    async def submit(
        self, intent: OrderIntent, risk_decision: RiskDecision, *, correlation_id: str = ""
    ) -> Order:
        """Build an order from an approved intent and send it.

        Raises if the verdict does not approve this intent — the type-level gate is
        the last enforcement point before the venue.
        """
        order = Order.from_approved_intent(
            intent, risk_decision, ts_now=self._clock.timestamp_ns()
        )
        self._cache.add_order(order)
        correlation = correlation_id or str(intent.decision_id)
        self._correlations[order.client_order_id] = correlation

        order = self._transition(order, OrderEvent.SUBMITTED, correlation=correlation)
        self.stats.submitted += 1
        self._emit(
            EventType.ORDER_SUBMITTED,
            correlation,
            {
                "client_order_id": str(order.client_order_id),
                "instrument": str(order.instrument_id),
                "side": order.side.value,
                "quantity": str(order.quantity),
                "type": order.order_type.value,
            },
        )

        try:
            ack = await self._venue.submit_order(OrderRequest.from_order(order))
        except VenueError as exc:
            if exc.is_unknown_outcome:
                # The order may or may not exist at the venue. Leave it in flight
                # and let reconciliation determine the truth. Never retry blindly.
                self.stats.unknown_outcome += 1
                self._emit(
                    EventType.SYSTEM_WARNING,
                    correlation,
                    {
                        "client_order_id": str(order.client_order_id),
                        "error": str(exc),
                        "action": "left in flight for reconciliation",
                    },
                    severity=Severity.WARNING,
                )
                return self._cache.order(order.client_order_id) or order

            # Deterministic refusal: the venue understood and said no.
            self.stats.deterministic_refusals += 1
            order = self._transition(
                order, OrderEvent.REJECTED, correlation=correlation, reason=str(exc)
            )
            self.stats.rejected += 1
            self._emit(
                EventType.ORDER_REJECTED,
                correlation,
                {"client_order_id": str(order.client_order_id), "reason": str(exc)},
                severity=Severity.WARNING,
            )
            return order

        if not ack.accepted:
            order = self._transition(
                order, OrderEvent.REJECTED, correlation=correlation, reason=ack.reason
            )
            self.stats.rejected += 1
            self._emit(
                EventType.ORDER_REJECTED,
                correlation,
                {"client_order_id": str(order.client_order_id), "reason": ack.reason},
                severity=Severity.WARNING,
            )
            return order

        order = self._transition(
            order, OrderEvent.ACCEPTED, correlation=correlation,
            venue_order_id=ack.venue_order_id,
        )
        self.stats.accepted += 1
        self._emit(
            EventType.ORDER_ACCEPTED,
            correlation,
            {
                "client_order_id": str(order.client_order_id),
                "venue_order_id": str(ack.venue_order_id or ""),
            },
        )
        return order

    async def cancel(self, client_order_id: ClientOrderId, *, correlation_id: str = "") -> bool:
        order = self._cache.order(client_order_id)
        if order is None or order.status.is_terminal:
            return False
        correlation = (
            correlation_id
            or self._correlations.get(client_order_id)
            or str(client_order_id)
        )
        try:
            ack = await self._venue.cancel_order(client_order_id)
        except VenueError as exc:
            if exc.is_unknown_outcome:
                self.stats.unknown_outcome += 1
                self._cache.add_order(
                    self._transition(
                        order, OrderEvent.PENDING_CANCEL, correlation=correlation
                    )
                )
                return False
            return False
        if not ack.accepted:
            return False
        self._transition(order, OrderEvent.CANCELED, correlation=correlation)
        self.stats.canceled += 1
        self._emit(
            EventType.ORDER_CANCELED,
            correlation,
            {"client_order_id": str(client_order_id)},
        )
        return True

    # --- venue events ------------------------------------------------------------------
    def on_fill(self, fill: Fill, *, correlation_id: str = "") -> Order | None:
        """Apply a fill. Idempotent on the venue trade id."""
        if not self._cache.add_fill(fill):
            return self._cache.order(fill.client_order_id)  # duplicate; already applied

        order = self._cache.order(fill.client_order_id)
        correlation = (
            correlation_id
            or self._correlations.get(fill.client_order_id)
            or str(fill.client_order_id)
        )
        if order is None:
            # A fill for an order we do not know: adopt the exposure rather than
            # dropping it. Unattributed exposure is still exposure.
            self._apply_position(fill, correlation)
            return None

        try:
            result = apply_fill(order, fill)
        except (ValueError, InvalidTransition) as exc:
            self.stats.invalid_transitions += 1
            self._emit(
                EventType.SYSTEM_ERROR,
                correlation,
                {
                    "client_order_id": str(fill.client_order_id),
                    "trade_id": str(fill.trade_id),
                    "error": str(exc),
                },
                severity=Severity.ERROR,
            )
            return order

        self._cache.add_order(result.order)
        if result.new_status is OrderStatus.FILLED:
            self.stats.filled += 1
        else:
            self.stats.partial_fills += 1

        self._emit(
            EventType.FULL_FILL
            if result.new_status is OrderStatus.FILLED
            else EventType.PARTIAL_FILL,
            correlation,
            {
                "client_order_id": str(fill.client_order_id),
                "trade_id": str(fill.trade_id),
                "quantity": str(fill.quantity),
                "price": str(fill.price),
                "fee": str(fill.fee),
                "filled_total": str(result.order.filled_quantity),
            },
            dedup_key=str(fill.trade_id),
        )
        self._apply_position(fill, correlation)
        return result.order

    def _apply_position(self, fill: Fill, correlation: str) -> None:
        """Fold a fill into the position, realising PnL on the closed portion."""
        instrument = self._cache.instrument(fill.instrument_id)
        order = self._cache.order(fill.client_order_id)
        # A fill for an order we do not know is still exposure. Attribute it to
        # EXTERNAL rather than dropping it.
        strategy_id = order.strategy_id if order is not None else StrategyId("EXTERNAL")

        existing = self._cache.position_for(fill.instrument_id, strategy_id)
        signed = fill.quantity.value * Decimal(fill.side.sign)
        precision = instrument.size_precision if instrument else fill.quantity.precision
        price_precision = instrument.price_precision if instrument else fill.price.precision
        now = fill.ts_event

        self._cache.record_costs(fees=fill.fee)
        self._cache.adjust_cash(-fill.notional * Decimal(fill.side.sign) - fill.fee)

        if existing is None or not existing.is_open:
            position = Position(
                position_id=PositionId(
                    derive_id("position", fill.instrument_id, strategy_id, int(now))
                ),
                instrument_id=fill.instrument_id,
                strategy_id=strategy_id,
                side=PositionSide.LONG if signed > 0 else PositionSide.SHORT,
                quantity=Quantity(abs(signed), precision),
                avg_entry_price=fill.price,
                fees_paid=fill.fee,
                ts_opened=now,
                ts_last_update=now,
            )
            self._cache.upsert_position(position)
            if order is not None and order.decision_id is not None:
                self._position_decisions[position.position_id] = order.decision_id
            self._emit(
                EventType.POSITION_UPDATED,
                correlation,
                {
                    "instrument": str(fill.instrument_id),
                    "side": position.side.value,
                    "quantity": str(position.quantity),
                    "entry": str(position.avg_entry_price),
                },
            )
            return

        current_signed = existing.signed_quantity
        new_signed = current_signed + signed

        if (current_signed > 0) == (signed > 0):
            # Adding to the position: blend the entry price.
            total = abs(current_signed) + abs(signed)
            blended = (
                abs(current_signed) * existing.avg_entry_price.value
                + abs(signed) * fill.price.value
            ) / total
            updated = existing.model_copy(
                update={
                    "quantity": Quantity(abs(new_signed), precision),
                    "avg_entry_price": Price(blended, price_precision),
                    "fees_paid": existing.fees_paid + fill.fee,
                    "ts_last_update": now,
                }
            )
            self._cache.upsert_position(updated)
        else:
            # Reducing or closing: realise PnL on the closed portion.
            closed = min(abs(current_signed), abs(signed))
            direction = Decimal(existing.side.sign)
            realized = (fill.price.value - existing.avg_entry_price.value) * closed * direction
            self._cache.record_realized_pnl(realized)

            if new_signed == 0 or (new_signed > 0) != (current_signed > 0):
                closed_position = existing.model_copy(
                    update={
                        "quantity": Quantity(0, precision),
                        "side": PositionSide.FLAT,
                        "realized_pnl": existing.realized_pnl + realized,
                        "fees_paid": existing.fees_paid + fill.fee,
                        "ts_last_update": now,
                        "ts_closed": now,
                        "close_type": CloseType.SIGNAL_EXIT,
                    }
                )
                self._cache.upsert_position(closed_position)
                self.closed_trades.append(
                    TradeRecord(
                        trade_record_id=derive_id(
                            "trade", existing.position_id, int(now)
                        ),
                        position_id=existing.position_id,
                        instrument_id=existing.instrument_id,
                        strategy_id=existing.strategy_id,
                        side=existing.side,
                        quantity=Quantity(closed, precision),
                        entry_price=existing.avg_entry_price,
                        exit_price=fill.price,
                        ts_entry=existing.ts_opened,
                        ts_exit=now,
                        realized_pnl=realized,
                        fees_paid=existing.fees_paid + fill.fee,
                        close_type=CloseType.SIGNAL_EXIT,
                        decision_id=self._position_decisions.pop(
                            existing.position_id, None
                        ),
                    )
                )
                self.stats.trades_closed += 1
                self._emit(
                    EventType.POSITION_CLOSED,
                    correlation,
                    {
                        "instrument": str(fill.instrument_id),
                        "realized_pnl": str(realized),
                        "close_type": CloseType.SIGNAL_EXIT.value,
                    },
                )
                # A reversal opens the opposite side with the remainder.
                if new_signed != 0:
                    self._cache.upsert_position(
                        Position(
                            position_id=PositionId(
                                derive_id(
                                    "position", fill.instrument_id, strategy_id,
                                    int(now), "reversal",
                                )
                            ),
                            instrument_id=fill.instrument_id,
                            strategy_id=strategy_id,
                            side=PositionSide.LONG if new_signed > 0 else PositionSide.SHORT,
                            quantity=Quantity(abs(new_signed), precision),
                            avg_entry_price=fill.price,
                            ts_opened=now,
                            ts_last_update=now,
                        )
                    )
            else:
                self._cache.upsert_position(
                    existing.model_copy(
                        update={
                            "quantity": Quantity(abs(new_signed), precision),
                            "realized_pnl": existing.realized_pnl + realized,
                            "fees_paid": existing.fees_paid + fill.fee,
                            "ts_last_update": now,
                        }
                    )
                )

    # --- helpers ------------------------------------------------------------------------
    def _transition(
        self,
        order: Order,
        event: OrderEvent,
        *,
        correlation: str,
        venue_order_id: Any = None,
        reason: str = "",
    ) -> Order:
        try:
            result = apply_event(
                order, event, ts=self._clock.timestamp_ns(),
                venue_order_id=venue_order_id, reason=reason,
            )
        except InvalidTransition as exc:
            # An undefined transition means our model of the venue is wrong.
            # Surface it loudly and leave the order as it was.
            self.stats.invalid_transitions += 1
            logger.error("invalid order transition: %s", exc)
            self._emit(
                EventType.SYSTEM_ERROR,
                correlation,
                {"client_order_id": str(order.client_order_id), "error": str(exc)},
                severity=Severity.ERROR,
            )
            return order
        self._cache.add_order(result.order)
        return result.order

    def _emit(
        self,
        event_type: EventType,
        correlation: str,
        payload: dict[str, Any],
        *,
        severity: Severity = Severity.INFO,
        dedup_key: str | None = None,
    ) -> None:
        if self._bus is None:
            return
        publisher = self.OWNER if self._bus.owner_of(event_type) == self.OWNER else None
        self._bus.publish(
            Event.create(
                event_type,
                timestamp=self._clock.timestamp_ns(),
                source=self.OWNER,
                correlation_id=correlation,
                payload=payload,
                severity=severity,
                dedup_key=dedup_key,
            ),
            publisher=publisher,
        )

    async def flatten_all(self, *, correlation_id: str = "flatten") -> int:
        """Cancel every open order. Used by the flattening path and shutdown."""
        cancelled = 0
        for order in self._cache.open_orders():
            if await self.cancel(order.client_order_id, correlation_id=correlation_id):
                cancelled += 1
        return cancelled
