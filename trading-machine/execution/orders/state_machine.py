"""The order state machine.

Orders are event-sourced: an order's status is the fold of its event history, and
``apply`` validates every transition against an exhaustive table.

Two design points, both from NautilusTrader:

1. **The table is total over what it accepts and returns an error otherwise.** An
   unexpected transition is a logged, alertable failure — never a silent overwrite.
   Silently accepting a bad transition is how an order ends up in a state nothing
   downstream expects.

2. **The table encodes observed venue misbehaviour, not idealised behaviour.**
   Venues re-send acknowledgements, accept a second modify while one is pending, and
   report fills after a cancel request. Entries marked "real world" exist because
   venues do this, and a state machine that only models the happy path will reject
   reality.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum, unique
from typing import Final

from core.domain.enums import OrderStatus
from core.domain.primitives import Price, Quantity, UnixNanos
from core.domain.trading import Fill, Order

__all__ = ["InvalidTransition", "OrderEvent", "apply_event", "apply_fill", "can_transition"]


@unique
class OrderEvent(StrEnum):
    """Events that move an order through its lifecycle."""

    DENIED = "DENIED"
    SUBMITTED = "SUBMITTED"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    TRIGGERED = "TRIGGERED"
    PENDING_UPDATE = "PENDING_UPDATE"
    PENDING_CANCEL = "PENDING_CANCEL"
    UPDATED = "UPDATED"
    MODIFY_REJECTED = "MODIFY_REJECTED"
    CANCEL_REJECTED = "CANCEL_REJECTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    EXPIRED = "EXPIRED"


class InvalidTransition(RuntimeError):
    """An event arrived that the state machine does not define for this status.

    Raised rather than absorbed: an undefined transition means our model of the
    venue is wrong, and continuing on a wrong model is how a bug becomes a loss.
    """

    def __init__(self, status: OrderStatus, event: OrderEvent) -> None:
        super().__init__(f"invalid transition: {status.value} + {event.value}")
        self.status = status
        self.event = event


S = OrderStatus
E = OrderEvent

# The exhaustive (status, event) -> status table.
_TRANSITIONS: Final[dict[tuple[OrderStatus, OrderEvent], OrderStatus]] = {
    # --- pre-submission ---
    (S.INITIALIZED, E.DENIED): S.DENIED,
    (S.INITIALIZED, E.SUBMITTED): S.SUBMITTED,
    (S.INITIALIZED, E.REJECTED): S.REJECTED,
    (S.INITIALIZED, E.CANCELED): S.CANCELED,
    # --- in flight: outcome unknown until the venue answers ---
    (S.SUBMITTED, E.ACCEPTED): S.ACCEPTED,
    (S.SUBMITTED, E.REJECTED): S.REJECTED,
    (S.SUBMITTED, E.CANCELED): S.CANCELED,
    (S.SUBMITTED, E.PARTIALLY_FILLED): S.PARTIALLY_FILLED,
    (S.SUBMITTED, E.FILLED): S.FILLED,
    (S.SUBMITTED, E.EXPIRED): S.EXPIRED,
    (S.SUBMITTED, E.SUBMITTED): S.SUBMITTED,  # real world: duplicate ack
    (S.SUBMITTED, E.PENDING_CANCEL): S.PENDING_CANCEL,
    (S.SUBMITTED, E.TRIGGERED): S.TRIGGERED,
    # --- resting ---
    (S.ACCEPTED, E.PARTIALLY_FILLED): S.PARTIALLY_FILLED,
    (S.ACCEPTED, E.FILLED): S.FILLED,
    (S.ACCEPTED, E.CANCELED): S.CANCELED,
    (S.ACCEPTED, E.EXPIRED): S.EXPIRED,
    (S.ACCEPTED, E.TRIGGERED): S.TRIGGERED,
    (S.ACCEPTED, E.PENDING_UPDATE): S.PENDING_UPDATE,
    (S.ACCEPTED, E.PENDING_CANCEL): S.PENDING_CANCEL,
    (S.ACCEPTED, E.ACCEPTED): S.ACCEPTED,  # real world: duplicate ack
    (S.ACCEPTED, E.UPDATED): S.ACCEPTED,  # in-place amend
    (S.ACCEPTED, E.REJECTED): S.REJECTED,  # real world: late rejection
    # --- triggered stop ---
    (S.TRIGGERED, E.PARTIALLY_FILLED): S.PARTIALLY_FILLED,
    (S.TRIGGERED, E.FILLED): S.FILLED,
    (S.TRIGGERED, E.CANCELED): S.CANCELED,
    (S.TRIGGERED, E.EXPIRED): S.EXPIRED,
    (S.TRIGGERED, E.PENDING_CANCEL): S.PENDING_CANCEL,
    (S.TRIGGERED, E.REJECTED): S.REJECTED,
    # --- pending modify ---
    (S.PENDING_UPDATE, E.UPDATED): S.ACCEPTED,
    (S.PENDING_UPDATE, E.ACCEPTED): S.ACCEPTED,
    (S.PENDING_UPDATE, E.MODIFY_REJECTED): S.ACCEPTED,  # amend refused; order still rests
    (S.PENDING_UPDATE, E.REJECTED): S.REJECTED,
    (S.PENDING_UPDATE, E.CANCELED): S.CANCELED,
    (S.PENDING_UPDATE, E.EXPIRED): S.EXPIRED,
    (S.PENDING_UPDATE, E.PARTIALLY_FILLED): S.PARTIALLY_FILLED,
    (S.PENDING_UPDATE, E.FILLED): S.FILLED,
    (S.PENDING_UPDATE, E.PENDING_UPDATE): S.PENDING_UPDATE,  # real world: repeated request
    (S.PENDING_UPDATE, E.PENDING_CANCEL): S.PENDING_CANCEL,
    (S.PENDING_UPDATE, E.SUBMITTED): S.PENDING_UPDATE,  # real world: late submit ack
    # --- pending cancel ---
    (S.PENDING_CANCEL, E.CANCELED): S.CANCELED,
    (S.PENDING_CANCEL, E.CANCEL_REJECTED): S.ACCEPTED,  # cancel refused; order still rests
    (S.PENDING_CANCEL, E.FILLED): S.FILLED,  # real world: filled before the cancel landed
    (S.PENDING_CANCEL, E.PARTIALLY_FILLED): S.PARTIALLY_FILLED,
    (S.PENDING_CANCEL, E.EXPIRED): S.EXPIRED,
    (S.PENDING_CANCEL, E.REJECTED): S.REJECTED,
    (S.PENDING_CANCEL, E.PENDING_CANCEL): S.PENDING_CANCEL,  # real world: repeated request
    # --- partially filled ---
    (S.PARTIALLY_FILLED, E.PARTIALLY_FILLED): S.PARTIALLY_FILLED,
    (S.PARTIALLY_FILLED, E.FILLED): S.FILLED,
    (S.PARTIALLY_FILLED, E.CANCELED): S.CANCELED,
    (S.PARTIALLY_FILLED, E.EXPIRED): S.EXPIRED,
    (S.PARTIALLY_FILLED, E.PENDING_UPDATE): S.PENDING_UPDATE,
    (S.PARTIALLY_FILLED, E.PENDING_CANCEL): S.PENDING_CANCEL,
    (S.PARTIALLY_FILLED, E.UPDATED): S.PARTIALLY_FILLED,
}

# Terminal states absorb nothing: once an order is done, it is done.
_TERMINAL = frozenset(
    {S.DENIED, S.FILLED, S.CANCELED, S.REJECTED, S.EXPIRED}
)


def can_transition(status: OrderStatus, event: OrderEvent) -> bool:
    return (status, event) in _TRANSITIONS


def next_status(status: OrderStatus, event: OrderEvent) -> OrderStatus:
    """Resolve the next status, or raise."""
    if status in _TERMINAL:
        raise InvalidTransition(status, event)
    try:
        return _TRANSITIONS[(status, event)]
    except KeyError:
        raise InvalidTransition(status, event) from None


@dataclass(frozen=True, slots=True)
class TransitionResult:
    order: Order
    previous_status: OrderStatus
    new_status: OrderStatus

    @property
    def changed(self) -> bool:
        return self.previous_status is not self.new_status


def apply_event(
    order: Order,
    event: OrderEvent,
    *,
    ts: UnixNanos,
    venue_order_id: object | None = None,
    reason: str = "",
) -> TransitionResult:
    """Apply a lifecycle event, returning a new immutable order."""
    previous = order.status
    new_status = next_status(previous, event)

    updates: dict[str, object] = {"status": new_status, "ts_last_event": ts}
    if venue_order_id is not None:
        updates["venue_order_id"] = venue_order_id
    if reason:
        updates["reject_reason"] = reason
    # A FILLED status must agree with the filled quantity, or the model's own
    # invariant fails. Only mark FILLED when the fills actually add up.
    if new_status is S.FILLED and order.filled_quantity.value != order.quantity.value:
        updates["filled_quantity"] = order.quantity

    return TransitionResult(
        order=order.model_copy(update=updates),
        previous_status=previous,
        new_status=new_status,
    )


def apply_fill(order: Order, fill: Fill) -> TransitionResult:
    """Apply a fill, updating filled quantity and volume-weighted average price.

    Rejects an over-fill: a venue reporting more filled than ordered means either a
    duplicate we failed to deduplicate or a mis-mapped order, and both are worse
    than a loud failure.
    """
    if fill.client_order_id != order.client_order_id:
        raise ValueError(
            f"fill for {fill.client_order_id} applied to order {order.client_order_id}"
        )

    new_filled = order.filled_quantity.value + fill.quantity.value
    if new_filled > order.quantity.value:
        raise ValueError(
            f"fill would exceed order quantity: {order.filled_quantity} + "
            f"{fill.quantity} > {order.quantity} (duplicate fill, or a mis-mapped order)"
        )

    prior_notional = (
        order.filled_quantity.value * order.avg_fill_price.value
        if order.avg_fill_price is not None
        else Decimal(0)
    )
    total_notional = prior_notional + fill.quantity.value * fill.price.value
    avg_price = Price(
        total_notional / new_filled if new_filled else fill.price.value,
        fill.price.precision,
    )

    is_complete = new_filled >= order.quantity.value
    event = OrderEvent.FILLED if is_complete else OrderEvent.PARTIALLY_FILLED
    new_status = next_status(order.status, event)

    return TransitionResult(
        order=order.model_copy(
            update={
                "status": new_status,
                "filled_quantity": Quantity(new_filled, order.quantity.precision),
                "avg_fill_price": avg_price,
                "ts_last_event": fill.ts_event,
                "venue_order_id": fill.venue_order_id or order.venue_order_id,
            }
        ),
        previous_status=order.status,
        new_status=new_status,
    )
