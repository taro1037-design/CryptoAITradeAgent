"""The venue port.

Deliberately small (Lumibot's sizing) so a new venue is a day's work rather than a
quarter's. Nautilus's adapter surface is richer and more correct and takes far
longer; for a platform whose main risk is never shipping, a tractable port matters.

The same port serves the live adapter and the simulated venue, which is what makes
paper trading a substitution rather than a parallel code path (ADR-007).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from core.domain.enums import OrderStatus, OrderType, TimeInForce
from core.domain.identifiers import ClientOrderId, InstrumentId, VenueId, VenueOrderId
from core.domain.primitives import Price, Quantity, UnixNanos
from core.domain.trading import AccountState, Fill, Order

__all__ = [
    "ExecutionReport",
    "MassStatus",
    "OrderRequest",
    "PositionReport",
    "VenueAck",
    "VenuePort",
]


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """What we ask the venue to do."""

    client_order_id: ClientOrderId
    instrument_id: InstrumentId
    side: str
    order_type: OrderType
    quantity: Quantity
    limit_price: Price | None = None
    trigger_price: Price | None = None
    time_in_force: TimeInForce = TimeInForce.GTC
    post_only: bool = False
    reduce_only: bool = False

    @classmethod
    def from_order(cls, order: Order) -> OrderRequest:
        return cls(
            client_order_id=order.client_order_id,
            instrument_id=order.instrument_id,
            side=order.side.value,
            order_type=order.order_type,
            quantity=order.quantity,
            limit_price=order.limit_price,
            trigger_price=order.trigger_price,
            time_in_force=order.time_in_force,
            post_only=order.post_only,
            reduce_only=order.reduce_only,
        )


@dataclass(frozen=True, slots=True)
class VenueAck:
    """A venue acknowledgement. Never implies a fill."""

    client_order_id: ClientOrderId
    venue_order_id: VenueOrderId | None
    accepted: bool
    ts: UnixNanos
    reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    """The venue's view of one order. Reconciliation's input.

    This is external reality: where it disagrees with our cache, the venue wins
    (design principle 15).
    """

    client_order_id: ClientOrderId | None
    venue_order_id: VenueOrderId | None
    instrument_id: InstrumentId
    status: OrderStatus
    quantity: Quantity
    filled_quantity: Quantity
    avg_price: Price | None
    ts_event: UnixNanos
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PositionReport:
    instrument_id: InstrumentId
    signed_quantity: Decimal
    avg_entry_price: Price | None
    ts_event: UnixNanos
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MassStatus:
    """A venue's full execution state, with its own provenance declared.

    ``lookback_start`` and ``reports_complete`` are the epistemic contract
    (NautilusTrader's mass-status history contract). An adapter that cannot prove
    it returned complete history says so, and reconciliation then recovers the
    order record without claiming to reconstruct economics it cannot support.
    """

    venue: VenueId
    ts: UnixNanos
    orders: tuple[ExecutionReport, ...] = ()
    fills: tuple[Fill, ...] = ()
    positions: tuple[PositionReport, ...] = ()
    account: AccountState | None = None
    lookback_start: UnixNanos | None = None
    reports_complete: bool = True

    @property
    def is_bounded(self) -> bool:
        """Whether history is known to be incomplete before ``lookback_start``."""
        return self.lookback_start is not None

    @property
    def can_prove_economics(self) -> bool:
        """Whether the reports support reconstructing cost basis and PnL.

        False means: recover the position record, decline to invent its economics.
        """
        return self.reports_complete and not self.is_bounded


class VenuePort(ABC):
    """The execution boundary. Implemented by live adapters and the simulator."""

    @property
    @abstractmethod
    def venue(self) -> VenueId: ...

    @property
    @abstractmethod
    def is_simulated(self) -> bool: ...

    @abstractmethod
    async def submit_order(self, request: OrderRequest) -> VenueAck: ...

    @abstractmethod
    async def cancel_order(self, client_order_id: ClientOrderId) -> VenueAck: ...

    @abstractmethod
    async def modify_order(
        self,
        client_order_id: ClientOrderId,
        *,
        quantity: Quantity | None = None,
        limit_price: Price | None = None,
    ) -> VenueAck:
        """Modify a resting order.

        Where ``VenueCapabilities.supports_atomic_amend`` is False, this is
        cancel-then-create and is **not atomic**: the order ceases to exist between
        the two calls and the market can move. Callers must know which they have.
        """

    @abstractmethod
    async def fetch_order_reports(
        self, *, open_only: bool = True
    ) -> Sequence[ExecutionReport]: ...

    @abstractmethod
    async def fetch_fills(self, *, since: UnixNanos | None = None) -> Sequence[Fill]: ...

    @abstractmethod
    async def fetch_positions(self) -> Sequence[PositionReport]: ...

    @abstractmethod
    async def fetch_account(self) -> AccountState: ...

    async def mass_status(self) -> MassStatus:
        """Assemble the venue's full state for reconciliation.

        Default implementation composes the individual fetches and declares the
        result complete. An adapter with bounded history must override this and say
        so, because reconciliation's decisions depend on it.
        """
        orders = await self.fetch_order_reports(open_only=False)
        fills = await self.fetch_fills()
        positions = await self.fetch_positions()
        account = await self.fetch_account()
        return MassStatus(
            venue=self.venue,
            ts=account.ts_event,
            orders=tuple(orders),
            fills=tuple(fills),
            positions=tuple(positions),
            account=account,
        )

    async def server_time(self) -> UnixNanos | None:
        """Venue server time, for clock-drift measurement. None where unavailable."""
        return None

    async def close(self) -> None:
        return None
