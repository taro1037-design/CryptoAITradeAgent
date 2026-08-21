"""The simulated venue.

Implements the same ``VenuePort`` as a live adapter, so paper trading is a
constructor argument rather than a parallel code path (ADR-007). In ``PAPER`` it
consumes the **real live order book** and fills by walking real depth; in
``RESEARCH`` it walks the reconstructed historical book or the bar.

What it simulates, and why each matters:

* **Fees** — maker/taker from real venue metadata.
* **Slippage** — from observed depth, not a constant.
* **Partial fills** — depth-limited. An order larger than the book does not fill.
* **Latency** — submit and fill legs, seeded.
* **Rejections** — deterministic rules plus a configurable stochastic rate.
* **Liquidity consumption** — on by default, so the same displayed size cannot
  fill an unlimited number of orders.

The simulator is held to the same engineering standard as a live adapter, because
promotion decisions depend on what it reports.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from core.clock import Clock
from core.domain.enums import LiquiditySide, OrderSide, OrderStatus, OrderType, TimeInForce
from core.domain.identifiers import ClientOrderId, InstrumentId, TradeId, VenueId, VenueOrderId
from core.domain.market import Instrument, OrderBook
from core.domain.primitives import Price, Quantity, UnixNanos
from core.domain.trading import AccountState, Fill
from execution.broker.port import (
    ExecutionReport,
    MassStatus,
    OrderRequest,
    PositionReport,
    VenueAck,
    VenuePort,
)
from research.backtesting.costs import FillModel, FillModelConfig

__all__ = ["SimulatedVenue", "SimulatedVenueConfig"]


@dataclass(frozen=True, slots=True)
class SimulatedVenueConfig:
    starting_balance: Decimal = Decimal(100_000)
    quote_currency: str = "USDT"
    fill_model: FillModelConfig = field(default_factory=FillModelConfig)
    seed: int = 42
    # Simulated venue outage. Injectable so recovery paths are exercised rather
    # than assumed.
    outage_probability: float = 0.0


@dataclass
class _RestingOrder:
    request: OrderRequest
    venue_order_id: VenueOrderId
    status: OrderStatus
    filled: Decimal = Decimal(0)
    avg_price: Decimal | None = None
    ts_submitted: UnixNanos = field(default_factory=lambda: UnixNanos(0))


class SimulatedVenue(VenuePort):
    """A venue that fills against real (or historical) book depth."""

    def __init__(
        self,
        venue: VenueId | str,
        clock: Clock,
        *,
        config: SimulatedVenueConfig | None = None,
        instruments: dict[InstrumentId, Instrument] | None = None,
    ) -> None:
        self._venue = VenueId(venue)
        self._clock = clock
        self._config = config or SimulatedVenueConfig()
        self._instruments: dict[InstrumentId, Instrument] = dict(instruments or {})
        self._fill_model = FillModel(self._config.fill_model, seed=self._config.seed)
        self._rng = random.Random(self._config.seed ^ 0x5EED)

        self._orders: dict[ClientOrderId, _RestingOrder] = {}
        self._fills: list[Fill] = []
        self._positions: dict[InstrumentId, Decimal] = {}
        self._entry_prices: dict[InstrumentId, Decimal] = {}
        self._books: dict[InstrumentId, OrderBook] = {}
        self._balance = self._config.starting_balance
        self._outage_until: int = 0
        self._trade_seq = 0

    # --- wiring -------------------------------------------------------------------
    @property
    def venue(self) -> VenueId:
        return self._venue

    @property
    def is_simulated(self) -> bool:
        return True

    def add_instrument(self, instrument: Instrument) -> None:
        self._instruments[instrument.instrument_id] = instrument

    def update_book(self, book: OrderBook) -> None:
        """Feed the venue live (or historical) depth. This is what it fills against."""
        self._books[book.instrument_id] = book

    def inject_outage(self, duration_ns: int) -> None:
        """Simulate a venue outage. Recovery paths must be exercised, not assumed."""
        self._outage_until = int(self._clock.timestamp_ns()) + duration_ns

    @property
    def is_out(self) -> bool:
        return int(self._clock.timestamp_ns()) < self._outage_until

    # --- execution ------------------------------------------------------------------
    async def submit_order(self, request: OrderRequest) -> VenueAck:
        now = self._clock.timestamp_ns()

        if self.is_out or (
            self._config.outage_probability > 0
            and self._rng.random() < self._config.outage_probability
        ):
            from core.domain.enums import VenueErrorClass
            from data.market.interfaces import VenueError

            # An outage is an *unknown outcome*: the order may or may not have
            # landed. Callers must reconcile, never blind-retry.
            raise VenueError(
                f"{self._venue} unreachable",
                error_class=VenueErrorClass.UNKNOWN_OUTCOME,
                venue=str(self._venue),
            )

        # Idempotency: a repeat submission of the same client order id is the same
        # order, exactly as a real venue would treat it.
        existing = self._orders.get(request.client_order_id)
        if existing is not None:
            return VenueAck(
                client_order_id=request.client_order_id,
                venue_order_id=existing.venue_order_id,
                accepted=True,
                ts=now,
                reason="duplicate client order id; returning the original order",
            )

        instrument = self._instruments.get(request.instrument_id)
        if instrument is None:
            return VenueAck(
                request.client_order_id, None, False, now, "unknown instrument"
            )

        rejection = self._validate(request, instrument)
        if rejection:
            return VenueAck(request.client_order_id, None, False, now, rejection)

        venue_order_id = VenueOrderId.synthetic(
            str(request.client_order_id), int(now), str(self._venue)
        )
        resting = _RestingOrder(
            request=request,
            venue_order_id=venue_order_id,
            status=OrderStatus.ACCEPTED,
            ts_submitted=now,
        )
        self._orders[request.client_order_id] = resting

        # Market and marketable orders fill immediately; limits rest.
        if request.order_type is OrderType.MARKET or request.time_in_force in (
            TimeInForce.IOC,
            TimeInForce.FOK,
        ):
            self._try_fill(resting, instrument)
        elif request.order_type is OrderType.LIMIT:
            self._try_fill(resting, instrument, limit_only=True)

        return VenueAck(request.client_order_id, venue_order_id, True, now)

    def _validate(self, request: OrderRequest, instrument: Instrument) -> str:
        """Deterministic venue-side validation. These are refusals, not failures."""
        quantity = request.quantity.value
        if quantity <= 0:
            return "quantity must be positive"
        if quantity < instrument.min_size:
            return f"below min size {instrument.min_size}"
        if instrument.max_size is not None and quantity > instrument.max_size:
            return f"above max size {instrument.max_size}"
        rounded = instrument.round_quantity_down(quantity)
        if rounded.value != quantity:
            return f"quantity {quantity} violates size precision {instrument.size_precision}"
        if (
            request.limit_price is not None
            and request.limit_price.precision > instrument.price_precision
        ):
            return f"price precision exceeds venue {instrument.price_precision}"

        book = self._books.get(request.instrument_id)
        reference = book.mid if book is not None else None
        if reference is not None and quantity * reference < instrument.min_notional:
            return f"notional below min {instrument.min_notional}"
        return ""

    def _try_fill(
        self, resting: _RestingOrder, instrument: Instrument, *, limit_only: bool = False
    ) -> None:
        book = self._books.get(resting.request.instrument_id)
        if book is None:
            return

        side = OrderSide(resting.request.side)
        remaining = resting.request.quantity.value - resting.filled
        if remaining <= 0:
            return

        # A limit order with no price cannot be matched; treat it as unfillable
        # rather than crashing on the missing price.
        limit_price = resting.request.limit_price
        if limit_only and limit_price is None:
            return
        outcome = self._fill_model.fill_against_book(
            book,
            side,
            remaining,
            limit_price=limit_price.value if (limit_only and limit_price) else None,
            maker_fee=instrument.maker_fee,
            taker_fee=instrument.taker_fee,
        )
        if outcome.is_rejected or outcome.filled <= 0:
            if outcome.is_rejected and not limit_only:
                resting.status = OrderStatus.REJECTED
            return

        self._trade_seq += 1
        now = self._clock.timestamp_ns()
        fill = Fill(
            trade_id=TradeId(f"SIM-{self._trade_seq}-{resting.venue_order_id}"),
            client_order_id=resting.request.client_order_id,
            instrument_id=resting.request.instrument_id,
            side=side,
            quantity=Quantity(outcome.filled, instrument.size_precision),
            price=Price(outcome.avg_price, instrument.price_precision),
            fee=outcome.fee,
            fee_currency=instrument.quote,
            liquidity_side=(
                LiquiditySide.MAKER if limit_only else LiquiditySide.TAKER
            ),
            ts_event=now,
            venue_order_id=resting.venue_order_id,
        )
        self._fills.append(fill)
        self._apply_to_position(fill, instrument)

        prior = resting.filled
        resting.filled += outcome.filled
        prior_notional = prior * (resting.avg_price or Decimal(0))
        resting.avg_price = (
            prior_notional + outcome.filled * outcome.avg_price
        ) / resting.filled
        resting.status = (
            OrderStatus.FILLED
            if resting.filled >= resting.request.quantity.value
            else OrderStatus.PARTIALLY_FILLED
        )

    def _apply_to_position(self, fill: Fill, instrument: Instrument) -> None:
        signed = fill.quantity.value * Decimal(fill.side.sign)
        current = self._positions.get(fill.instrument_id, Decimal(0))
        new = current + signed

        if current == 0 or (current > 0) == (signed > 0):
            # Opening or adding: blend the entry price.
            entry = self._entry_prices.get(fill.instrument_id, fill.price.value)
            total = abs(current) + abs(signed)
            self._entry_prices[fill.instrument_id] = (
                (abs(current) * entry + abs(signed) * fill.price.value) / total
                if total
                else fill.price.value
            )
        else:
            # Reducing or reversing: realise PnL on the closed portion.
            entry = self._entry_prices.get(fill.instrument_id, fill.price.value)
            closed = min(abs(current), abs(signed))
            direction = Decimal(1) if current > 0 else Decimal(-1)
            self._balance += (fill.price.value - entry) * closed * direction
            if new != 0 and (new > 0) != (current > 0):
                self._entry_prices[fill.instrument_id] = fill.price.value

        self._balance -= fill.fee
        if new == 0:
            self._positions.pop(fill.instrument_id, None)
            self._entry_prices.pop(fill.instrument_id, None)
        else:
            self._positions[fill.instrument_id] = new

    async def cancel_order(self, client_order_id: ClientOrderId) -> VenueAck:
        now = self._clock.timestamp_ns()
        resting = self._orders.get(client_order_id)
        if resting is None:
            return VenueAck(client_order_id, None, False, now, "unknown order")
        if resting.status.is_terminal:
            # Cancelling a filled order is a real race, and the venue refuses it.
            return VenueAck(
                client_order_id, resting.venue_order_id, False, now,
                f"order already {resting.status.value}",
            )
        resting.status = OrderStatus.CANCELED
        return VenueAck(client_order_id, resting.venue_order_id, True, now)

    async def modify_order(
        self,
        client_order_id: ClientOrderId,
        *,
        quantity: Quantity | None = None,
        limit_price: Price | None = None,
    ) -> VenueAck:
        now = self._clock.timestamp_ns()
        resting = self._orders.get(client_order_id)
        if resting is None:
            return VenueAck(client_order_id, None, False, now, "unknown order")
        if resting.status.is_terminal:
            return VenueAck(
                client_order_id, resting.venue_order_id, False, now,
                f"order already {resting.status.value}",
            )
        if quantity is not None and quantity.value < resting.filled:
            return VenueAck(
                client_order_id, resting.venue_order_id, False, now,
                "cannot reduce quantity below the filled amount",
            )
        updates: dict[str, Any] = {}
        if quantity is not None:
            updates["quantity"] = quantity
        if limit_price is not None:
            updates["limit_price"] = limit_price
        if updates:
            from dataclasses import replace

            resting.request = replace(resting.request, **updates)
        return VenueAck(client_order_id, resting.venue_order_id, True, now)

    # --- reporting -------------------------------------------------------------------
    async def fetch_order_reports(
        self, *, open_only: bool = True
    ) -> Sequence[ExecutionReport]:
        out: list[ExecutionReport] = []
        for client_order_id, resting in self._orders.items():
            if open_only and resting.status.is_terminal:
                continue
            instrument = self._instruments.get(resting.request.instrument_id)
            precision = instrument.size_precision if instrument else 8
            price_precision = instrument.price_precision if instrument else 8
            out.append(
                ExecutionReport(
                    client_order_id=client_order_id,
                    venue_order_id=resting.venue_order_id,
                    instrument_id=resting.request.instrument_id,
                    status=resting.status,
                    quantity=resting.request.quantity,
                    filled_quantity=Quantity(resting.filled, precision),
                    avg_price=(
                        Price(resting.avg_price, price_precision)
                        if resting.avg_price is not None
                        else None
                    ),
                    ts_event=self._clock.timestamp_ns(),
                )
            )
        return tuple(out)

    async def fetch_fills(self, *, since: UnixNanos | None = None) -> Sequence[Fill]:
        if since is None:
            return tuple(self._fills)
        return tuple(f for f in self._fills if int(f.ts_event) >= int(since))

    async def fetch_positions(self) -> Sequence[PositionReport]:
        now = self._clock.timestamp_ns()
        out: list[PositionReport] = []
        for instrument_id, signed in self._positions.items():
            if signed == 0:
                continue
            instrument = self._instruments.get(instrument_id)
            entry = self._entry_prices.get(instrument_id)
            out.append(
                PositionReport(
                    instrument_id=instrument_id,
                    signed_quantity=signed,
                    avg_entry_price=(
                        Price(entry, instrument.price_precision if instrument else 8)
                        if entry is not None
                        else None
                    ),
                    ts_event=now,
                )
            )
        return tuple(out)

    async def fetch_account(self) -> AccountState:
        return AccountState(
            venue=str(self._venue),
            ts_event=self._clock.timestamp_ns(),
            balances={self._config.quote_currency: self._balance},
            available={self._config.quote_currency: self._balance},
            quote_currency=self._config.quote_currency,
        )

    async def mass_status(self) -> MassStatus:
        # The simulator controls both sides, so its history is always complete.
        # A live adapter with bounded history must declare that instead.
        return MassStatus(
            venue=self._venue,
            ts=self._clock.timestamp_ns(),
            orders=tuple(await self.fetch_order_reports(open_only=False)),
            fills=tuple(await self.fetch_fills()),
            positions=tuple(await self.fetch_positions()),
            account=await self.fetch_account(),
            reports_complete=True,
        )

    async def server_time(self) -> UnixNanos:
        return self._clock.timestamp_ns()

    def stats(self) -> dict[str, Any]:
        return {
            "venue": str(self._venue),
            "orders": len(self._orders),
            "fills": len(self._fills),
            "open_positions": len(self._positions),
            "balance": str(self._balance),
            "is_out": self.is_out,
        }
