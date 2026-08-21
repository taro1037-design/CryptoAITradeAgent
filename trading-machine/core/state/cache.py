"""The in-memory cache: "what is true now".

The cache is a **write-through projection**, never the source of truth (ADR-004).
It is rebuildable from the event store plus a snapshot, and on restart it is
reconciled against the venue before trading is enabled.

Market fields carry staleness deadlines. Stale data is a first-class *state*, not an
absence: a strategy reading a stale field gets a value flagged ``STALE`` and is
suppressed by risk policy, rather than a ``None`` to mishandle or a stale value that
looks fresh (DATA_ARCHITECTURE.md sec. 4).
"""

from __future__ import annotations

from collections import defaultdict, deque
from decimal import Decimal
from typing import Any

from core.domain.enums import DataQuality, TradingState
from core.domain.identifiers import (
    ClientOrderId,
    InstrumentId,
    PositionId,
    StrategyId,
    VenueId,
)
from core.domain.market import Candle, FundingRate, Instrument, MarketSnapshot, OrderBook, Tick
from core.domain.portfolio import Portfolio
from core.domain.primitives import UnixNanos
from core.domain.trading import AccountState, Fill, Order, Position

__all__ = ["Cache"]

_DEFAULT_BAR_HISTORY = 1000


class Cache:
    """Indexed in-memory state for the trading core."""

    def __init__(
        self,
        *,
        staleness_deadline_ns: int = 60_000_000_000,
        bar_history: int = _DEFAULT_BAR_HISTORY,
    ) -> None:
        self._staleness_ns = staleness_deadline_ns
        self._bar_history = bar_history

        self._instruments: dict[InstrumentId, Instrument] = {}
        self._books: dict[InstrumentId, OrderBook] = {}
        self._ticks: dict[InstrumentId, Tick] = {}
        self._bars: dict[tuple[InstrumentId, str], deque[Candle]] = defaultdict(
            lambda: deque(maxlen=bar_history)
        )
        self._funding: dict[InstrumentId, FundingRate] = {}

        self._orders: dict[ClientOrderId, Order] = {}
        self._orders_by_instrument: dict[InstrumentId, set[ClientOrderId]] = defaultdict(set)
        self._fills: dict[ClientOrderId, list[Fill]] = defaultdict(list)
        self._seen_trade_ids: set[str] = set()

        self._positions: dict[PositionId, Position] = {}
        self._position_index: dict[tuple[InstrumentId, StrategyId], PositionId] = {}

        self._accounts: dict[VenueId, AccountState] = {}
        self._trading_state = TradingState.ACTIVE
        self._cash = Decimal(0)
        self._quote_currency = "USDT"
        self._peak_equity = Decimal(0)
        self._realized_pnl = Decimal(0)
        self._fees_paid = Decimal(0)
        self._funding_paid = Decimal(0)

    # --- instruments -------------------------------------------------------------
    def add_instrument(self, instrument: Instrument) -> None:
        self._instruments[instrument.instrument_id] = instrument

    def instrument(self, instrument_id: InstrumentId) -> Instrument | None:
        return self._instruments.get(instrument_id)

    @property
    def instruments(self) -> tuple[Instrument, ...]:
        return tuple(self._instruments.values())

    def universe_at(self, ts: UnixNanos) -> tuple[Instrument, ...]:
        """Point-in-time universe, including instruments later delisted (ADR-017)."""
        return tuple(i for i in self._instruments.values() if i.was_live_at(ts))

    # --- market data -------------------------------------------------------------
    def update_book(self, book: OrderBook) -> None:
        existing = self._books.get(book.instrument_id)
        # Reject out-of-order books: a late snapshot overwriting a newer one would
        # silently rewind the market state.
        if existing is not None and int(book.ts_event) < int(existing.ts_event):
            return
        self._books[book.instrument_id] = book

    def update_tick(self, tick: Tick) -> None:
        existing = self._ticks.get(tick.instrument_id)
        if existing is not None and int(tick.ts_event) < int(existing.ts_event):
            return
        self._ticks[tick.instrument_id] = tick

    def update_bar(self, candle: Candle) -> None:
        """Append or replace a bar.

        A venue streaming a forming candle re-sends the same open time with growing
        volume. Appending would produce duplicate bars, so a matching open time
        **replaces** (DATA_ARCHITECTURE.md sec. 2.3).
        """
        key = (candle.instrument_id, candle.timeframe)
        bars = self._bars[key]
        if bars and int(bars[-1].ts_event) == int(candle.ts_event):
            bars[-1] = candle
        elif bars and int(candle.ts_event) < int(bars[-1].ts_event):
            return  # out of order; the catalog handles backfill, not the live cache
        else:
            bars.append(candle)

    def update_funding(self, funding: FundingRate) -> None:
        self._funding[funding.instrument_id] = funding

    def book(self, instrument_id: InstrumentId) -> OrderBook | None:
        return self._books.get(instrument_id)

    def bars(
        self, instrument_id: InstrumentId, timeframe: str, *, closed_only: bool = True
    ) -> tuple[Candle, ...]:
        """Bar history, oldest first.

        ``closed_only`` defaults True: a forming bar is not a fact yet, and handing
        one to a strategy is lookahead.
        """
        bars = tuple(self._bars.get((instrument_id, timeframe), ()))
        return tuple(b for b in bars if b.is_closed) if closed_only else bars

    def latest_bar(
        self, instrument_id: InstrumentId, timeframe: str, *, closed_only: bool = True
    ) -> Candle | None:
        bars = self.bars(instrument_id, timeframe, closed_only=closed_only)
        return bars[-1] if bars else None

    def snapshot(
        self, instrument_id: InstrumentId, as_of: UnixNanos, timeframe: str = "1h"
    ) -> MarketSnapshot:
        """Assemble the market state a strategy sees, with staleness assessed.

        Only data *available* at ``as_of`` is included: a bar is admitted on its
        close, never its open, which is the mechanical prevention of lookahead.
        """
        book = self._books.get(instrument_id)
        if book is not None and int(book.ts_event) > int(as_of):
            book = None
        tick = self._ticks.get(instrument_id)
        if tick is not None and int(tick.ts_event) > int(as_of):
            tick = None

        candle: Candle | None = None
        for bar in reversed(self._bars.get((instrument_id, timeframe), ())):
            if bar.is_closed and int(bar.is_available_at) <= int(as_of):
                candle = bar
                break

        funding = self._funding.get(instrument_id)
        if funding is not None and int(funding.ts_event) > int(as_of):
            funding = None

        freshest = max(
            (int(x.ts_event) for x in (book, tick, candle) if x is not None), default=None
        )
        if freshest is None:
            staleness, quality = 0, DataQuality.SUSPECT
        else:
            staleness = max(0, int(as_of) - freshest)
            quality = DataQuality.STALE if staleness > self._staleness_ns else DataQuality.OK
            # Never launder a degraded source into OK.
            for record in (book, tick, candle):
                if record is not None and not record.quality.is_trustworthy:
                    quality = record.quality
                    break

        return MarketSnapshot(
            instrument_id=instrument_id,
            as_of=as_of,
            last_price=tick.price if tick else None,
            book=book,
            latest_candle=candle,
            funding_rate=funding,
            quality=quality,
            staleness_ns=staleness,
        )

    # --- orders ------------------------------------------------------------------
    def add_order(self, order: Order) -> None:
        self._orders[order.client_order_id] = order
        self._orders_by_instrument[order.instrument_id].add(order.client_order_id)

    def order(self, client_order_id: ClientOrderId) -> Order | None:
        return self._orders.get(client_order_id)

    @property
    def orders(self) -> tuple[Order, ...]:
        return tuple(self._orders.values())

    def open_orders(self, instrument_id: InstrumentId | None = None) -> tuple[Order, ...]:
        source = (
            (self._orders[cid] for cid in self._orders_by_instrument[instrument_id])
            if instrument_id is not None
            else self._orders.values()
        )
        return tuple(o for o in source if o.is_open)

    def in_flight_orders(self) -> tuple[Order, ...]:
        """Orders awaiting a venue response. Reconciliation's work queue."""
        return tuple(o for o in self._orders.values() if o.is_in_flight)

    def has_seen_trade(self, trade_id: str) -> bool:
        return trade_id in self._seen_trade_ids

    def add_fill(self, fill: Fill) -> bool:
        """Record a fill. Returns False if it is a duplicate.

        Deduplication by venue trade id is what stops a websocket redelivery or a
        reconciliation re-run from double-counting a position.
        """
        if fill.trade_id in self._seen_trade_ids:
            return False
        self._seen_trade_ids.add(fill.trade_id)
        self._fills[fill.client_order_id].append(fill)
        return True

    def fills(self, client_order_id: ClientOrderId) -> tuple[Fill, ...]:
        return tuple(self._fills[client_order_id])

    @property
    def all_fills(self) -> tuple[Fill, ...]:
        return tuple(f for fills in self._fills.values() for f in fills)

    # --- positions ---------------------------------------------------------------
    def upsert_position(self, position: Position) -> None:
        self._positions[position.position_id] = position
        key = (position.instrument_id, position.strategy_id)
        if position.is_open:
            self._position_index[key] = position.position_id
        else:
            self._position_index.pop(key, None)

    def position(self, position_id: PositionId) -> Position | None:
        return self._positions.get(position_id)

    def position_for(
        self, instrument_id: InstrumentId, strategy_id: StrategyId
    ) -> Position | None:
        pid = self._position_index.get((instrument_id, strategy_id))
        return self._positions.get(pid) if pid else None

    def net_position(self, instrument_id: InstrumentId) -> Decimal:
        """Signed net quantity across all strategies. What the venue actually holds."""
        return sum(
            (p.signed_quantity for p in self.open_positions() if p.instrument_id == instrument_id),
            Decimal(0),
        )

    def open_positions(self) -> tuple[Position, ...]:
        return tuple(p for p in self._positions.values() if p.is_open)

    @property
    def positions(self) -> tuple[Position, ...]:
        return tuple(self._positions.values())

    # --- account and portfolio ---------------------------------------------------
    def set_cash(self, cash: Decimal, quote_currency: str = "USDT") -> None:
        self._cash = cash
        self._quote_currency = quote_currency
        self._peak_equity = max(self._peak_equity, cash)

    @property
    def cash(self) -> Decimal:
        return self._cash

    def adjust_cash(self, delta: Decimal) -> None:
        self._cash += delta

    def record_costs(
        self, *, fees: Decimal = Decimal(0), funding: Decimal = Decimal(0)
    ) -> None:
        self._fees_paid += fees
        self._funding_paid += funding

    def record_realized_pnl(self, pnl: Decimal) -> None:
        self._realized_pnl += pnl

    def update_account(self, account: AccountState) -> None:
        self._accounts[VenueId(account.venue)] = account

    def account(self, venue: VenueId) -> AccountState | None:
        return self._accounts.get(venue)

    @property
    def trading_state(self) -> TradingState:
        return self._trading_state

    def set_trading_state(self, state: TradingState) -> None:
        self._trading_state = state

    def marks(self, as_of: UnixNanos) -> dict[InstrumentId, Decimal]:
        """Mark prices for every instrument holding an open position."""
        out: dict[InstrumentId, Decimal] = {}
        for position in self.open_positions():
            snap = self.snapshot(position.instrument_id, as_of)
            ref = snap.reference_price
            if ref is not None:
                out[position.instrument_id] = ref.value
        return out

    def portfolio(self, as_of: UnixNanos) -> Portfolio:
        """Build the portfolio projection. Derived, never stored."""
        portfolio = Portfolio(
            ts=as_of,
            cash=self._cash,
            quote_currency=self._quote_currency,
            positions=self.open_positions(),
            marks=self.marks(as_of),
            peak_equity=self._peak_equity,
            realized_pnl=self._realized_pnl,
            fees_paid=self._fees_paid,
            funding_paid=self._funding_paid,
        )
        self._peak_equity = max(self._peak_equity, portfolio.equity)
        return portfolio

    def stats(self) -> dict[str, Any]:
        return {
            "instruments": len(self._instruments),
            "books": len(self._books),
            "orders": len(self._orders),
            "open_orders": len(self.open_orders()),
            "in_flight_orders": len(self.in_flight_orders()),
            "fills": len(self._seen_trade_ids),
            "positions": len(self._positions),
            "open_positions": len(self.open_positions()),
            "trading_state": self._trading_state.value,
            "cash": str(self._cash),
        }
