"""Order book maintenance from a snapshot + delta stream.

The canonical nonce-gated reconstruction (CCXT's ``ws/OrderBook.ts``):

    subscribe -> buffer deltas
    fetch REST snapshot (carrying a nonce)
    discard buffered deltas with nonce <= snapshot.nonce
    apply the remainder in nonce order
    stream live deltas, asserting nonce == last + 1
        on gap -> clear, resubscribe, repeat

A gap is a **resubscribe**, never a patch. A book patched over a missing delta is a
book you cannot trust, and it silently poisons every downstream depth calculation
and every simulated fill.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum, unique

from core.domain.enums import DataQuality
from core.domain.identifiers import InstrumentId
from core.domain.market import BookLevel, OrderBook
from core.domain.primitives import Price, Quantity, UnixNanos

__all__ = ["BookDelta", "BookMaintainer", "BookState"]


@unique
class BookState(StrEnum):
    AWAITING_SNAPSHOT = "AWAITING_SNAPSHOT"
    SYNCED = "SYNCED"
    GAPPED = "GAPPED"  # resubscribe required


@dataclass(frozen=True, slots=True)
class BookDelta:
    """An incremental book update. A zero size deletes the level."""

    instrument_id: InstrumentId
    ts_event: UnixNanos
    sequence: int
    bids: tuple[tuple[Decimal, Decimal], ...] = ()
    asks: tuple[tuple[Decimal, Decimal], ...] = ()


@dataclass
class BookMaintainer:
    """Maintains one instrument's book across snapshots and deltas."""

    instrument_id: InstrumentId
    price_precision: int = 2
    size_precision: int = 4
    depth: int = 20

    state: BookState = BookState.AWAITING_SNAPSHOT
    last_sequence: int | None = None
    gap_count: int = 0
    duplicate_count: int = 0
    resync_count: int = 0

    _bids: dict[Decimal, Decimal] = field(default_factory=dict, repr=False)
    _asks: dict[Decimal, Decimal] = field(default_factory=dict, repr=False)
    _buffer: list[BookDelta] = field(default_factory=list, repr=False)
    _ts_event: UnixNanos = field(default_factory=lambda: UnixNanos(0), repr=False)

    def buffer_delta(self, delta: BookDelta) -> None:
        """Hold a delta that arrived before the snapshot."""
        self._buffer.append(delta)

    def apply_snapshot(self, book: OrderBook) -> None:
        """Install a snapshot and replay buffered deltas newer than its nonce."""
        self._bids = {level.price.value: level.size.value for level in book.bids}
        self._asks = {level.price.value: level.size.value for level in book.asks}
        self.last_sequence = book.sequence
        self._ts_event = book.ts_event
        self.state = BookState.SYNCED

        if self._buffer:
            pending = sorted(self._buffer, key=lambda d: d.sequence)
            self._buffer.clear()
            for delta in pending:
                if book.sequence is not None and delta.sequence <= book.sequence:
                    continue  # already reflected in the snapshot
                self.apply_delta(delta)

    def apply_delta(self, delta: BookDelta) -> bool:
        """Apply a delta. Returns False if it was rejected (duplicate or gap)."""
        if self.state is BookState.AWAITING_SNAPSHOT:
            self.buffer_delta(delta)
            return False

        if self.last_sequence is not None:
            if delta.sequence <= self.last_sequence:
                self.duplicate_count += 1
                return False  # redelivery; idempotent no-op
            if delta.sequence != self.last_sequence + 1:
                # A missing delta means the book is wrong in ways we cannot see.
                self.gap_count += 1
                self.state = BookState.GAPPED
                return False

        for price, size in delta.bids:
            self._set(self._bids, price, size)
        for price, size in delta.asks:
            self._set(self._asks, price, size)
        self.last_sequence = delta.sequence
        self._ts_event = delta.ts_event
        return True

    @staticmethod
    def _set(side: dict[Decimal, Decimal], price: Decimal, size: Decimal) -> None:
        if size <= 0:
            side.pop(price, None)
        else:
            side[price] = size

    def mark_resynced(self) -> None:
        """Record that a resubscribe is under way after a gap."""
        self.resync_count += 1
        self.state = BookState.AWAITING_SNAPSHOT
        self.last_sequence = None
        self._bids.clear()
        self._asks.clear()
        self._buffer.clear()

    @property
    def needs_resync(self) -> bool:
        return self.state is BookState.GAPPED

    def build(self, ts_init: UnixNanos | None = None) -> OrderBook:
        """Materialise the current book.

        A gapped book is emitted with ``quality=SUSPECT`` rather than withheld: the
        consumer needs to know the book exists and is untrustworthy, not merely
        that no book arrived.
        """
        bids = tuple(
            BookLevel(
                price=Price(p, self.price_precision), size=Quantity(s, self.size_precision)
            )
            for p, s in sorted(self._bids.items(), key=lambda kv: kv[0], reverse=True)[: self.depth]
        )
        asks = tuple(
            BookLevel(
                price=Price(p, self.price_precision), size=Quantity(s, self.size_precision)
            )
            for p, s in sorted(self._asks.items(), key=lambda kv: kv[0])[: self.depth]
        )
        quality = DataQuality.SUSPECT if self.state is not BookState.SYNCED else DataQuality.OK
        if bids and asks and bids[0].price >= asks[0].price:
            quality = DataQuality.SUSPECT
        return OrderBook(
            instrument_id=self.instrument_id,
            ts_event=self._ts_event,
            ts_init=ts_init if ts_init is not None else self._ts_event,
            bids=bids,
            asks=asks,
            sequence=self.last_sequence,
            quality=quality,
            source="book_maintainer",
        )
