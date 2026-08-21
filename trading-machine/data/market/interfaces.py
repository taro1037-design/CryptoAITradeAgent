"""Data provider ports.

Strategy code depends on these interfaces and never on a venue. Swapping Binance
for Kraken, or a live feed for a historical catalog, is a constructor argument —
which is what makes one kernel serve research, paper, and live (ADR-002).

The ports are deliberately small (Lumibot's sizing): a new venue should be a day's
work, not a quarter's. Nautilus's adapter surface is richer and more correct and
takes far longer; for a platform whose main risk is never shipping, a tractable
port matters more than a complete one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence

from core.domain.enums import VenueErrorClass
from core.domain.identifiers import InstrumentId, VenueId
from core.domain.market import Candle, FundingRate, Instrument, OrderBook, Tick
from core.domain.primitives import UnixNanos

__all__ = [
    "HistoricalDataProvider",
    "MarketDataProvider",
    "NewsItem",
    "NewsProvider",
    "OrderBookProvider",
    "SentimentProvider",
    "SentimentScore",
    "VenueCapabilities",
    "VenueError",
]


class VenueError(Exception):
    """A venue failure, classified for retry safety (ADR-006).

    The classification — not the call site — decides what happens next:

    * ``DETERMINISTIC_REFUSAL``: the venue understood and refused. Retrying
      identically fails identically. Surface it.
    * ``UNKNOWN_OUTCOME``: we do not know what happened. The order may or may not
      exist. **Never blind-retry a write** — reconcile instead.
    """

    def __init__(
        self,
        message: str,
        *,
        error_class: VenueErrorClass,
        venue: str = "",
        retryable_read: bool = True,
        original: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.venue = venue
        self.retryable_read = retryable_read
        self.original = original

    @property
    def is_deterministic(self) -> bool:
        return self.error_class is VenueErrorClass.DETERMINISTIC_REFUSAL

    @property
    def is_unknown_outcome(self) -> bool:
        return self.error_class is VenueErrorClass.UNKNOWN_OUTCOME

    def __repr__(self) -> str:
        return f"VenueError({str(self)!r}, class={self.error_class.value}, venue={self.venue!r})"


class VenueCapabilities:
    """Two layers of venue knowledge, because they answer different questions.

    Layer 1 (``supports``) is CCXT's ``has``: does the method exist? Layer 2 is
    Freqtrade's ``_ft_has``: how does the venue actually *behave*? CCXT normalizes
    the API surface and not the semantics, and the semantic differences are where
    correctness lives (ADR-005).

    ``supports_atomic_amend`` is the concrete consequence of CCXT's ``'emulated'``
    capability value: where amend is emulated as cancel-then-create, the order
    ceases to exist between the two calls and the market can move. An execution
    algorithm that amends must know this.
    """

    __slots__ = (
        "book_has_checksum",
        "client_order_id_max_len",
        "max_orders_in_flight",
        "ohlcv_partial_candle",
        "ohlcv_volume_currency",
        "order_amounts_in_contracts",
        "rate_limit_per_minute",
        "supports",
        "supports_atomic_amend",
        "supports_stop_orders",
        "trades_pagination",
        "venue",
        "ws_reliable",
    )

    def __init__(
        self,
        venue: VenueId | str,
        *,
        supports: dict[str, bool] | None = None,
        ohlcv_partial_candle: bool = True,
        ohlcv_volume_currency: str = "base",
        trades_pagination: str = "time",
        book_has_checksum: bool = False,
        supports_atomic_amend: bool = False,
        supports_stop_orders: bool = True,
        order_amounts_in_contracts: bool = False,
        client_order_id_max_len: int = 36,
        max_orders_in_flight: int = 50,
        rate_limit_per_minute: int = 1200,
        ws_reliable: bool = True,
    ) -> None:
        self.venue = VenueId(venue)
        self.supports = dict(supports or {})
        # A wrong value here silently corrupts every volume-derived signal, which
        # is why it is an explicit per-venue declaration rather than an assumption.
        if ohlcv_volume_currency not in ("base", "quote"):
            raise ValueError("ohlcv_volume_currency must be 'base' or 'quote'")
        self.ohlcv_partial_candle = ohlcv_partial_candle
        self.ohlcv_volume_currency = ohlcv_volume_currency
        self.trades_pagination = trades_pagination
        self.book_has_checksum = book_has_checksum
        self.supports_atomic_amend = supports_atomic_amend
        self.supports_stop_orders = supports_stop_orders
        self.order_amounts_in_contracts = order_amounts_in_contracts
        self.client_order_id_max_len = client_order_id_max_len
        self.max_orders_in_flight = max_orders_in_flight
        self.rate_limit_per_minute = rate_limit_per_minute
        self.ws_reliable = ws_reliable

    def has(self, method: str) -> bool:
        return bool(self.supports.get(method, False))

    def require(self, method: str) -> None:
        if not self.has(method):
            raise VenueError(
                f"{self.venue} does not support {method}",
                error_class=VenueErrorClass.DETERMINISTIC_REFUSAL,
                venue=str(self.venue),
            )

    def __repr__(self) -> str:
        return f"VenueCapabilities({self.venue!r}, {len(self.supports)} methods)"


class MarketDataProvider(ABC):
    """Live market data. Exchange-agnostic by construction."""

    @property
    @abstractmethod
    def venue(self) -> VenueId: ...

    @property
    @abstractmethod
    def capabilities(self) -> VenueCapabilities: ...

    @abstractmethod
    async def load_instruments(self) -> Sequence[Instrument]: ...

    @abstractmethod
    async def fetch_candles(
        self,
        instrument_id: InstrumentId,
        timeframe: str,
        *,
        since: UnixNanos | None = None,
        limit: int = 500,
    ) -> Sequence[Candle]:
        """Fetch OHLCV.

        Implementations must drop or flag a trailing partial candle according to
        ``capabilities.ohlcv_partial_candle``. A forming bar returned as closed is
        lookahead in its most direct form.
        """

    @abstractmethod
    async def fetch_ticker(self, instrument_id: InstrumentId) -> Tick: ...

    @abstractmethod
    def stream_candles(
        self, instrument_ids: Sequence[InstrumentId], timeframe: str
    ) -> AsyncIterator[Candle]:
        """Stream closed bars. Implementations are async generators."""

    async def fetch_funding_rate(self, instrument_id: InstrumentId) -> FundingRate | None:
        """Perpetual funding. ``None`` where the instrument has none."""
        return None

    async def close(self) -> None:
        return None


class HistoricalDataProvider(ABC):
    """Historical data for research. The ``RESEARCH`` counterpart of the live port."""

    @abstractmethod
    def load_candles(
        self,
        instrument_id: InstrumentId,
        timeframe: str,
        *,
        start: UnixNanos | None = None,
        end: UnixNanos | None = None,
    ) -> Sequence[Candle]:
        """Load bars in ``[start, end)``.

        Implementations must return bars whose ``ts_close <= end``: a bar that
        closes after the requested window has not happened yet from the caller's
        point of view.
        """

    @abstractmethod
    def available_range(
        self, instrument_id: InstrumentId, timeframe: str
    ) -> tuple[UnixNanos, UnixNanos] | None: ...

    def load_instruments(self) -> Sequence[Instrument]:
        return ()

    @property
    def vintage_hash(self) -> str:
        """Content hash of the underlying data.

        Recorded on every research run so "the backtest changed and I don't know
        why" is answerable: a differing hash attributes the change to data
        revision rather than to code (DATA_ARCHITECTURE.md sec. 3.3).
        """
        return ""


class OrderBookProvider(ABC):
    """L2 order book access."""

    @abstractmethod
    async def fetch_order_book(
        self, instrument_id: InstrumentId, *, depth: int = 20
    ) -> OrderBook: ...

    @abstractmethod
    def stream_order_book(
        self, instrument_ids: Sequence[InstrumentId], *, depth: int = 20
    ) -> AsyncIterator[OrderBook]:
        """Stream book snapshots. Implementations are async generators."""


class NewsItem:
    """A news record with publication and ingestion timestamps kept distinct.

    Conflating them is a lookahead: an item ingested now may have been published
    hours ago, and an item published now may not reach us for minutes
    (DATA_ARCHITECTURE.md sec. 5.4).
    """

    __slots__ = (
        "body",
        "headline",
        "instrument_ids",
        "item_id",
        "source",
        "ts_ingested",
        "ts_published",
        "url",
    )

    def __init__(
        self,
        *,
        item_id: str,
        headline: str,
        ts_published: UnixNanos,
        ts_ingested: UnixNanos,
        source: str,
        body: str = "",
        instrument_ids: tuple[InstrumentId, ...] = (),
        url: str = "",
    ) -> None:
        self.item_id = item_id
        self.headline = headline
        self.body = body
        self.ts_published = ts_published
        self.ts_ingested = ts_ingested
        self.source = source
        self.instrument_ids = instrument_ids
        self.url = url

    @property
    def ts_available(self) -> UnixNanos:
        """When this item became usable: the later of publication and ingestion."""
        return UnixNanos(max(int(self.ts_published), int(self.ts_ingested)))

    def __repr__(self) -> str:
        return f"NewsItem({self.item_id!r}, {self.headline[:40]!r})"


class SentimentScore:
    """A versioned sentiment score.

    ``scorer_version`` is part of the identity: re-scoring a corpus produces a new
    feature version, never a rewrite. Otherwise a backtest run today against a
    corpus re-scored last week is irreproducible and nobody notices.
    """

    __slots__ = (
        "instrument_id", "sample_size", "score", "scorer_version", "ts_available", "ts_event",
    )

    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        score: float,
        ts_event: UnixNanos,
        ts_available: UnixNanos,
        scorer_version: str,
        sample_size: int = 0,
    ) -> None:
        if not -1.0 <= score <= 1.0:
            raise ValueError(f"sentiment score must be in [-1, 1], got {score}")
        if int(ts_available) < int(ts_event):
            raise ValueError("ts_available precedes ts_event")
        self.instrument_id = instrument_id
        self.score = score
        self.ts_event = ts_event
        self.ts_available = ts_available
        self.scorer_version = scorer_version
        self.sample_size = sample_size

    def __repr__(self) -> str:
        return f"SentimentScore({self.instrument_id!r}, {self.score:+.2f}, {self.scorer_version!r})"


class NewsProvider(ABC):
    @abstractmethod
    async def fetch_news(
        self,
        instrument_ids: Sequence[InstrumentId],
        *,
        since: UnixNanos | None = None,
        limit: int = 50,
    ) -> Sequence[NewsItem]: ...


class SentimentProvider(ABC):
    @abstractmethod
    async def fetch_sentiment(
        self, instrument_ids: Sequence[InstrumentId], *, as_of: UnixNanos
    ) -> Sequence[SentimentScore]:
        """Sentiment as it was knowable at ``as_of``.

        Implementations must return only scores with ``ts_available <= as_of``.
        """
