"""Market data domain models.

Every record carries the four mandatory provenance fields from
DATA_ARCHITECTURE.md sec. 1: ``ts_event`` (venue-assigned), ``ts_init`` (our
receipt), ``source``, and ``quality`` — plus ``raw``, the undecoded venue payload.

Retaining ``raw`` is CCXT's ``info`` rule: our normalization will be wrong about
something, and the raw record is what makes that recoverable rather than lost.
"""

from __future__ import annotations

import itertools
from decimal import Decimal
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.domain.enums import DataQuality, InstrumentKind, OrderSide
from core.domain.identifiers import InstrumentId, TradeId, VenueId
from core.domain.primitives import Price, Quantity, UnixNanos

__all__ = [
    "BookLevel",
    "Candle",
    "DomainModel",
    "FundingRate",
    "Instrument",
    "MarketSnapshot",
    "OrderBook",
    "Tick",
]


class DomainModel(BaseModel):
    """Immutable, strictly-validated base for every domain record."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
        validate_assignment=True,
        str_strip_whitespace=True,
    )


class _TimestampedRecord(DomainModel):
    """Base for anything ingested from outside the system boundary."""

    ts_event: UnixNanos = Field(description="When the event occurred, per the venue")
    ts_init: UnixNanos = Field(description="When we received it")
    quality: DataQuality = DataQuality.OK
    source: str = Field(default="", description="Venue, endpoint, transport")
    raw: dict[str, Any] = Field(default_factory=dict, repr=False)

    @model_validator(mode="after")
    def _check_causality(self) -> Self:
        # ts_init < ts_event means we received an event before the venue says it
        # happened: either clock skew or a unit error. Either way the record's
        # timestamps cannot both be trusted, so it is flagged rather than dropped.
        if (
            self.ts_init
            and self.ts_event
            and self.ts_init < self.ts_event
            and self.quality is DataQuality.OK
        ):
            raise ValueError(
                f"ts_init ({self.ts_init}) precedes ts_event ({self.ts_event}); "
                "mark quality=SUSPECT if this is known venue clock skew"
            )
        return self

    @property
    def ingest_latency_ns(self) -> int:
        return int(self.ts_init) - int(self.ts_event)


class Instrument(DomainModel):
    """A tradeable instrument with the venue metadata the risk engine needs.

    ``price_precision``/``size_precision`` and the min/max limits come from venue
    metadata and are enforced before submission, so an order the venue would reject
    never leaves the process (EXECUTION_ARCHITECTURE.md sec. 5).

    ``listed_at``/``delisted_at`` make the universe point-in-time, which is what
    controls survivorship bias (ADR-017).
    """

    instrument_id: InstrumentId
    venue: VenueId
    symbol: str = Field(min_length=1, description="Venue-native symbol")
    base: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    kind: InstrumentKind = InstrumentKind.SPOT
    settle: str | None = None

    price_precision: int = Field(default=8, ge=0, le=18)
    size_precision: int = Field(default=8, ge=0, le=18)
    tick_size: Decimal = Field(default=Decimal("0.00000001"), gt=0)
    min_size: Decimal = Field(default=Decimal(0), ge=0)
    max_size: Decimal | None = Field(default=None, gt=0)
    min_notional: Decimal = Field(default=Decimal(0), ge=0)
    max_notional: Decimal | None = Field(default=None, gt=0)

    contract_size: Decimal = Field(default=Decimal(1), gt=0)
    is_inverse: bool = False
    max_leverage: Decimal = Field(default=Decimal(1), ge=1)

    maker_fee: Decimal = Field(default=Decimal(0))
    taker_fee: Decimal = Field(default=Decimal(0))
    funding_interval_ns: int | None = Field(default=None, gt=0)

    listed_at: UnixNanos | None = None
    delisted_at: UnixNanos | None = None
    active: bool = True
    raw: dict[str, Any] = Field(default_factory=dict, repr=False)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.max_size is not None and self.min_size > self.max_size:
            raise ValueError(f"min_size {self.min_size} exceeds max_size {self.max_size}")
        if (
            self.delisted_at is not None
            and self.listed_at is not None
            and int(self.delisted_at) < int(self.listed_at)
        ):
            raise ValueError("delisted_at precedes listed_at")
        if self.instrument_id.venue != self.venue:
            raise ValueError(
                f"instrument_id venue {self.instrument_id.venue!r} != venue {self.venue!r}"
            )
        if self.kind is InstrumentKind.PERPETUAL and self.funding_interval_ns is None:
            raise ValueError("PERPETUAL instruments must declare funding_interval_ns")
        return self

    @property
    def is_linear(self) -> bool:
        return not self.is_inverse

    @property
    def is_derivative(self) -> bool:
        return self.kind is not InstrumentKind.SPOT

    def was_live_at(self, ts: UnixNanos) -> bool:
        """Point-in-time listing check — the basis of the survivorship-free universe."""
        if self.listed_at is not None and int(ts) < int(self.listed_at):
            return False
        return not (self.delisted_at is not None and int(ts) >= int(self.delisted_at))

    def make_price(self, value: Any) -> Price:
        return Price(value, self.price_precision)

    def make_quantity(self, value: Any) -> Quantity:
        return Quantity(value, self.size_precision)

    def round_quantity_down(self, value: Any) -> Quantity:
        """Round a size down to venue precision.

        Always down (ADR-018): rounding up can turn an affordable order unaffordable
        and can push a position past a limit that was checked before rounding.
        """
        from core.domain.primitives import to_decimal

        dec = to_decimal(value)
        if dec <= 0:
            return Quantity(0, self.size_precision)
        quantum = Decimal(1).scaleb(-self.size_precision)
        return Quantity(dec.quantize(quantum, rounding="ROUND_DOWN"), self.size_precision)

    def round_quantity_up(self, value: Any) -> Quantity:
        """Round a size up to venue precision, capped by nothing here.

        The mirror of ``round_quantity_down`` and used only for *reductions*, where
        the asymmetry reverses: rounding a deleveraging sell down leaves the book
        fractionally over its limit and the breach never clears. Never use this to
        size an entry.
        """
        from core.domain.primitives import to_decimal

        dec = to_decimal(value)
        if dec <= 0:
            return Quantity(0, self.size_precision)
        quantum = Decimal(1).scaleb(-self.size_precision)
        return Quantity(dec.quantize(quantum, rounding="ROUND_UP"), self.size_precision)

    def notional(self, quantity: Quantity, price: Price) -> Decimal:
        """Notional value in quote currency, honouring inverse-contract economics."""
        if self.is_inverse:
            if price.value == 0:
                raise ValueError("cannot compute inverse notional at zero price")
            return quantity.value * self.contract_size / price.value
        return quantity.value * self.contract_size * price.value


class Candle(_TimestampedRecord):
    """An OHLCV bar.

    ``ts_event`` is the bar's **open** time and ``ts_close`` its close. ``is_closed``
    distinguishes a settled bar from one still forming: a forming bar must never be
    treated as closed, which is lookahead of the most direct kind
    (DATA_ARCHITECTURE.md sec. 2.3).
    """

    instrument_id: InstrumentId
    timeframe: str = Field(min_length=1, description="e.g. 1m, 5m, 1h")
    open: Price
    high: Price
    low: Price
    close: Price
    volume: Quantity
    ts_close: UnixNanos
    is_closed: bool = True
    trade_count: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_ohlc(self) -> Self:
        if self.high < self.low:
            raise ValueError(f"high {self.high} below low {self.low}")
        for name, value in (("open", self.open), ("close", self.close)):
            if not (self.low <= value <= self.high):
                raise ValueError(f"{name} {value} outside [low={self.low}, high={self.high}]")
        if int(self.ts_close) <= int(self.ts_event):
            raise ValueError("ts_close must be after ts_event (the bar's open time)")
        return self

    @property
    def ts_open(self) -> UnixNanos:
        return self.ts_event

    @property
    def is_available_at(self) -> UnixNanos:
        """When this bar first became usable: its close, never its open.

        Point-in-time gating uses this. A strategy deciding at time T may read a bar
        only if ``is_available_at <= T``.
        """
        return self.ts_close

    @property
    def range(self) -> Decimal:
        return self.high.value - self.low.value

    @property
    def typical_price(self) -> Decimal:
        return (self.high.value + self.low.value + self.close.value) / 3


class Tick(_TimestampedRecord):
    """A single executed trade."""

    instrument_id: InstrumentId
    price: Price
    size: Quantity
    aggressor_side: OrderSide | None = None
    trade_id: TradeId | None = None

    @property
    def notional(self) -> Decimal:
        return self.price.value * self.size.value


class BookLevel(DomainModel):
    price: Price
    size: Quantity


class OrderBook(_TimestampedRecord):
    """An L2 order book snapshot.

    ``sequence`` is the venue's nonce; gaps in it are the detection mechanism for
    lost websocket deltas. A book whose sequence gapped is rebuilt from a fresh
    snapshot, never patched (DATA_ARCHITECTURE.md sec. 2.4).
    """

    instrument_id: InstrumentId
    bids: tuple[BookLevel, ...] = ()
    asks: tuple[BookLevel, ...] = ()
    sequence: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_ordering(self) -> Self:
        for name, levels, descending in (("bids", self.bids, True), ("asks", self.asks, False)):
            for prev, cur in itertools.pairwise(levels):
                if descending and prev.price <= cur.price:
                    raise ValueError(f"{name} must be strictly descending by price")
                if not descending and prev.price >= cur.price:
                    raise ValueError(f"{name} must be strictly ascending by price")
        # A crossed book is a real (transient) venue condition, but acting on it
        # produces nonsense fills, so it must be visibly marked.
        if (
            self.bids
            and self.asks
            and self.bids[0].price >= self.asks[0].price
            and self.quality is DataQuality.OK
        ):
            raise ValueError(
                f"crossed book: best bid {self.bids[0].price} >= best ask "
                f"{self.asks[0].price}; mark quality=SUSPECT to accept"
            )
        return self

    @property
    def best_bid(self) -> Price | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Price | None:
        return self.asks[0].price if self.asks else None

    @property
    def mid(self) -> Decimal | None:
        if self.bids and self.asks:
            return (self.bids[0].price.value + self.asks[0].price.value) / 2
        return None

    @property
    def spread(self) -> Decimal | None:
        if self.bids and self.asks:
            return self.asks[0].price.value - self.bids[0].price.value
        return None

    @property
    def spread_bps(self) -> Decimal | None:
        mid, spread = self.mid, self.spread
        if mid is None or spread is None or mid == 0:
            return None
        return spread / mid * Decimal(10_000)

    def depth(self, side: OrderSide) -> Decimal:
        levels = self.asks if side is OrderSide.BUY else self.bids
        return sum((level.size.value for level in levels), Decimal(0))

    def walk(self, side: OrderSide, quantity: Decimal) -> tuple[Decimal, Decimal]:
        """Walk the book consuming ``quantity``.

        Returns ``(filled_quantity, notional_cost)``. The average fill price is
        ``notional / filled``. This is what makes simulated slippage a function of
        observed depth rather than a constant (EXECUTION_ARCHITECTURE.md sec. 8).

        Fills only what the visible book supports: the shortfall is the caller's to
        handle, and pretending otherwise is the classic backtest lie.
        """
        if quantity <= 0:
            return Decimal(0), Decimal(0)
        levels = self.asks if side is OrderSide.BUY else self.bids
        remaining = quantity
        notional = Decimal(0)
        for level in levels:
            if remaining <= 0:
                break
            take = min(remaining, level.size.value)
            notional += take * level.price.value
            remaining -= take
        return quantity - remaining, notional


class FundingRate(_TimestampedRecord):
    """A perpetual funding rate.

    ``is_realized`` separates a settled rate from a prediction. Treating a predicted
    rate as realized is lookahead; both are legitimate inputs but they are not the
    same fact (DATA_ARCHITECTURE.md sec. 5.2).
    """

    instrument_id: InstrumentId
    rate: Decimal
    funding_time: UnixNanos
    is_realized: bool = True


class MarketSnapshot(DomainModel):
    """The market state for one instrument at one decision time.

    This is what a strategy sees. It is assembled by the market-state cache, and
    ``as_of`` is the decision time — every field within must have been *available*
    at or before it.
    """

    instrument_id: InstrumentId
    as_of: UnixNanos
    last_price: Price | None = None
    book: OrderBook | None = None
    latest_candle: Candle | None = None
    funding_rate: FundingRate | None = None
    quality: DataQuality = DataQuality.OK
    staleness_ns: int = Field(default=0, ge=0)

    @property
    def is_stale(self) -> bool:
        return self.quality is DataQuality.STALE

    @property
    def is_tradeable(self) -> bool:
        """Whether this snapshot is fit to trade on.

        Stale or suspect data is a risk event, not a data event: acting on it is the
        failure. The risk engine enforces this uniformly rather than trusting each
        strategy to check (RISK_ARCHITECTURE.md sec. 2, check 5).
        """
        return self.quality.is_trustworthy and self.reference_price is not None

    @property
    def reference_price(self) -> Price | None:
        """Best available mark: book mid, else last trade, else last close."""
        if self.book is not None and self.book.mid is not None:
            precision = self.book.bids[0].price.precision if self.book.bids else 8
            return Price(self.book.mid, precision)
        if self.last_price is not None:
            return self.last_price
        if self.latest_candle is not None and self.latest_candle.is_closed:
            return self.latest_candle.close
        return None
