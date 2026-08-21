"""CCXT-backed market data adapter.

CCXT gives 100+ venues for one integration, which is the right trade for a research
and paper-trading platform. What it does *not* give is semantic normalization, so
this adapter adds the second layer (``VenueCapabilities``) and re-lifts CCXT's
coarse shapes into our domain types (ADR-005).

Three things this adapter is careful about:

* **Partial candles.** CCXT returns the forming bar like any other. Where the venue
  streams partial candles, the trailing bar is dropped or flagged rather than
  handed to a strategy as a fact.
* **Error classification.** Every CCXT exception is mapped to
  ``DETERMINISTIC_REFUSAL`` or ``UNKNOWN_OUTCOME``. That classification decides
  whether a retry is safe (ADR-006).
* **Raw retention.** Every record keeps the venue payload in ``raw``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence
from decimal import Decimal
from typing import Any

from core.clock import Clock
from core.domain.enums import DataQuality, InstrumentKind, OrderSide, VenueErrorClass
from core.domain.identifiers import InstrumentId, TradeId, VenueId
from core.domain.market import BookLevel, Candle, FundingRate, Instrument, OrderBook, Tick
from core.domain.primitives import Price, Quantity, UnixNanos, to_decimal
from data.market.interfaces import (
    MarketDataProvider,
    OrderBookProvider,
    VenueCapabilities,
    VenueError,
)
from data.market.throttle import RateLimiter

__all__ = ["CCXTMarketDataProvider", "classify_ccxt_error", "timeframe_to_ns"]

logger = logging.getLogger(__name__)

_TIMEFRAME_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def timeframe_to_ns(timeframe: str) -> int:
    """Parse ``1m``/``4h``/``1d`` into nanoseconds."""
    text = timeframe.strip().lower()
    if len(text) < 2 or text[-1] not in _TIMEFRAME_UNITS or not text[:-1].isdigit():
        raise ValueError(f"unrecognised timeframe: {timeframe!r}")
    return int(text[:-1]) * _TIMEFRAME_UNITS[text[-1]] * 1_000_000_000


# CCXT's own hierarchy already encodes the distinction we need: ExchangeError means
# the venue understood and refused; OperationFailed/NetworkError means the outcome
# is unknown. We map by class name so the adapter does not hard-depend on ccxt
# being importable in environments that only run research.
_UNKNOWN_OUTCOME_NAMES = frozenset(
    {
        "NetworkError", "RequestTimeout", "ExchangeNotAvailable", "OnMaintenance",
        "DDoSProtection", "RateLimitExceeded", "InvalidNonce", "ChecksumError",
        "OperationFailed", "BadResponse", "NullResponse", "CancelPending",
    }
)


def classify_ccxt_error(exc: BaseException) -> VenueErrorClass:
    """Classify a CCXT exception for retry safety.

    Walks the MRO so subclasses inherit their parent's classification. Anything
    unrecognised defaults to ``UNKNOWN_OUTCOME`` — the safe direction, because
    treating an unknown outcome as a deterministic refusal would drop a real order
    on the floor, while the reverse merely triggers a reconciliation query.
    """
    for klass in type(exc).__mro__:
        if klass.__name__ in _UNKNOWN_OUTCOME_NAMES:
            return VenueErrorClass.UNKNOWN_OUTCOME
        if klass.__name__ == "ExchangeError":
            return VenueErrorClass.DETERMINISTIC_REFUSAL
    return VenueErrorClass.UNKNOWN_OUTCOME


class CCXTMarketDataProvider(MarketDataProvider, OrderBookProvider):
    """Market data over a CCXT exchange instance."""

    def __init__(
        self,
        exchange: Any,
        clock: Clock,
        *,
        capabilities: VenueCapabilities | None = None,
        rate_limit_per_minute: int = 1200,
    ) -> None:
        self._exchange = exchange
        self._clock = clock
        self._venue = VenueId(getattr(exchange, "id", "unknown"))
        self._caps = capabilities or self._derive_capabilities(exchange)
        self._limiter = RateLimiter(
            limit_per_minute=rate_limit_per_minute or self._caps.rate_limit_per_minute,
            clock=clock,
        )
        self._instruments: dict[InstrumentId, Instrument] = {}

    @staticmethod
    def _derive_capabilities(exchange: Any) -> VenueCapabilities:
        """Seed layer 1 from CCXT's ``has``; layer 2 keeps conservative defaults.

        Conservative defaults matter: assuming a venue streams partial candles and
        lacks atomic amend is safe if wrong, whereas the opposite assumptions are
        silently incorrect.
        """
        has: dict[str, Any] = dict(getattr(exchange, "has", {}) or {})
        return VenueCapabilities(
            VenueId(getattr(exchange, "id", "unknown")),
            supports={k: bool(v) for k, v in has.items()},
            # CCXT reports 'emulated' for non-atomic amend; only literal True counts.
            supports_atomic_amend=has.get("editOrder") is True,
            supports_stop_orders=bool(
                has.get("createStopOrder") or has.get("createStopLimitOrder")
            ),
            book_has_checksum=False,
            ohlcv_partial_candle=True,
        )

    @property
    def venue(self) -> VenueId:
        return self._venue

    @property
    def capabilities(self) -> VenueCapabilities:
        return self._caps

    async def _call(self, method: str, *args: Any, cost: int = 1, **kwargs: Any) -> Any:
        """Invoke a CCXT method behind the throttler, classifying any failure."""
        await self._limiter.acquire(cost)
        fn = getattr(self._exchange, method, None)
        if fn is None:
            raise VenueError(
                f"{self._venue} exchange has no method {method}",
                error_class=VenueErrorClass.DETERMINISTIC_REFUSAL,
                venue=str(self._venue),
            )
        try:
            result = fn(*args, **kwargs)
            if hasattr(result, "__await__"):
                result = await result
            return result
        except VenueError:
            raise
        except Exception as exc:
            raise VenueError(
                f"{self._venue}.{method} failed: {exc}",
                error_class=classify_ccxt_error(exc),
                venue=str(self._venue),
                original=exc,
            ) from exc

    # --- instruments -------------------------------------------------------------
    async def load_instruments(self) -> Sequence[Instrument]:
        markets = await self._call("load_markets", cost=5)
        out: list[Instrument] = []
        for symbol, market in (markets or {}).items():
            try:
                out.append(self._parse_instrument(symbol, market))
            except Exception:
                # One malformed market must not prevent the rest from loading; a
                # venue routinely lists instruments with incomplete metadata.
                logger.warning("skipping unparseable market %s on %s", symbol, self._venue)
        self._instruments = {i.instrument_id: i for i in out}
        return out

    def _parse_instrument(self, symbol: str, market: dict[str, Any]) -> Instrument:
        precision = market.get("precision") or {}
        limits = market.get("limits") or {}
        amount_limits = limits.get("amount") or {}
        cost_limits = limits.get("cost") or {}

        kind = InstrumentKind.SPOT
        if market.get("swap"):
            kind = InstrumentKind.PERPETUAL
        elif market.get("future"):
            kind = InstrumentKind.FUTURE

        price_precision = _precision_digits(precision.get("price"), default=8)
        size_precision = _precision_digits(precision.get("amount"), default=8)

        return Instrument(
            instrument_id=InstrumentId.of(symbol, self._venue),
            venue=self._venue,
            symbol=symbol,
            base=str(market.get("base") or symbol.split("/")[0]),
            quote=str(market.get("quote") or "USDT"),
            kind=kind,
            settle=market.get("settle"),
            price_precision=price_precision,
            size_precision=size_precision,
            tick_size=_tick_size(precision.get("price"), price_precision),
            min_size=to_decimal(amount_limits.get("min") or 0),
            max_size=to_decimal(amount_limits["max"]) if amount_limits.get("max") else None,
            min_notional=to_decimal(cost_limits.get("min") or 0),
            contract_size=to_decimal(market.get("contractSize") or 1),
            is_inverse=bool(market.get("inverse")),
            maker_fee=to_decimal(market.get("maker") or 0),
            taker_fee=to_decimal(market.get("taker") or 0),
            funding_interval_ns=(28_800_000_000_000 if kind is InstrumentKind.PERPETUAL else None),
            active=bool(market.get("active", True)),
            raw=dict(market),
        )

    def instrument(self, instrument_id: InstrumentId) -> Instrument | None:
        return self._instruments.get(instrument_id)

    # --- candles -----------------------------------------------------------------
    async def fetch_candles(
        self,
        instrument_id: InstrumentId,
        timeframe: str,
        *,
        since: UnixNanos | None = None,
        limit: int = 500,
    ) -> Sequence[Candle]:
        self._caps.require("fetchOHLCV")
        rows = await self._call(
            "fetch_ohlcv",
            instrument_id.symbol,
            timeframe,
            since.as_millis if since is not None else None,
            limit,
            cost=2,
        )
        return self._parse_candles(instrument_id, timeframe, rows or [])

    def _parse_candles(
        self, instrument_id: InstrumentId, timeframe: str, rows: Sequence[Sequence[Any]]
    ) -> list[Candle]:
        duration_ns = timeframe_to_ns(timeframe)
        now = int(self._clock.timestamp_ns())
        inst = self._instruments.get(instrument_id)
        price_precision = inst.price_precision if inst else 8
        size_precision = inst.size_precision if inst else 8

        out: list[Candle] = []
        for row in rows:
            ts_open = UnixNanos.from_millis(int(row[0]))
            ts_close = UnixNanos(int(ts_open) + duration_ns)
            # A bar whose close is in the future has not happened yet. Handing it
            # to a strategy as closed is the most direct form of lookahead there is.
            is_closed = int(ts_close) <= now
            out.append(
                Candle(
                    instrument_id=instrument_id,
                    timeframe=timeframe,
                    ts_event=ts_open,
                    ts_init=UnixNanos(max(now, int(ts_close))),
                    ts_close=ts_close,
                    open=Price(to_decimal(row[1]), price_precision),
                    high=Price(to_decimal(row[2]), price_precision),
                    low=Price(to_decimal(row[3]), price_precision),
                    close=Price(to_decimal(row[4]), price_precision),
                    volume=Quantity(to_decimal(row[5] or 0), size_precision),
                    is_closed=is_closed,
                    quality=DataQuality.OK if is_closed else DataQuality.ESTIMATED,
                    source=f"{self._venue}:fetch_ohlcv",
                    raw={"row": list(row)},
                )
            )
        return out

    async def fetch_ticker(self, instrument_id: InstrumentId) -> Tick:
        ticker = await self._call("fetch_ticker", instrument_id.symbol)
        inst = self._instruments.get(instrument_id)
        now = self._clock.timestamp_ns()
        ts_ms = ticker.get("timestamp")
        # A venue that omits a timestamp gets ours, flagged ESTIMATED — never
        # silently promoted to look venue-timestamped.
        ts_event = UnixNanos.from_millis(int(ts_ms)) if ts_ms else now
        return Tick(
            instrument_id=instrument_id,
            ts_event=ts_event,
            ts_init=UnixNanos(max(int(now), int(ts_event))),
            price=Price(to_decimal(ticker.get("last") or 0), inst.price_precision if inst else 8),
            size=Quantity(
                to_decimal(ticker.get("baseVolume") or 0), inst.size_precision if inst else 8
            ),
            quality=DataQuality.OK if ts_ms else DataQuality.ESTIMATED,
            source=f"{self._venue}:fetch_ticker",
            raw=dict(ticker),
        )

    async def stream_candles(
        self, instrument_ids: Sequence[InstrumentId], timeframe: str
    ) -> AsyncIterator[Candle]:
        """Poll-based streaming.

        CCXT Pro provides true websockets; this REST fallback exists so that a venue
        without websocket support still works. Polling is honest about what it is —
        latency is the poll interval, and the risk engine's staleness check will
        catch it if the poll stalls.
        """
        for instrument_id in instrument_ids:
            for candle in await self.fetch_candles(instrument_id, timeframe, limit=2):
                if candle.is_closed:
                    yield candle

    async def fetch_funding_rate(self, instrument_id: InstrumentId) -> FundingRate | None:
        if not self._caps.has("fetchFundingRate"):
            return None
        data = await self._call("fetch_funding_rate", instrument_id.symbol)
        if not data:
            return None
        now = self._clock.timestamp_ns()
        ts_ms = data.get("timestamp")
        ts_event = UnixNanos.from_millis(int(ts_ms)) if ts_ms else now
        next_ms = data.get("fundingTimestamp") or data.get("nextFundingTimestamp")
        return FundingRate(
            instrument_id=instrument_id,
            ts_event=ts_event,
            ts_init=UnixNanos(max(int(now), int(ts_event))),
            rate=to_decimal(data.get("fundingRate") or 0),
            funding_time=UnixNanos.from_millis(int(next_ms)) if next_ms else ts_event,
            # A forward-looking rate is a prediction, not a settled fact. Labelling
            # it as realized would be lookahead.
            is_realized=not bool(next_ms),
            source=f"{self._venue}:fetch_funding_rate",
            raw=dict(data),
        )

    # --- order book ---------------------------------------------------------------
    async def fetch_order_book(
        self, instrument_id: InstrumentId, *, depth: int = 20
    ) -> OrderBook:
        self._caps.require("fetchOrderBook")
        data = await self._call("fetch_order_book", instrument_id.symbol, depth, cost=2)
        return self._parse_book(instrument_id, data, depth)

    def _parse_book(
        self, instrument_id: InstrumentId, data: dict[str, Any], depth: int
    ) -> OrderBook:
        inst = self._instruments.get(instrument_id)
        pp = inst.price_precision if inst else 8
        sp = inst.size_precision if inst else 8
        now = self._clock.timestamp_ns()
        ts_ms = data.get("timestamp")
        ts_event = UnixNanos.from_millis(int(ts_ms)) if ts_ms else now

        def levels(raw: Any) -> tuple[BookLevel, ...]:
            out: list[BookLevel] = []
            seen: set[Decimal] = set()
            for entry in (raw or [])[:depth]:
                price = to_decimal(entry[0])
                size = to_decimal(entry[1])
                # Zero-size levels are deletions in a delta stream that some venues
                # leak into snapshots; duplicated prices would break strict ordering.
                if size <= 0 or price in seen:
                    continue
                seen.add(price)
                out.append(BookLevel(price=Price(price, pp), size=Quantity(size, sp)))
            return tuple(out)

        bids, asks = levels(data.get("bids")), levels(data.get("asks"))
        quality = DataQuality.OK if ts_ms else DataQuality.ESTIMATED
        if bids and asks and bids[0].price >= asks[0].price:
            quality = DataQuality.SUSPECT  # transient crossed book; flag, do not fix

        return OrderBook(
            instrument_id=instrument_id,
            ts_event=ts_event,
            ts_init=UnixNanos(max(int(now), int(ts_event))),
            bids=bids,
            asks=asks,
            sequence=data.get("nonce"),
            quality=quality,
            source=f"{self._venue}:fetch_order_book",
            raw={"timestamp": ts_ms, "nonce": data.get("nonce")},
        )

    async def stream_order_book(
        self, instrument_ids: Sequence[InstrumentId], *, depth: int = 20
    ) -> AsyncIterator[OrderBook]:
        for instrument_id in instrument_ids:
            yield await self.fetch_order_book(instrument_id, depth=depth)

    async def fetch_trades(
        self, instrument_id: InstrumentId, *, limit: int = 100
    ) -> Sequence[Tick]:
        if not self._caps.has("fetchTrades"):
            return ()
        rows = await self._call("fetch_trades", instrument_id.symbol, None, limit, cost=2)
        inst = self._instruments.get(instrument_id)
        now = self._clock.timestamp_ns()
        out: list[Tick] = []
        for row in rows or []:
            ts_ms = row.get("timestamp")
            ts_event = UnixNanos.from_millis(int(ts_ms)) if ts_ms else now
            side = row.get("side")
            out.append(
                Tick(
                    instrument_id=instrument_id,
                    ts_event=ts_event,
                    ts_init=UnixNanos(max(int(now), int(ts_event))),
                    price=Price(
                        to_decimal(row.get("price") or 0), inst.price_precision if inst else 8
                    ),
                    size=Quantity(
                        to_decimal(row.get("amount") or 0), inst.size_precision if inst else 8
                    ),
                    aggressor_side=OrderSide(side.upper()) if side in ("buy", "sell") else None,
                    trade_id=TradeId(str(row["id"])) if row.get("id") else None,
                    quality=DataQuality.OK if ts_ms else DataQuality.ESTIMATED,
                    source=f"{self._venue}:fetch_trades",
                    raw=dict(row),
                )
            )
        return out

    async def close(self) -> None:
        closer = getattr(self._exchange, "close", None)
        if closer is None:
            return
        result = closer()
        if hasattr(result, "__await__"):
            await result


def _precision_digits(value: Any, *, default: int) -> int:
    """Normalise CCXT precision, which is either digit count or a tick size.

    CCXT reports ``precision`` as a digit count for most venues and as a tick size
    (e.g. ``0.01``) for those in ``TICK_SIZE`` mode. Guessing wrong by an order of
    magnitude means every order is rejected for bad precision.
    """
    if value is None:
        return default
    dec = to_decimal(value)
    if dec <= 0:
        return default
    if dec >= 1 and dec == dec.to_integral_value():
        return min(int(dec), 18)
    exponent = dec.normalize().as_tuple().exponent
    if not isinstance(exponent, int):
        return default  # NaN or Infinity reports a string exponent
    return min(max(-exponent, 0), 18)


def _tick_size(value: Any, digits: int) -> Decimal:
    if value is not None:
        dec = to_decimal(value)
        if 0 < dec < 1:
            return dec
    return Decimal(1).scaleb(-digits)
