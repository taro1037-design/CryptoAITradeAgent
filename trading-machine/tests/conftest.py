"""Shared fixtures. Every timestamp is explicit; nothing reads the wall clock."""

from __future__ import annotations

from decimal import Decimal

import pytest

from core.domain import (
    BookLevel,
    Candle,
    Instrument,
    InstrumentId,
    InstrumentKind,
    OrderBook,
    Price,
    Quantity,
    UnixNanos,
    VenueId,
)

SECOND = 1_000_000_000
MINUTE = 60 * SECOND
HOUR = 60 * MINUTE
DAY = 24 * HOUR

T0 = UnixNanos.from_iso("2024-01-01T00:00:00+00:00")


@pytest.fixture
def t0() -> UnixNanos:
    return T0


@pytest.fixture
def btc_id() -> InstrumentId:
    return InstrumentId.of("BTC/USDT", "binance")


@pytest.fixture
def eth_id() -> InstrumentId:
    return InstrumentId.of("ETH/USDT", "binance")


@pytest.fixture
def btc(btc_id: InstrumentId) -> Instrument:
    return Instrument(
        instrument_id=btc_id,
        venue=VenueId("binance"),
        symbol="BTC/USDT",
        base="BTC",
        quote="USDT",
        kind=InstrumentKind.SPOT,
        price_precision=2,
        size_precision=4,
        tick_size=Decimal("0.01"),
        min_size=Decimal("0.0001"),
        max_size=Decimal("1000"),
        min_notional=Decimal("10"),
        maker_fee=Decimal("0.001"),
        taker_fee=Decimal("0.001"),
        listed_at=UnixNanos.from_iso("2020-01-01T00:00:00+00:00"),
    )


@pytest.fixture
def eth(eth_id: InstrumentId) -> Instrument:
    return Instrument(
        instrument_id=eth_id,
        venue=VenueId("binance"),
        symbol="ETH/USDT",
        base="ETH",
        quote="USDT",
        price_precision=2,
        size_precision=4,
        min_size=Decimal("0.001"),
        min_notional=Decimal("10"),
        maker_fee=Decimal("0.001"),
        taker_fee=Decimal("0.001"),
    )


@pytest.fixture
def book(btc_id: InstrumentId, t0: UnixNanos) -> OrderBook:
    return OrderBook(
        instrument_id=btc_id,
        ts_event=t0,
        ts_init=t0,
        sequence=1,
        bids=(
            BookLevel(price=Price("49995", 2), size=Quantity("2", 4)),
            BookLevel(price=Price("49990", 2), size=Quantity("5", 4)),
            BookLevel(price=Price("49980", 2), size=Quantity("10", 4)),
        ),
        asks=(
            BookLevel(price=Price("50005", 2), size=Quantity("2", 4)),
            BookLevel(price=Price("50010", 2), size=Quantity("5", 4)),
            BookLevel(price=Price("50020", 2), size=Quantity("10", 4)),
        ),
    )


def make_candle(
    instrument_id: InstrumentId,
    ts_open: UnixNanos,
    *,
    o: str = "50000",
    h: str = "50500",
    low: str = "49500",
    c: str = "50200",
    v: str = "100",
    timeframe: str = "1h",
    duration_ns: int = HOUR,
    is_closed: bool = True,
) -> Candle:
    ts_close = UnixNanos(int(ts_open) + duration_ns)
    return Candle(
        instrument_id=instrument_id,
        timeframe=timeframe,
        ts_event=ts_open,
        ts_init=ts_close,
        ts_close=ts_close,
        open=Price(o, 2),
        high=Price(h, 2),
        low=Price(low, 2),
        close=Price(c, 2),
        volume=Quantity(v, 4),
        is_closed=is_closed,
    )
