"""Latency benchmarks for the trading cycle (AUDIT 8).

Run: ``make benchmark`` or ``PYTHONPATH=. python scripts/benchmark.py``

These are measurements, not targets. The point is to know where the time goes and
to notice when that changes — not to hit a number. Every figure is the mean over
the stated iteration count on one machine; compare shapes across runs, not
absolute microseconds across machines.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from ai.memory.journal import DecisionJournal
from core.clock import TestClock
from core.configuration import RiskConfig
from core.domain import (
    DataQuality,
    DecisionId,
    Instrument,
    InstrumentId,
    IntentId,
    MarketSnapshot,
    OrderIntent,
    OrderSide,
    Portfolio,
    Quantity,
    StrategyId,
    UnixNanos,
    VenueId,
)
from core.domain.portfolio import DecisionRecord
from core.state import Cache
from data.storage.catalog import synthesize_candles
from research.strategies import EMACrossStrategy
from research.strategies.base import StrategyContext
from risk.limits import RiskEngine

HOUR = 3_600_000_000_000
T0 = UnixNanos.from_iso("2024-01-01T00:00:00+00:00")


def bench(label: str, fn: Callable[[], Any], iterations: int) -> tuple[str, float, int]:
    fn()  # warm
    start = time.perf_counter_ns()
    for _ in range(iterations):
        fn()
    return label, (time.perf_counter_ns() - start) / iterations / 1000, iterations


def main() -> None:
    instrument_id = InstrumentId.of("BTC/USDT", "binance")
    instrument = Instrument(
        instrument_id=instrument_id,
        venue=VenueId("binance"),
        symbol="BTC/USDT",
        base="BTC",
        quote="USDT",
        price_precision=2,
        size_precision=6,
        min_size=Decimal("0.0001"),
        max_size=Decimal(1000),
        min_notional=Decimal(10),
        taker_fee=Decimal("0.001"),
    )
    candles = list(
        synthesize_candles(instrument_id, start=T0, count=500, interval_ns=HOUR, seed=1)
    )
    cache = Cache()
    cache.add_instrument(instrument)
    for candle in candles:
        cache.update_bar(candle)
    now = UnixNanos(int(candles[-1].ts_close))

    strategy = EMACrossStrategy()
    vectors = strategy.feature_set.compute(candles)
    snapshot = MarketSnapshot(
        instrument_id=instrument_id,
        as_of=now,
        last_price=candles[-1].close,
        quality=DataQuality.OK,
    )
    ctx = StrategyContext(
        instrument_id=instrument_id,
        as_of=now,
        snapshot=snapshot,
        features=vectors[-1],
        history=vectors,
    )
    portfolio = Portfolio(ts=now, cash=Decimal(100_000), peak_equity=Decimal(100_000))
    engine = RiskEngine(RiskConfig(), TestClock(now))
    intent = OrderIntent(
        intent_id=IntentId("i1"),
        decision_id=DecisionId("d1"),
        strategy_id=StrategyId("ema_cross-v1"),
        instrument_id=instrument_id,
        side=OrderSide.BUY,
        quantity=Quantity("0.1", 6),
        ts_created=now,
    )
    journal = DecisionJournal()
    counter = iter(range(10**9))
    bar = candles[-1]

    rows = [
        bench("cache.update_bar", lambda: cache.update_bar(bar), 2000),
        bench("cache.snapshot", lambda: cache.snapshot(instrument_id, now, "1h"), 2000),
        bench("cache.portfolio", lambda: cache.portfolio(now), 2000),
        bench(
            "feature_set.compute (500 bars)",
            lambda: strategy.feature_set.compute(candles),
            20,
        ),
        bench("strategy.decide", lambda: strategy.decide(ctx), 2000),
        bench(
            "risk_engine.evaluate (16 checks)",
            lambda: engine.evaluate(
                intent, instrument=instrument, snapshot=snapshot, portfolio=portfolio
            ),
            2000,
        ),
        bench(
            "journal.record",
            lambda: journal.record(
                DecisionRecord(
                    decision_id=DecisionId(f"d{next(counter)}"),
                    strategy_id=StrategyId("ema_cross-v1"),
                    instrument_id=instrument_id,
                    ts_decision=now,
                )
            ),
            5000,
        ),
    ]

    width = max(len(r[0]) for r in rows)
    print(f"{'stage':<{width}}  {'us/op':>10}  iterations")
    print("-" * (width + 25))
    for label, micros, iterations in rows:
        print(f"{label:<{width}}  {micros:>10.1f}  {iterations}")
    print("-" * (width + 25))
    total = sum(r[1] for r in rows if "compute" not in r[0])
    print(f"{'cycle excluding feature recompute':<{width}}  {total:>10.1f}")
    print(f"{'cycle including feature recompute':<{width}}  {total + rows[3][1]:>10.1f}")


if __name__ == "__main__":
    main()
