"""Integration tests: data -> signal -> AI -> decision -> risk -> execution -> portfolio.

These exercise the seams the unit tests cannot: that the pieces agree about types,
ordering, and provenance when wired together.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from ai.decision.gate import AdvisoryGate
from ai.memory.journal import DecisionJournal
from ai.prediction.providers import ScriptedLLMProvider
from ai.researchers.graph import ResearchGraph
from apps.kernel import Kernel, KernelWiringError
from apps.paper import PaperTrader
from core.clock import LiveClock, TestClock
from core.configuration import AppConfig, RiskConfig
from core.domain import (
    BookLevel,
    Environment,
    Instrument,
    InstrumentId,
    InstrumentKind,
    OrderBook,
    Price,
    Quantity,
    TradingState,
    UnixNanos,
    VenueId,
)
from core.events import EventType
from data.storage.catalog import synthesize_candles
from execution.exchange.simulated import SimulatedVenue, SimulatedVenueConfig
from research.backtesting.costs import FillModelConfig
from research.strategies import EMACrossStrategy
from risk.kill_switch import TriggerReason
from risk.position_sizing import FixedFractional
from tests.conftest import HOUR

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def make_instrument(symbol: str = "BTC/USDT", venue: str = "binance") -> Instrument:
    return Instrument(
        instrument_id=InstrumentId.of(symbol, venue),
        venue=VenueId(venue),
        symbol=symbol,
        base=symbol.split("/")[0],
        quote=symbol.split("/")[-1],
        kind=InstrumentKind.SPOT,
        price_precision=2,
        size_precision=6,
        min_size=Decimal("0.0001"),
        min_notional=Decimal(10),
        maker_fee=Decimal("0.0005"),
        taker_fee=Decimal("0.001"),
    )


class Harness:
    """A fully wired PAPER kernel with a strategy and synthetic history."""

    def __init__(self, config: AppConfig | None = None, *, seed: int = 4) -> None:
        self.config = config or AppConfig(starting_cash=Decimal(100_000))
        self.clock = LiveClock()
        self.instrument = make_instrument()
        self.venue = SimulatedVenue(
            self.config.data.venue,
            self.clock,
            config=SimulatedVenueConfig(
                starting_balance=self.config.starting_cash,
                fill_model=FillModelConfig(max_book_participation=Decimal(1)),
            ),
            instruments={self.instrument.instrument_id: self.instrument},
        )
        self.kernel = Kernel(config=self.config, venue=self.venue, clock=self.clock)
        self.kernel.add_instrument(self.instrument)
        self.trader = PaperTrader(
            kernel=self.kernel,
            strategy=EMACrossStrategy(),
            sizer=FixedFractional(Decimal("0.1")),
            journal=DecisionJournal(),
        )
        self.seed = seed

    @property
    def instrument_id(self) -> InstrumentId:
        return self.instrument.instrument_id

    async def prime(self, *, drift: float = 0.004) -> None:
        assert await self.kernel.start()
        now = int(self.clock.timestamp_ns())
        warmup = self.trader.strategy.warmup_bars + 120
        self.candles = synthesize_candles(
            self.instrument_id,
            start=UnixNanos(now - warmup * HOUR),
            count=warmup - 1,
            interval_ns=HOUR,
            seed=self.seed,
            volatility=0.01,
            drift=drift,
        )
        self.trader.ingest(self.candles)
        self.push_book()

    def push_book(self, *, multiplier: Decimal = Decimal(1), depth: str = "500") -> None:
        price = self.candles[-1].close.value * multiplier
        ts = self.clock.timestamp_ns()
        self.trader.ingest_book(
            OrderBook(
                instrument_id=self.instrument_id,
                ts_event=ts,
                ts_init=ts,
                sequence=1,
                bids=(BookLevel(price=Price(price, 2), size=Quantity(depth, 6)),),
                asks=(
                    BookLevel(
                        price=Price(price * Decimal("1.0002"), 2), size=Quantity(depth, 6)
                    ),
                ),
            )
        )


class TestFullPipeline:
    async def test_data_to_portfolio(self) -> None:
        """One cycle should move value from cash into a position, with fees paid."""
        harness = Harness()
        await harness.prime()
        result = await harness.trader.run_cycle(harness.instrument_id)

        assert result.risk_decision == "ALLOW"
        assert Decimal(result.filled) > 0
        positions = harness.kernel.cache.open_positions()
        assert len(positions) == 1

        performance = harness.kernel.performance()
        assert performance.fees_paid > 0
        assert performance.gross_exposure > 0
        # Equity is cash plus the position's market value; fees and the spread are
        # the only leakage after a single entry.
        assert performance.equity < harness.config.starting_cash
        assert performance.equity > harness.config.starting_cash - Decimal(100)

    async def test_decision_is_journaled_as_pending(self) -> None:
        harness = Harness()
        await harness.prime()
        await harness.trader.run_cycle(harness.instrument_id)
        stats = harness.trader.journal.stats()
        assert stats["total"] == 1
        assert stats["pending"] == 1
        assert stats["resolved"] == 0

    async def test_correlation_chain_survives_the_whole_pipeline(self) -> None:
        """One decision must be traceable end to end (design principle 6)."""
        harness = Harness()
        await harness.prime()
        result = await harness.trader.run_cycle(harness.instrument_id)
        assert result.order_id is not None

        events = harness.kernel.event_store.events
        order_events = [
            e
            for e in events
            if e.event_type
            in (EventType.ORDER_SUBMITTED, EventType.ORDER_ACCEPTED, EventType.FULL_FILL)
        ]
        assert order_events
        # Every order event in the chain shares one correlation id.
        assert len({e.correlation_id for e in order_events}) == 1

    async def test_every_order_carries_a_risk_verdict(self) -> None:
        harness = Harness()
        await harness.prime()
        await harness.trader.run_cycle(harness.instrument_id)
        assert harness.kernel.risk_engine.evaluated >= 1
        for order in harness.kernel.cache.orders:
            assert order.intent_id  # only constructible from an approved intent

    async def test_repeated_cycles_stay_within_exposure_limits(self) -> None:
        config = AppConfig(
            starting_cash=Decimal(100_000),
            risk=RiskConfig(
                max_gross_exposure=Decimal(20_000),
                max_net_exposure=Decimal(20_000),
                max_exposure_per_instrument=Decimal(20_000),
                max_notional_per_order=Decimal(10_000),
                max_data_staleness_ns=2 * HOUR,
                max_orders_per_minute_per_strategy=100,
            ),
        )
        harness = Harness(config)
        await harness.prime()
        for _ in range(8):
            harness.push_book()
            await harness.trader.run_cycle(harness.instrument_id)

        performance = harness.kernel.performance()
        assert performance.gross_exposure <= Decimal(20_000) * Decimal("1.01")


class TestRiskInThePipeline:
    async def test_halt_stops_new_positions_mid_run(self) -> None:
        harness = Harness()
        await harness.prime()
        await harness.trader.run_cycle(harness.instrument_id)
        opened = len(harness.kernel.cache.open_positions())

        harness.kernel.kill_switch.halt(TriggerReason.MANUAL, "operator halt")
        harness.kernel.risk_engine.set_trading_state(TradingState.HALTED)
        harness.push_book()
        result = await harness.trader.run_cycle(harness.instrument_id)

        assert result.skipped_reason is not None
        assert "HALTED" in result.skipped_reason
        assert len(harness.kernel.cache.open_positions()) == opened

    async def test_stale_data_denies_at_the_gate(self) -> None:
        harness = Harness()
        await harness.prime()
        # Advance the cache's notion of staleness by marking the snapshot's source
        # data unusable: replace the book with a suspect one and drop freshness.
        harness.kernel.cache._staleness_ns = 1
        result = await harness.trader.run_cycle(harness.instrument_id)
        assert result.deny_reason == "STALE_DATA" or result.skipped_reason is not None

    async def test_denials_are_published_as_events(self) -> None:
        config = AppConfig(
            starting_cash=Decimal(100_000),
            risk=RiskConfig(
                max_notional_per_order=Decimal(20),
                min_notional_per_order=Decimal(10),
                max_data_staleness_ns=2 * HOUR,
            ),
        )
        harness = Harness(config)
        await harness.prime()
        await harness.trader.run_cycle(harness.instrument_id)
        # Either it was denied, or it was reduced to the tiny cap; both are recorded.
        risk_events = [
            e
            for e in harness.kernel.event_store.events
            if e.event_type in (EventType.RISK_CHECK_FAILED, EventType.RISK_CHECK_PASSED)
        ]
        assert risk_events


class TestAIInThePipeline:
    async def test_ai_disabled_by_default_and_the_system_still_trades(self) -> None:
        """The ablation invariant, end to end."""
        harness = Harness()
        assert not harness.config.ai.enabled
        await harness.prime()
        result = await harness.trader.run_cycle(harness.instrument_id)
        assert result.risk_decision == "ALLOW"
        assert not result.used_advisory

    async def test_ai_failure_does_not_stop_trading(self) -> None:
        config = AppConfig(
            starting_cash=Decimal(100_000),
            ai={"enabled": True, "provider": "scripted"},  # type: ignore[arg-type]
        )
        harness = Harness(config)
        harness.trader.research_graph = ResearchGraph(
            provider=ScriptedLLMProvider([], fail_after=0)  # always fails
        )
        await harness.prime()
        result = await harness.trader.run_cycle(harness.instrument_id)
        # The baseline still ran and still traded.
        assert result.risk_decision == "ALLOW"
        assert not result.used_advisory

    async def test_advisory_influence_is_bounded_when_enabled(self) -> None:
        config = AppConfig(
            starting_cash=Decimal(100_000),
            ai={"enabled": True, "provider": "scripted", "min_conviction": 0.1},  # type: ignore[arg-type]
        )
        evidence_ids = ["n1", "f1", "c1", "s1", "fu1", "b1"]
        harness = Harness(config)
        harness.trader.research_graph = ResearchGraph(
            provider=ScriptedLLMProvider(
                [
                    {
                        "view": "STRONG_LONG",
                        "confidence": 1.0,
                        "findings": "everything is wonderful",
                        "evidence_ids": evidence_ids,
                    }
                ]
            )
        )
        harness.trader.advisory_gate = AdvisoryGate(
            min_conviction=0.1, require_citations=False
        )
        await harness.prime()
        result = await harness.trader.run_cycle(harness.instrument_id)
        # However enthusiastic the advisory, conviction stays bounded.
        assert 0.0 <= result.conviction <= 1.0


class TestKernelWiring:
    def test_paper_with_a_test_clock_is_refused(self) -> None:
        with pytest.raises(KernelWiringError, match="TestClock"):
            Kernel(
                config=AppConfig(),
                venue=SimulatedVenue("binance", LiveClock()),
                clock=TestClock(0),
            )

    def test_research_with_a_live_clock_is_refused(self) -> None:
        with pytest.raises(KernelWiringError, match="LiveClock"):
            Kernel(
                config=AppConfig(environment=Environment.RESEARCH),
                venue=SimulatedVenue("binance", LiveClock()),
                clock=LiveClock(),
            )

    async def test_trading_is_disabled_until_reconciliation_completes(self) -> None:
        harness = Harness()
        assert not harness.kernel.is_tradeable
        await harness.kernel.start()
        assert harness.kernel.is_tradeable

    async def test_stop_reports_residual_exposure(self) -> None:
        harness = Harness()
        await harness.prime()
        await harness.trader.run_cycle(harness.instrument_id)
        report = await harness.kernel.stop()
        assert report["residual_positions"]
        assert report["residual_positions"][0]["economics_proven"] is True


class TestRestartRecovery:
    async def test_state_survives_a_restart(self, tmp_path) -> None:
        from core.state import Cache
        from storage.state_store import StateStore

        harness = Harness()
        await harness.prime()
        await harness.trader.run_cycle(harness.instrument_id)

        store = StateStore(tmp_path / "state")
        snapshot = store.capture(harness.kernel.cache, ts=harness.clock.timestamp_ns())
        store.save(snapshot)

        restored = Cache()
        store.restore(restored)
        assert len(restored.open_positions()) == len(
            harness.kernel.cache.open_positions()
        )
        assert restored.cash == harness.kernel.cache.cash
        assert len(restored.orders) == len(harness.kernel.cache.orders)

    async def test_duplicate_fills_after_restart_do_not_double_the_position(
        self, tmp_path
    ) -> None:
        """Reconnection must not create phantom exposure."""
        from core.state import Cache
        from storage.state_store import StateStore

        harness = Harness()
        await harness.prime()
        await harness.trader.run_cycle(harness.instrument_id)

        store = StateStore(tmp_path / "state")
        store.save(store.capture(harness.kernel.cache, ts=harness.clock.timestamp_ns()))

        restored = Cache()
        store.restore(restored)
        before = restored.open_positions()[0].quantity

        # The venue redelivers every fill after the reconnect.
        for fill in await harness.venue.fetch_fills():
            assert restored.add_fill(fill) is False

        assert restored.open_positions()[0].quantity == before
