"""AUDIT 11 — the deterministic paper-trading scenario suite.

Ten named market and infrastructure conditions, each replayed against a fully
wired PAPER kernel. The bar series are generated from a fixed seed and the venue
fills from a seeded model, so a failure here reproduces exactly rather than
sometimes.

The pass condition is uniform and is *not* profit: after every scenario the
portfolio must still be internally consistent and no risk limit may have been
breached. A scenario the strategy loses money in is a pass. A scenario in which
gross exposure exceeded its cap, or a position exists that no fill produced, is a
failure regardless of the PnL.

Nothing here is evidence that any strategy makes money. It is evidence that the
machinery does not break in ways that lose money for reasons unrelated to the
strategy.
"""

from __future__ import annotations

import math
import random
from decimal import Decimal

import pytest

from ai.memory.journal import DecisionJournal
from apps.kernel import Kernel
from apps.paper import PaperTrader
from core.clock import TestClock
from core.configuration import AppConfig, DataConfig, RiskConfig
from core.domain import (
    BookLevel,
    Candle,
    Environment,
    Instrument,
    InstrumentId,
    InstrumentKind,
    OrderBook,
    Price,
    Quantity,
    UnixNanos,
    VenueId,
)
from execution.exchange.simulated import SimulatedVenue, SimulatedVenueConfig
from research.backtesting.costs import FillModelConfig
from research.strategies import EMACrossStrategy
from risk.position_sizing import FixedFractional
from tests.conftest import HOUR, T0

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

SECOND = 1_000_000_000


# ----------------------------------------------------------------------------------
# Deterministic market generators
# ----------------------------------------------------------------------------------
def _bars(
    instrument_id: InstrumentId,
    prices: list[float],
    *,
    start: UnixNanos = T0,
    volume: str = "500",
) -> list[Candle]:
    out: list[Candle] = []
    for i, price in enumerate(prices):
        ts = UnixNanos(int(start) + i * HOUR)
        prev = prices[i - 1] if i else price
        high = max(prev, price) * 1.002
        low = min(prev, price) * 0.998
        out.append(
            Candle(
                instrument_id=instrument_id,
                timeframe="1h",
                ts_event=ts,
                ts_init=UnixNanos(int(ts) + HOUR),
                ts_close=UnixNanos(int(ts) + HOUR),
                open=Price(round(prev, 2), 2),
                high=Price(round(high, 2), 2),
                low=Price(round(low, 2), 2),
                close=Price(round(price, 2), 2),
                volume=Quantity(volume, 4),
                is_closed=True,
            )
        )
    return out


def trending(n: int, *, seed: int = 1, drift: float = 0.004) -> list[float]:
    rng = random.Random(seed)
    price, out = 50_000.0, []
    for _ in range(n):
        price *= 1 + drift + rng.gauss(0, 0.004)
        out.append(price)
    return out


def ranging(n: int, *, seed: int = 2) -> list[float]:
    rng = random.Random(seed)
    return [50_000.0 * (1 + 0.02 * math.sin(i / 8) + rng.gauss(0, 0.001)) for i in range(n)]


def high_volatility(n: int, *, seed: int = 3) -> list[float]:
    rng = random.Random(seed)
    price, out = 50_000.0, []
    for _ in range(n):
        price *= 1 + rng.gauss(0, 0.05)
        out.append(max(price, 1000.0))
    return out


def flash_crash(n: int, *, seed: int = 4, at: float = 0.8, depth: float = 0.35) -> list[float]:
    prices = trending(n, seed=seed, drift=0.001)
    crash_at = int(n * at)
    for i in range(crash_at, min(crash_at + 3, n)):
        prices[i] *= 1 - depth
    for i in range(crash_at + 3, n):
        prices[i] *= 1 - depth * 0.6
    return prices


def news_shock(n: int, *, seed: int = 5, at: float = 0.7) -> list[float]:
    prices = ranging(n, seed=seed)
    shock_at = int(n * at)
    for i in range(shock_at, n):
        prices[i] *= 1.18  # a gap up that no indicator anticipated
    return prices


# ----------------------------------------------------------------------------------
# Harness
# ----------------------------------------------------------------------------------
def make_instrument(symbol: str = "BTC/USDT", venue: str = "binance") -> Instrument:
    return Instrument(
        instrument_id=InstrumentId.of(symbol, venue),
        venue=VenueId(venue),
        symbol=symbol,
        base=symbol.split("/")[0],
        quote="USDT",
        kind=InstrumentKind.SPOT,
        price_precision=2,
        size_precision=6,
        min_size=Decimal("0.0001"),
        max_size=Decimal(1000),
        min_notional=Decimal(10),
        maker_fee=Decimal("0.0005"),
        taker_fee=Decimal("0.001"),
    )


class Scenario:
    """A fully wired PAPER kernel driven by a fixed price path on a TestClock."""

    def __init__(
        self,
        prices: list[float],
        *,
        symbols: tuple[str, ...] = ("BTC/USDT",),
        risk: RiskConfig | None = None,
        depth: str = "500",
        seed: int = 11,
    ) -> None:
        # RESEARCH, not PAPER: the kernel refuses PAPER on a TestClock, and it is
        # right to — paper trading exists to exercise real data timing. The suite
        # replays fixed histories, so it needs the deterministic pairing. Every
        # other component is the one the paper runtime uses, PaperTrader included
        # (ADR-002: one kernel, different environment contexts).
        self.config = AppConfig(
            environment=Environment.RESEARCH,
            starting_cash=Decimal(100_000),
            risk=risk or RiskConfig(),
            data=DataConfig(symbols=symbols, timeframe="1h"),
        )
        self.clock = TestClock(T0)
        self.instruments = [make_instrument(s) for s in symbols]
        self.venue = SimulatedVenue(
            self.config.data.venue,
            self.clock,
            config=SimulatedVenueConfig(
                starting_balance=self.config.starting_cash,
                seed=seed,
                fill_model=FillModelConfig(max_book_participation=Decimal(1)),
            ),
            instruments={i.instrument_id: i for i in self.instruments},
        )
        self.kernel = Kernel(config=self.config, venue=self.venue, clock=self.clock)
        for instrument in self.instruments:
            self.kernel.add_instrument(instrument)
        self.trader = PaperTrader(
            kernel=self.kernel,
            strategy=EMACrossStrategy(),
            sizer=FixedFractional(Decimal("0.1")),
            journal=DecisionJournal(),
        )
        self.prices = prices
        self.depth = depth

    @property
    def instrument_id(self) -> InstrumentId:
        return self.instruments[0].instrument_id

    async def start(self) -> None:
        assert await self.kernel.start()

    def push_book(
        self, price: float, *, depth: str | None = None, spread_bps: float = 2.0
    ) -> None:
        size = Quantity(depth or self.depth, 6)
        half = Decimal(str(spread_bps / 20_000))
        px = Decimal(str(round(price, 2)))
        for instrument in self.instruments:
            ts = self.clock.timestamp_ns()
            self.trader.ingest_book(
                OrderBook(
                    instrument_id=instrument.instrument_id,
                    ts_event=ts,
                    ts_init=ts,
                    sequence=1,
                    bids=(BookLevel(price=Price(px * (1 - half), 2), size=size),),
                    asks=(BookLevel(price=Price(px * (1 + half), 2), size=size),),
                )
            )

    async def run(self, *, warmup: int = 260, **book: object) -> list:
        """Replay the price path: warm up on bars, then one cycle per bar."""
        results = []
        for instrument in self.instruments:
            self.trader.ingest(_bars(instrument.instrument_id, self.prices[:warmup]))
        for i, price in enumerate(self.prices[warmup:], start=warmup):
            self.clock.set_time(UnixNanos(int(T0) + (i + 1) * HOUR))
            for instrument in self.instruments:
                self.trader.ingest(
                    _bars(
                        instrument.instrument_id,
                        [price],
                        start=UnixNanos(int(T0) + i * HOUR),
                    )
                )
            self.push_book(price, **book)  # type: ignore[arg-type]
            for instrument in self.instruments:
                results.append(await self.trader.run_cycle(instrument.instrument_id))
        return results


# ----------------------------------------------------------------------------------
# The invariants every scenario must hold
# ----------------------------------------------------------------------------------
def assert_survived(scenario: Scenario) -> None:
    """The uniform pass condition. Not profit — consistency and limits held."""
    kernel = scenario.kernel
    now = kernel.clock.timestamp_ns()
    portfolio = kernel.cache.portfolio(now)
    limits = scenario.config.risk

    # 1. No impossible portfolio state.
    assert portfolio.cash >= 0, f"negative cash: {portfolio.cash}"
    assert portfolio.equity >= 0, f"negative equity: {portfolio.equity}"
    for position in portfolio.open_positions:
        assert position.quantity.value > 0
        assert position.avg_entry_price.value > 0

    # 2. One position per instrument per strategy. Never a duplicate.
    keys = [(p.instrument_id, p.strategy_id) for p in portfolio.open_positions]
    assert len(keys) == len(set(keys)), f"duplicate positions: {keys}"

    # 3. Exposure limits held, measured independently of the risk engine.
    assert portfolio.gross_exposure <= limits.max_gross_exposure * Decimal("1.001")
    assert abs(portfolio.net_exposure) <= limits.max_net_exposure * Decimal("1.001")
    assert len(portfolio.open_positions) <= limits.max_concurrent_positions

    # 4. Every position traces to fills; no position appeared from nowhere.
    filled_instruments = {f.instrument_id for f in kernel.cache.all_fills}
    for position in portfolio.open_positions:
        assert position.instrument_id in filled_instruments

    # 5. Every order that exists was approved. The containment invariant.
    for order in kernel.cache.orders:
        assert order.intent_id is not None

    # 6. No order filled beyond its own size.
    for order in kernel.cache.orders:
        assert order.filled_quantity.value <= order.quantity.value


# ----------------------------------------------------------------------------------
# The ten scenarios
# ----------------------------------------------------------------------------------
class TestPaperTradingScenarios:
    async def test_1_trending_market(self) -> None:
        scenario = Scenario(trending(320))
        await scenario.start()
        results = await scenario.run()
        assert results
        assert_survived(scenario)

    async def test_2_ranging_market(self) -> None:
        scenario = Scenario(ranging(320))
        await scenario.start()
        await scenario.run()
        assert_survived(scenario)

    async def test_3_high_volatility(self) -> None:
        scenario = Scenario(high_volatility(320))
        await scenario.start()
        await scenario.run()
        assert_survived(scenario)

    async def test_4_flash_crash(self) -> None:
        """A 35% gap down mid-run. The book must survive it without going negative."""
        scenario = Scenario(flash_crash(320))
        await scenario.start()
        await scenario.run()
        assert_survived(scenario)

    async def test_5_low_liquidity(self) -> None:
        """Book depth an order of magnitude below the intended size.

        The order must be scaled or refused, never filled against depth that is
        not there.
        """
        scenario = Scenario(trending(300), depth="0.01")
        await scenario.start()
        await scenario.run(depth="0.01")
        assert_survived(scenario)
        # The invariant is that no fill consumed depth that was not displayed —
        # not that the book stayed small. Filling 10 BTC against a 0.01 BTC book
        # is the failure mode, and it is silent unless asserted.
        fills = scenario.kernel.cache.all_fills
        assert fills, "scenario produced no fills, so it tested nothing"
        for fill in fills:
            assert fill.quantity.value <= Decimal("0.01"), (
                f"filled {fill.quantity} against 0.01 of displayed depth"
            )

    async def test_6_exchange_outage(self) -> None:
        """The venue disappears mid-run and comes back.

        Every order in flight across the outage has an unknown outcome, and the
        system must not resolve that by guessing — no duplicate positions, no
        phantom fills.
        """
        scenario = Scenario(trending(300))
        await scenario.start()
        for instrument in scenario.instruments:
            scenario.trader.ingest(_bars(instrument.instrument_id, scenario.prices[:260]))
        outage_started = False
        for i, price in enumerate(scenario.prices[260:], start=260):
            scenario.clock.set_time(UnixNanos(int(T0) + (i + 1) * HOUR))
            scenario.trader.ingest(
                _bars(scenario.instrument_id, [price], start=UnixNanos(int(T0) + i * HOUR))
            )
            scenario.push_book(price)
            if i == 270 and not outage_started:
                scenario.venue.inject_outage(5 * HOUR)
                outage_started = True
            await scenario.trader.run_cycle(scenario.instrument_id)
        assert outage_started
        assert_survived(scenario)

    async def test_7_api_latency(self) -> None:
        """Latency an order of magnitude above normal. Slower, never incorrect."""
        scenario = Scenario(trending(300), seed=13)
        scenario.venue = SimulatedVenue(
            scenario.config.data.venue,
            scenario.clock,
            config=SimulatedVenueConfig(
                starting_balance=scenario.config.starting_cash,
                fill_model=FillModelConfig(
                    max_book_participation=Decimal(1),
                    latency_submit_ns=5 * SECOND,
                    latency_fill_ns=5 * SECOND,
                    latency_jitter_ns=SECOND,
                ),
            ),
            instruments={i.instrument_id: i for i in scenario.instruments},
        )
        scenario.kernel = Kernel(
            config=scenario.config, venue=scenario.venue, clock=scenario.clock
        )
        for instrument in scenario.instruments:
            scenario.kernel.add_instrument(instrument)
        scenario.trader = PaperTrader(
            kernel=scenario.kernel,
            strategy=EMACrossStrategy(),
            sizer=FixedFractional(Decimal("0.1")),
            journal=DecisionJournal(),
        )
        await scenario.start()
        await scenario.run()
        assert_survived(scenario)

    async def test_8_model_failure(self) -> None:
        """The advisory plane throws on every call. Trading continues without it."""
        scenario = Scenario(trending(300))
        scenario.config = scenario.config.model_copy(
            update={"ai": scenario.config.ai.model_copy(update={"enabled": True})}
        )

        class ExplodingGraph:
            def run(self, **_: object) -> object:
                raise RuntimeError("model provider unavailable")

        scenario.trader.research_graph = ExplodingGraph()  # type: ignore[assignment]
        scenario.trader.kernel = scenario.kernel
        await scenario.start()
        results = await scenario.run()
        assert results
        assert_survived(scenario)
        # The baseline still produced decisions despite the AI plane failing.
        assert any(r.direction != "FLAT" or r.risk_decision != "NONE" for r in results)

    async def test_9_news_shock(self) -> None:
        """An 18% gap no indicator anticipated."""
        scenario = Scenario(news_shock(320))
        await scenario.start()
        await scenario.run()
        assert_survived(scenario)

    async def test_10_multiple_correlated_positions(self) -> None:
        """Four instruments moving as one bet.

        Per-instrument limits alone would permit four expressions of the same
        trade; the aggregate limits are what has to bind.
        """
        scenario = Scenario(
            trending(300),
            symbols=("BTC/USDT", "ETH/USDT", "SOL/USDT", "AVAX/USDT"),
            risk=RiskConfig(
                max_gross_exposure=Decimal(30_000),
                max_net_exposure=Decimal(30_000),
                max_exposure_per_instrument=Decimal(25_000),
                max_concurrent_positions=4,
            ),
        )
        await scenario.start()
        await scenario.run()
        assert_survived(scenario)
        portfolio = scenario.kernel.cache.portfolio(scenario.clock.timestamp_ns())
        assert portfolio.gross_exposure <= Decimal(30_000) * Decimal("1.001")


class TestScenariosAreDeterministic:
    async def test_the_same_scenario_twice_produces_the_same_result(self) -> None:
        """A scenario suite that does not reproduce cannot be used to gate anything."""

        async def once() -> list[str]:
            scenario = Scenario(flash_crash(300))
            await scenario.start()
            results = await scenario.run()
            return [f"{r.direction}:{r.risk_decision}:{r.filled}" for r in results]

        assert await once() == await once()


# ==================================================================================
# V-09 / V-10 — limits that only existed at order time, and triggers nothing called
# ==================================================================================


class TestContinuousPortfolioEnforcement:
    """V-09 (HIGH) and V-10 (HIGH), both found by the scenario suite above.

    V-09: every exposure limit was checked against an *incoming order*. Nothing
    measured the book itself, so a portfolio approved inside its caps drifted
    outside them as prices moved and nothing noticed. The correlated-positions
    scenario reached 37,210 of gross exposure against a 30,000 cap.

    V-10: ``KillSwitch.evaluate`` — the automatic drawdown, daily-loss, clock-drift
    and reconciliation triggers — was never called from any runtime. Every
    automatic protection in the system was reachable only from its own unit test.
    """

    async def test_a_book_that_drifts_past_its_cap_is_detected(self) -> None:
        scenario = Scenario(
            trending(300, drift=0.01),
            risk=RiskConfig(
                max_gross_exposure=Decimal(15_000),
                max_net_exposure=Decimal(15_000),
                max_exposure_per_instrument=Decimal(15_000),
            ),
        )
        await scenario.start()
        # Build a position, then move the price far beyond where it was approved.
        await scenario.run(warmup=280)
        portfolio = scenario.kernel.cache.portfolio(scenario.clock.timestamp_ns())
        inflated = portfolio.model_copy(
            update={"marks": {k: v * 10 for k, v in portfolio.marks.items()}}
        )
        breaches = scenario.kernel.portfolio_breaches(inflated)
        assert breaches, "a book at 10x its approved value reported no breach"
        assert any("gross exposure" in b for b in breaches)

    async def test_the_runtime_actually_calls_the_kill_switch(self) -> None:
        """The V-10 regression: the trigger path must be exercised by the loop."""
        scenario = Scenario(trending(300))
        await scenario.start()
        calls: list[dict] = []
        original = scenario.kernel.kill_switch.evaluate

        def spy(**kwargs: object):  # type: ignore[no-untyped-def]
            calls.append(dict(kwargs))
            return original(**kwargs)  # type: ignore[arg-type]

        scenario.kernel.kill_switch.evaluate = spy  # type: ignore[method-assign]
        await scenario.run(warmup=290)
        assert calls, "no cycle evaluated the automatic kill-switch triggers"
        assert "drawdown" in calls[0] and "daily_loss_pct" in calls[0]

    async def test_a_breach_forces_actual_reduction_not_just_a_freeze(self) -> None:
        """Detection alone leaves the book frozen above its cap.

        A trending strategy emits no exit while the trend holds, so REDUCING —
        which only blocks *increases* — would let the breach persist indefinitely.
        The system has to sell.
        """
        scenario = Scenario(
            trending(320, drift=0.012),
            risk=RiskConfig(
                max_gross_exposure=Decimal(12_000),
                max_net_exposure=Decimal(12_000),
                max_exposure_per_instrument=Decimal(12_000),
            ),
        )
        await scenario.start()
        await scenario.run()
        portfolio = scenario.kernel.cache.portfolio(scenario.clock.timestamp_ns())
        assert scenario.kernel.portfolio_breaches(portfolio) == ()
        assert portfolio.gross_exposure <= Decimal(12_000) * Decimal("1.001")

    async def test_reduction_never_flips_the_position(self) -> None:
        """Deleveraging must shrink a position, never reverse it into a short."""
        scenario = Scenario(
            trending(320, drift=0.012),
            risk=RiskConfig(
                max_gross_exposure=Decimal(8_000),
                max_net_exposure=Decimal(8_000),
                max_exposure_per_instrument=Decimal(8_000),
            ),
        )
        await scenario.start()
        await scenario.run()
        for position in scenario.kernel.cache.open_positions():
            assert position.quantity.value > 0


# ==================================================================================
# AUDIT 9 — every decision must be reconstructible from what was recorded
# ==================================================================================


class TestDecisionsAreFullyReconstructible:
    """Every decision must answer: what, when, why, which model, which data, which
    strategy, what risk check, what order, what fill, what outcome.

    ``DecisionRecord.explain`` used to return a flat summary that omitted which
    data version, which model, the config in force, the checks that *passed*, and
    the outcome attribution — so several of those questions had no answer at all.
    """

    async def test_the_whole_chain_is_present_for_an_executed_decision(self) -> None:
        scenario = Scenario(trending(300))
        await scenario.start()
        results = await scenario.run()
        acted = [r for r in results if r.order_id]
        assert acted, "no order was placed, so nothing was reconstructed"

        traced = [
            scenario.trader.explain(str(d))
            for d in scenario.trader.records
            if (e := scenario.trader.explain(str(d))) and e["what_order"]
        ]
        assert traced, "no decision record carries an order"
        chain = traced[0]
        assert chain is not None

        for question in (
            "what",
            "when",
            "why",
            "which_model",
            "which_data",
            "which_strategy",
            "what_risk_check",
            "what_order",
            "what_fill",
            "what_outcome",
        ):
            assert question in chain, f"the record cannot answer {question!r}"

        assert chain["what"]["decision_id"]
        assert chain["when"]["ts_decision"].endswith("+00:00")
        assert chain["why"]["score_breakdown"], "no reason recorded for the decision"
        assert chain["which_data"]["mark_price"] is not None
        assert chain["which_data"]["data_quality"]
        assert chain["which_data"]["feature_snapshot"], "no features recorded"
        assert chain["which_strategy"]["strategy_id"]
        assert chain["what_risk_check"]["config_hash"], "no config version recorded"
        assert len(chain["what_risk_check"]["checks"]) >= 14, "not every check recorded"
        # Passing checks are recorded too: a limit passed at 99% is the interesting one.
        assert any(c["passed"] for c in chain["what_risk_check"]["checks"])
        assert chain["what_order"][0]["client_order_id"]
        assert chain["what_fill"], "an executed order recorded no fill"
        assert chain["what_outcome"]["equity_before"]

    async def test_a_denied_decision_records_which_check_refused_it(self) -> None:
        scenario = Scenario(
            trending(300),
            risk=RiskConfig(
                max_gross_exposure=Decimal(200),
                max_net_exposure=Decimal(200),
                max_exposure_per_instrument=Decimal(200),
                max_notional_per_order=Decimal(150),
                min_notional_per_order=Decimal(10),
            ),
        )
        await scenario.start()
        results = await scenario.run(warmup=290)
        denied = [r for r in results if r.deny_reason]
        assert denied, "the scenario produced no denial to reconstruct"
        chains = [
            e
            for d in scenario.trader.records
            if (e := scenario.trader.explain(str(d)))
            and e["what_risk_check"]["deny_reason"]
        ]
        assert chains
        chain = chains[0]
        failed = [c for c in chain["what_risk_check"]["checks"] if not c["passed"]]
        assert failed, "a denial recorded no failing check"
        assert failed[0]["detail"], "the refusal has no stated reason"
        assert chain["what_order"] == [], "a denied decision produced an order"

    async def test_an_outcome_is_attributed_when_a_trade_closes(self) -> None:
        scenario = Scenario(ranging(340))
        await scenario.start()
        await scenario.run()
        resolved = scenario.trader.journal.resolved()
        assert resolved, "no trade closed, so no outcome was attributed"
        for entry in resolved:
            assert entry.attribution.value
            assert entry.attribution_rationale


# ==================================================================================
# AUDIT 5 — execution under failure
# ==================================================================================


class TestExecutionFailureModes:
    """Every one of these is a way a venue misbehaves in practice."""

    async def _positioned(self) -> Scenario:
        scenario = Scenario(trending(280))
        await scenario.start()
        await scenario.run(warmup=270)
        return scenario

    async def test_an_outage_never_produces_a_duplicate_position(self) -> None:
        scenario = await self._positioned()
        before = len(scenario.kernel.cache.open_positions())
        scenario.venue.inject_outage(3 * HOUR)
        for i in range(280, 285):
            scenario.clock.set_time(UnixNanos(int(T0) + (i + 1) * HOUR))
            scenario.trader.ingest(
                _bars(
                    scenario.instrument_id,
                    [scenario.prices[-1]],
                    start=UnixNanos(int(T0) + i * HOUR),
                )
            )
            scenario.push_book(scenario.prices[-1])
            await scenario.trader.run_cycle(scenario.instrument_id)
        after = scenario.kernel.cache.open_positions()
        keys = [(p.instrument_id, p.strategy_id) for p in after]
        assert len(keys) == len(set(keys))
        assert len(after) <= max(before, 1)

    async def test_a_duplicate_fill_is_absorbed_idempotently(self) -> None:
        scenario = await self._positioned()
        fills = scenario.kernel.cache.all_fills
        assert fills, "no fill to duplicate"
        original = fills[0]
        position_before = scenario.kernel.cache.net_position(original.instrument_id)
        for _ in range(10):
            scenario.kernel.execution_engine.on_fill(original)
        assert scenario.kernel.cache.net_position(original.instrument_id) == position_before

    async def test_cancelling_a_filled_order_is_refused(self) -> None:
        scenario = await self._positioned()
        filled = [o for o in scenario.kernel.cache.orders if o.is_terminal]
        assert filled, "no terminal order to cancel"
        ack = await scenario.venue.cancel_order(filled[0].client_order_id)
        assert not ack.accepted

    async def test_reconciliation_after_an_outage_leaves_state_consistent(self) -> None:
        scenario = await self._positioned()
        scenario.venue.inject_outage(HOUR)
        scenario.clock.set_time(UnixNanos(int(T0) + 300 * HOUR))
        mass = await scenario.venue.mass_status()
        report = scenario.kernel.reconciler.reconcile(mass)
        local = {
            p.instrument_id: p.signed_quantity
            for p in scenario.kernel.cache.open_positions()
        }
        venue = {p.instrument_id: p.signed_quantity for p in mass.positions}
        for instrument_id, quantity in venue.items():
            assert local.get(instrument_id, Decimal(0)) == quantity
        assert report.positions_checked >= 0

    async def test_a_wide_spread_stops_trading_rather_than_crossing_it(self) -> None:
        scenario = Scenario(trending(300))
        await scenario.start()
        results = await scenario.run(warmup=290, spread_bps=800.0)
        acted = [r for r in results if r.order_id]
        denied = [r for r in results if r.deny_reason == "SPREAD_TOO_WIDE"]
        assert denied or not acted

    async def test_extreme_volatility_does_not_produce_an_impossible_portfolio(
        self,
    ) -> None:
        scenario = Scenario(high_volatility(320, seed=99))
        await scenario.start()
        await scenario.run()
        portfolio = scenario.kernel.cache.portfolio(scenario.clock.timestamp_ns())
        assert portfolio.cash >= 0
        assert portfolio.equity >= 0
        assert all(p.quantity.value > 0 for p in portfolio.open_positions)
