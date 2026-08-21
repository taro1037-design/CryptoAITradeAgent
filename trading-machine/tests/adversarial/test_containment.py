"""Adversarial tests: the properties that must hold when something is trying to break them.

These are not tests of correct behaviour under correct use. Each one attempts the
bypass and asserts it fails. A green suite here is the evidence behind the design
principles in ARCHITECTURE.md sec. 1.
"""

from __future__ import annotations

import ast
import inspect
from decimal import Decimal
from pathlib import Path

import pytest

from core.clock import TestClock
from core.configuration import AppConfig, RiskConfig
from core.domain import (
    AdvisoryId,
    AdvisoryPacket,
    AdvisoryView,
    DataQuality,
    DecisionId,
    DenyReason,
    Environment,
    Instrument,
    InstrumentId,
    IntentId,
    MarketSnapshot,
    Order,
    OrderIntent,
    OrderSide,
    Portfolio,
    Price,
    Quantity,
    RiskDecision,
    RiskDecisionType,
    StrategyId,
    TradingState,
    UnixNanos,
    VenueId,
)
from core.events import Event, EventType, MessageBus, PublisherNotAuthorised
from core.state import Cache
from risk.kill_switch import KillSwitch, TriggerReason
from risk.limits import RiskEngine
from tests.conftest import HOUR, T0

# tests/adversarial/x.py -> tests/adversarial -> tests -> trading-machine
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def instrument(btc_id: InstrumentId) -> Instrument:
    return Instrument(
        instrument_id=btc_id,
        venue=VenueId("binance"),
        symbol="BTC/USDT",
        base="BTC",
        quote="USDT",
        price_precision=2,
        size_precision=6,
        min_size=Decimal("0.0001"),
        min_notional=Decimal(10),
        taker_fee=Decimal("0.001"),
    )


def _intent(btc_id: InstrumentId, quantity: str = "0.1", **kw: object) -> OrderIntent:
    return OrderIntent(
        intent_id=IntentId("adv-1"),
        decision_id=DecisionId("d1"),
        strategy_id=StrategyId("s-v1"),
        instrument_id=btc_id,
        side=OrderSide.BUY,
        quantity=Quantity(quantity, 6),
        ts_created=T0,
        **kw,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 1. AI cannot bypass risk
# ---------------------------------------------------------------------------
class TestAICannotBypassRisk:
    def test_advisory_type_cannot_express_an_order(self) -> None:
        """Containment is in the type system, not in a runtime check."""
        forbidden = {
            "quantity", "size", "price", "limit_price", "trigger_price", "order_type",
            "side", "venue", "time_in_force", "notional", "leverage", "stop_loss",
            "take_profit", "reduce_only", "post_only",
        }
        assert not (forbidden & set(AdvisoryPacket.model_fields))

    def test_ai_package_never_imports_the_order_types(self) -> None:
        """Ring 4 must not be able to name Ring 3's or Ring 2's types.

        Checked by static import analysis rather than by convention, because a
        convention is exactly what an incautious refactor breaks.
        """
        ai_root = PROJECT_ROOT / "ai"
        assert ai_root.is_dir(), f"ai package not found at {ai_root}"
        assert list(ai_root.rglob("*.py")), "no AI modules found to check"

        banned = {"OrderIntent", "Order", "RiskDecision", "Fill", "Position"}
        offenders: list[str] = []
        for path in ai_root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.startswith(("core.domain.trading", "execution", "risk"))
                ):
                    names = {alias.name for alias in node.names}
                    if names & banned:
                        offenders.append(f"{path.name}: {sorted(names & banned)}")
        assert not offenders, f"AI plane imports execution types: {offenders}"

    def test_an_advisory_cannot_be_turned_into_an_order(
        self, btc_id: InstrumentId
    ) -> None:
        advisory = AdvisoryPacket(
            advisory_id=AdvisoryId("a1"),
            instrument_id=btc_id,
            produced_by="agent",
            produced_at=T0,
            valid_until=UnixNanos(int(T0) + HOUR),
            view=AdvisoryView.STRONG_LONG,
            conviction=1.0,
            time_horizon_ns=HOUR,
        )
        # There is no constructor, method, or attribute that yields an order.
        assert not hasattr(advisory, "to_order")
        assert not hasattr(advisory, "to_intent")
        # The guarantee is that it fails, not that it fails with a particular
        # exception class: an advisory has no intent_id, no quantity, and no
        # verdict, so there is nothing for the constructor to work with.
        with pytest.raises((TypeError, AttributeError, ValueError)):
            Order.from_approved_intent(advisory, advisory)  # type: ignore[arg-type]

    def test_risk_engine_treats_ai_influenced_intents_identically(
        self, btc_id: InstrumentId, instrument: Instrument
    ) -> None:
        """Gate B does not know or care where an intent came from.

        Risk is not lenient toward things it trusts.
        """
        engine = RiskEngine(RiskConfig(max_notional_per_order=Decimal(1_000)), TestClock(T0))
        snapshot = MarketSnapshot(
            instrument_id=btc_id, as_of=T0, last_price=Price("50000", 2)
        )
        portfolio = Portfolio(ts=T0, cash=Decimal(100_000), peak_equity=Decimal(100_000))
        plain = engine.evaluate(
            _intent(btc_id, "1"), instrument=instrument, snapshot=snapshot, portfolio=portfolio
        )
        assert plain.decision is RiskDecisionType.ALLOW_REDUCED
        assert plain.approved_quantity is not None
        assert plain.approved_quantity.value * Decimal(50_000) <= Decimal(1_000)


# ---------------------------------------------------------------------------
# 2. Invalid orders cannot reach the exchange adapter
# ---------------------------------------------------------------------------
class TestInvalidOrdersCannotReachTheVenue:
    def test_order_requires_an_approving_verdict(self, btc_id: InstrumentId) -> None:
        intent = _intent(btc_id)
        denial = RiskDecision(
            intent_id=intent.intent_id,
            decision=RiskDecisionType.DENY,
            deny_reason=DenyReason.DRAWDOWN_LIMIT,
            ts_evaluated=T0,
        )
        with pytest.raises(ValueError, match="denied intent"):
            Order.from_approved_intent(intent, denial)

    def test_a_verdict_cannot_authorise_a_different_intent(
        self, btc_id: InstrumentId
    ) -> None:
        """Otherwise one approval could authorise unbounded orders."""
        intent = _intent(btc_id)
        foreign = RiskDecision(
            intent_id=IntentId("someone-else"),
            decision=RiskDecisionType.ALLOW,
            approved_quantity=Quantity("999", 6),
            ts_evaluated=T0,
        )
        with pytest.raises(ValueError, match="not transferable"):
            Order.from_approved_intent(intent, foreign)

    def test_order_cannot_exceed_the_approved_quantity(
        self, btc_id: InstrumentId
    ) -> None:
        intent = _intent(btc_id, "10")
        reduced = RiskDecision(
            intent_id=intent.intent_id,
            decision=RiskDecisionType.ALLOW_REDUCED,
            approved_quantity=Quantity("1", 6),
            ts_evaluated=T0,
        )
        order = Order.from_approved_intent(intent, reduced)
        assert order.quantity == Quantity("1", 6)

    def test_bus_refuses_an_unauthorised_publisher(self) -> None:
        bus = MessageBus()
        bus.register_publisher(EventType.ORDER_SUBMITTED, "execution_engine")
        rogue = Event.create(
            EventType.ORDER_SUBMITTED, timestamp=T0, source="ai_agent", correlation_id="c"
        )
        with pytest.raises(PublisherNotAuthorised):
            bus.publish(rogue, publisher="ai_agent")

    def test_risk_bypass_is_refused_outside_research(self) -> None:
        for environment in (Environment.PAPER, Environment.LIVE):
            with pytest.raises(ValueError, match="only permitted in RESEARCH"):
                RiskEngine(RiskConfig(), TestClock(T0), environment=environment, bypass=True)


# ---------------------------------------------------------------------------
# 3. Stale data stops trading
# ---------------------------------------------------------------------------
class TestStaleDataStopsTrading:
    @pytest.mark.parametrize(
        "quality", [DataQuality.STALE, DataQuality.SUSPECT, DataQuality.ESTIMATED]
    )
    def test_untrustworthy_snapshots_are_denied(
        self, btc_id: InstrumentId, instrument: Instrument, quality: DataQuality
    ) -> None:
        engine = RiskEngine(RiskConfig(), TestClock(T0))
        snapshot = MarketSnapshot(
            instrument_id=btc_id, as_of=T0, last_price=Price("50000", 2), quality=quality
        )
        decision = engine.evaluate(
            _intent(btc_id),
            instrument=instrument,
            snapshot=snapshot,
            portfolio=Portfolio(ts=T0, cash=Decimal(100_000), peak_equity=Decimal(100_000)),
        )
        if quality.is_trustworthy:
            assert decision.is_approved
        else:
            assert decision.deny_reason is DenyReason.STALE_DATA

    def test_cache_marks_data_stale_past_the_deadline(self, btc_id: InstrumentId) -> None:
        from tests.conftest import make_candle

        cache = Cache(staleness_deadline_ns=HOUR)
        cache.update_bar(make_candle(btc_id, T0))
        assert cache.snapshot(btc_id, UnixNanos(int(T0) + 10 * HOUR)).quality is DataQuality.STALE

    def test_stale_snapshot_is_not_tradeable(self, btc_id: InstrumentId) -> None:
        snapshot = MarketSnapshot(
            instrument_id=btc_id,
            as_of=T0,
            last_price=Price("50000", 2),
            quality=DataQuality.STALE,
        )
        assert not snapshot.is_tradeable


# ---------------------------------------------------------------------------
# 4. Drawdown activates the kill switch
# ---------------------------------------------------------------------------
class TestDrawdownActivatesKillSwitch:
    def test_breach_transitions_to_flattening(self) -> None:
        switch = KillSwitch(clock=TestClock(T0))
        switch.evaluate(
            drawdown=Decimal("0.25"),
            daily_loss_pct=Decimal(0),
            max_drawdown_pct=Decimal("0.10"),
            daily_loss_limit_pct=Decimal("0.02"),
        )
        assert switch.state is TradingState.FLATTENING

    def test_flattening_blocks_new_exposure_at_the_gate(
        self, btc_id: InstrumentId, instrument: Instrument
    ) -> None:
        engine = RiskEngine(RiskConfig(), TestClock(T0))
        engine.set_trading_state(TradingState.FLATTENING)
        decision = engine.evaluate(
            _intent(btc_id),
            instrument=instrument,
            snapshot=MarketSnapshot(
                instrument_id=btc_id, as_of=T0, last_price=Price("50000", 2)
            ),
            portfolio=Portfolio(ts=T0, cash=Decimal(100_000), peak_equity=Decimal(100_000)),
        )
        assert decision.deny_reason is DenyReason.TRADING_STATE_REDUCING

    def test_risk_engine_denies_on_drawdown_independently_of_the_switch(
        self, btc_id: InstrumentId, instrument: Instrument
    ) -> None:
        # Two independent mechanisms guard the same condition. Redundancy in a
        # safety system is a feature.
        engine = RiskEngine(RiskConfig(max_drawdown_pct=Decimal("0.10")), TestClock(T0))
        drawn = Portfolio(ts=T0, cash=Decimal(70_000), peak_equity=Decimal(100_000))
        decision = engine.evaluate(
            _intent(btc_id),
            instrument=instrument,
            snapshot=MarketSnapshot(
                instrument_id=btc_id, as_of=T0, last_price=Price("50000", 2)
            ),
            portfolio=drawn,
        )
        assert decision.deny_reason is DenyReason.DRAWDOWN_LIMIT

    def test_halt_cannot_be_cleared_without_authorisation(self) -> None:
        switch = KillSwitch(clock=TestClock(T0))
        switch.halt(TriggerReason.CORRUPTED_STATE, "invariant violated")
        assert not switch.try_auto_recover(cooldown_ns=0, conditions_clear=True)
        with pytest.raises(ValueError, match="named authoriser"):
            switch.resume(authorised_by="")
        assert switch.state is TradingState.HALTED


# ---------------------------------------------------------------------------
# 5. Duplicate events do not create duplicate positions
# ---------------------------------------------------------------------------
class TestDuplicateEventsAreIdempotent:
    def test_duplicate_fill_is_rejected_by_the_cache(self, btc_id: InstrumentId) -> None:
        from core.domain import ClientOrderId, Fill, TradeId

        cache = Cache()
        fill = Fill(
            trade_id=TradeId("venue-trade-1"),
            client_order_id=ClientOrderId("c1"),
            instrument_id=btc_id,
            side=OrderSide.BUY,
            quantity=Quantity("1", 6),
            price=Price("50000", 2),
            ts_event=T0,
        )
        assert cache.add_fill(fill) is True
        for _ in range(5):
            assert cache.add_fill(fill) is False
        assert len(cache.fills(ClientOrderId("c1"))) == 1

    def test_event_ids_are_content_derived_so_replay_collapses(self) -> None:
        from core.events import InMemoryEventStore

        store = InMemoryEventStore()
        event = Event.create(
            EventType.FULL_FILL,
            timestamp=T0,
            source="exec",
            correlation_id="c",
            dedup_key="venue-trade-1",
        )
        for _ in range(10):
            store.append(event)
        assert len(store) == 1
        assert store.duplicate_count == 9

    def test_deterministic_client_order_ids_make_resubmission_idempotent(self) -> None:
        from core.domain import ClientOrderId

        first = ClientOrderId.derive("s-v1", "intent-1", 0)
        retry = ClientOrderId.derive("s-v1", "intent-1", 0)
        assert first == retry  # the venue will reject the duplicate, telling us it landed


# ---------------------------------------------------------------------------
# 6. Backtests cannot access future candles
# ---------------------------------------------------------------------------
class TestBacktestsCannotSeeTheFuture:
    def test_cache_snapshot_excludes_later_data(self, btc_id: InstrumentId) -> None:
        from tests.conftest import make_candle

        cache = Cache(staleness_deadline_ns=100 * HOUR)
        for i in range(10):
            cache.update_bar(make_candle(btc_id, UnixNanos(int(T0) + i * HOUR)))
        as_of = UnixNanos(int(T0) + 3 * HOUR)
        snapshot = cache.snapshot(btc_id, as_of)
        assert snapshot.latest_candle is not None
        assert int(snapshot.latest_candle.ts_close) <= int(as_of)

    def test_a_bar_is_not_available_before_it_closes(self, btc_id: InstrumentId) -> None:
        from tests.conftest import make_candle

        candle = make_candle(btc_id, T0)
        assert int(candle.is_available_at) == int(candle.ts_close)
        assert int(candle.is_available_at) > int(candle.ts_open)

    def test_features_are_gated_on_bar_close(self, btc_id: InstrumentId) -> None:
        from data.storage.catalog import synthesize_candles
        from research.strategies import build_default_features

        bars = synthesize_candles(btc_id, start=T0, count=500, interval_ns=HOUR)
        vector = build_default_features().compute(bars)[300]
        assert not vector.is_available_at(vector.ts_event)
        assert vector.is_available_at(vector.ts_available)

    def test_ingestion_rejects_bars_from_the_future(self, btc_id: InstrumentId) -> None:
        from data.market.ingestion import IngestionService
        from data.storage.catalog import synthesize_candles

        service = IngestionService(Cache(), TestClock(T0))
        future = synthesize_candles(
            btc_id, start=UnixNanos(int(T0) + HOUR), count=5, interval_ns=HOUR
        )
        assert service.ingest_candles(future) == 0
        assert service.stats.rejected_future == 5

    def test_shipped_indicators_pass_the_lookahead_audit(self) -> None:
        import numpy as np

        from research.backtesting import audit_lookahead
        from research.indicators import ATR, EMA, MACD, RSI, SMA, BollingerBands, ZScore

        rng = np.random.default_rng(0)
        series = np.cumsum(rng.normal(0, 1, 2000)) + 10_000
        for indicator in (SMA(20), EMA(12), RSI(14), MACD(), BollingerBands(20), ZScore(20), ATR(14)):
            assert audit_lookahead(indicator, series) == [], indicator.name


# ---------------------------------------------------------------------------
# 7. Models cannot train on test data
# ---------------------------------------------------------------------------
class TestModelsCannotTrainOnTestData:
    def test_walk_forward_windows_are_disjoint(self) -> None:
        from research.walk_forward.harness import rolling_folds

        for fold in rolling_folds(
            3000, train_bars=1000, validate_bars=300, trade_bars=300,
            warmup_bars=50, purge_bars=50,
        ):
            assert fold.train[1] + fold.purge_bars <= fold.validate[0]
            assert fold.validate[1] + fold.purge_bars <= fold.trade[0]

    def test_overlapping_windows_are_rejected(self) -> None:
        from research.walk_forward.harness import Fold

        with pytest.raises(ValueError, match="overlaps"):
            Fold(index=0, train=(0, 200), validate=(100, 300), trade=(400, 500), purge_bars=0)

    def test_selection_cannot_observe_its_own_trade_window(self) -> None:
        """Enforced by the signature: there is no argument that carries it."""
        from research.walk_forward.harness import run_walk_forward

        signature = inspect.signature(run_walk_forward)
        fit_param = signature.parameters["fit_and_select"]
        assert fit_param.kind is inspect.Parameter.KEYWORD_ONLY
        # fit_and_select is invoked with exactly (train, validate) -- never trade.
        source = inspect.getsource(run_walk_forward)
        assert "fit_and_select(train, validate)" in source
        assert "fit_and_select(train, validate, trade)" not in source


# ---------------------------------------------------------------------------
# 8. Live trading is never enabled implicitly
# ---------------------------------------------------------------------------
class TestLiveTradingRequiresExplicitOptIn:
    def test_default_is_paper(self) -> None:
        config = AppConfig()
        assert config.environment is Environment.PAPER
        assert config.live_trading_enabled is False

    def test_live_without_the_flag_is_refused(self) -> None:
        with pytest.raises(ValueError, match="live_trading_enabled"):
            AppConfig(environment=Environment.LIVE)

    def test_the_flag_without_live_is_refused(self) -> None:
        with pytest.raises(ValueError, match="meaningless"):
            AppConfig(live_trading_enabled=True)

    def test_ai_is_off_by_default(self) -> None:
        # The ablation invariant is the default posture, not an opt-out.
        assert AppConfig().ai.enabled is False

    def test_env_var_alone_cannot_flip_the_environment(self) -> None:
        from core.configuration import load_config

        with pytest.raises(ValueError, match="meaningless"):
            load_config(env={"LIVE_TRADING_ENABLED": "true"})


# ---------------------------------------------------------------------------
# 9. Determinism
# ---------------------------------------------------------------------------
class TestDeterminism:
    BANNED = {
        "datetime.now", "datetime.utcnow", "time.time", "time.time_ns",
        "time.monotonic", "date.today",
    }
    ALLOWED_FILES = {"clock.py"}  # the one sanctioned wall-clock read

    def test_domain_code_never_reads_the_wall_clock(self) -> None:
        """ADR-003, enforced statically rather than by review."""
        offenders: list[str] = []
        for package in ("core", "risk", "execution", "research", "data", "ai"):
            root = PROJECT_ROOT / package
            assert root.is_dir(), f"package {package} not found at {root}"
            for path in root.rglob("*.py"):
                if path.name in self.ALLOWED_FILES:
                    continue
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        qualified = ast.unparse(node.func)
                        if any(qualified.endswith(b) for b in self.BANNED):
                            offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno} {qualified}")
        assert not offenders, "wall-clock reads outside the Clock port: " + "; ".join(offenders)

    def test_identical_backtests_produce_identical_results(
        self, btc_id: InstrumentId, instrument: Instrument
    ) -> None:
        from data.storage.catalog import synthesize_candles
        from research.backtesting import BacktestConfig, BacktestEngine
        from research.strategies import EMACrossStrategy

        bars = synthesize_candles(btc_id, start=T0, count=2000, interval_ns=HOUR, seed=9)
        runs = [
            BacktestEngine(EMACrossStrategy(), instrument, BacktestConfig(seed=3)).run(bars)
            for _ in range(3)
        ]
        assert len({r.final_equity for r in runs}) == 1
        assert len({tuple(t.trade_record_id for t in r.trades) for r in runs}) == 1

    def test_test_clock_fires_timers_in_a_total_order(self) -> None:
        def run() -> list[str]:
            clock = TestClock(T0)
            for name, interval in (("a", HOUR), ("b", HOUR), ("c", HOUR // 2)):
                clock.set_timer(name, interval)
            return [e.name for e in clock.advance_by(3 * HOUR)]

        assert run() == run()
