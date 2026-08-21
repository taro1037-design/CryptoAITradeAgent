"""Risk engine: checks, graduated reduction, protections, kill switch, sizing."""

from __future__ import annotations

from decimal import Decimal

import pytest

from core.clock import TestClock
from core.configuration import RiskConfig
from core.domain import (
    BookLevel,
    CloseType,
    DataQuality,
    DecisionId,
    DenyReason,
    Environment,
    Instrument,
    InstrumentId,
    IntentId,
    MarketSnapshot,
    OrderBook,
    OrderIntent,
    OrderSide,
    Portfolio,
    Position,
    PositionId,
    PositionSide,
    Price,
    Quantity,
    RiskDecisionType,
    StrategyId,
    TradingState,
    UnixNanos,
    VenueId,
)
from core.events import InMemoryEventStore, MessageBus
from risk.kill_switch import KillSwitch, ProtectionRegistry, TriggerReason
from risk.limits import RiskEngine
from risk.position_sizing import (
    FixedFractional,
    FixedNotional,
    KellyFractional,
    RiskPerTrade,
    SizingContext,
    VolatilityTargeted,
    apply_advisory_band,
)
from tests.conftest import HOUR, MINUTE, T0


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
        max_size=Decimal(100),
        min_notional=Decimal(10),
        taker_fee=Decimal("0.001"),
    )


@pytest.fixture
def snapshot(btc_id: InstrumentId) -> MarketSnapshot:
    return MarketSnapshot(
        instrument_id=btc_id, as_of=T0, last_price=Price("50000", 2), quality=DataQuality.OK
    )


@pytest.fixture
def portfolio() -> Portfolio:
    return Portfolio(ts=T0, cash=Decimal(100_000), peak_equity=Decimal(100_000))


@pytest.fixture
def engine() -> RiskEngine:
    return RiskEngine(
        RiskConfig(
            max_notional_per_order=Decimal(10_000),
            max_gross_exposure=Decimal(50_000),
            max_net_exposure=Decimal(50_000),
            max_exposure_per_instrument=Decimal(25_000),
            max_concurrent_positions=3,
        ),
        TestClock(T0),
    )


def intent(
    btc_id: InstrumentId, quantity: str, *, side: OrderSide = OrderSide.BUY, **kw: object
) -> OrderIntent:
    from core.domain import ExecutionConstraints

    constraints = kw.pop("constraints", ExecutionConstraints())
    return OrderIntent(
        intent_id=IntentId(f"i-{quantity}-{side.value}"),
        decision_id=DecisionId("d1"),
        strategy_id=StrategyId("s-v1"),
        instrument_id=btc_id,
        side=side,
        quantity=Quantity(quantity, 6),
        constraints=constraints,  # type: ignore[arg-type]
        ts_created=T0,
        **kw,  # type: ignore[arg-type]
    )


class TestRiskEngineApproval:
    def test_approves_a_reasonable_order(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snapshot, portfolio=portfolio
        )
        assert decision.decision is RiskDecisionType.ALLOW
        assert decision.approved_quantity == Quantity("0.1", 6)

    def test_records_every_check_including_passes(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        # Recording passes is what makes near-miss monitoring possible.
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snapshot, portfolio=portfolio
        )
        assert len(decision.checks_run) >= 14
        assert all(c.passed for c in decision.checks_run)
        assert any(c.utilisation is not None for c in decision.checks_run)

    def test_reduces_rather_than_denying_where_possible(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        decision = engine.evaluate(
            intent(btc_id, "5"), instrument=instrument, snapshot=snapshot, portfolio=portfolio
        )
        assert decision.decision is RiskDecisionType.ALLOW_REDUCED
        assert decision.approved_quantity is not None
        assert decision.approved_quantity.value < Decimal(5)
        assert decision.approved_quantity.value * Decimal(50_000) <= Decimal(10_000)

    def test_reductions_compose_across_checks(
        self, btc_id: InstrumentId, instrument, snapshot
    ) -> None:
        # A later check must see the quantity an earlier one already reduced.
        engine = RiskEngine(
            RiskConfig(
                max_notional_per_order=Decimal(20_000),
                max_gross_exposure=Decimal(5_000),
                max_net_exposure=Decimal(5_000),
                max_exposure_per_instrument=Decimal(5_000),
            ),
            TestClock(T0),
        )
        decision = engine.evaluate(
            intent(btc_id, "10"),
            instrument=instrument,
            snapshot=snapshot,
            portfolio=Portfolio(ts=T0, cash=Decimal(100_000), peak_equity=Decimal(100_000)),
        )
        assert decision.approved_quantity is not None
        assert decision.approved_quantity.value * Decimal(50_000) <= Decimal(5_000)


class TestRiskEngineDenials:
    @pytest.mark.parametrize(
        ("quantity", "reason"),
        [("0.000001", DenyReason.BELOW_MIN_SIZE), ("0.00015", DenyReason.BELOW_MIN_NOTIONAL)],
    )
    def test_size_and_notional_floors(
        self,
        engine: RiskEngine,
        btc_id: InstrumentId,
        instrument,
        snapshot,
        portfolio,
        quantity: str,
        reason: DenyReason,
    ) -> None:
        decision = engine.evaluate(
            intent(btc_id, quantity),
            instrument=instrument,
            snapshot=snapshot,
            portfolio=portfolio,
        )
        assert decision.decision is RiskDecisionType.DENY
        assert decision.deny_reason is reason

    def test_unknown_instrument_is_denied(
        self, engine: RiskEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=None, snapshot=snapshot, portfolio=portfolio
        )
        assert decision.deny_reason is DenyReason.UNKNOWN_INSTRUMENT

    @pytest.mark.parametrize("quality", [DataQuality.STALE, DataQuality.SUSPECT])
    def test_stale_data_stops_trading(
        self,
        engine: RiskEngine,
        btc_id: InstrumentId,
        instrument,
        portfolio,
        quality: DataQuality,
    ) -> None:
        stale = MarketSnapshot(
            instrument_id=btc_id, as_of=T0, last_price=Price("50000", 2), quality=quality
        )
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=stale, portfolio=portfolio
        )
        assert decision.deny_reason is DenyReason.STALE_DATA

    def test_no_reference_price_is_denied(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, portfolio
    ) -> None:
        empty = MarketSnapshot(instrument_id=btc_id, as_of=T0)
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=empty, portfolio=portfolio
        )
        assert decision.deny_reason is DenyReason.STALE_DATA

    def test_inactive_instrument_is_denied(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        decision = engine.evaluate(
            intent(btc_id, "0.1"),
            instrument=instrument.model_copy(update={"active": False}),
            snapshot=snapshot,
            portfolio=portfolio,
        )
        assert decision.deny_reason is DenyReason.INSTRUMENT_NOT_TRADEABLE

    def test_drawdown_limit_denies(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot
    ) -> None:
        drawn_down = Portfolio(ts=T0, cash=Decimal(80_000), peak_equity=Decimal(100_000))
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snapshot, portfolio=drawn_down
        )
        assert decision.deny_reason is DenyReason.DRAWDOWN_LIMIT

    def test_insufficient_collateral_is_denied(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot
    ) -> None:
        broke = Portfolio(ts=T0, cash=Decimal(5), peak_equity=Decimal(5))
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snapshot, portfolio=broke
        )
        # Leverage and collateral are two readings of the same condition; either
        # refusal is correct, and both name a real limit.
        assert decision.deny_reason in (
            DenyReason.INSUFFICIENT_COLLATERAL,
            DenyReason.LEVERAGE_LIMIT,
        )

    def test_max_positions_denies_a_new_instrument(
        self, engine: RiskEngine, btc_id: InstrumentId, eth_id: InstrumentId, instrument, snapshot
    ) -> None:
        positions = tuple(
            Position(
                position_id=PositionId(f"p{i}"),
                instrument_id=InstrumentId.of(f"X{i}/USDT", "binance"),
                strategy_id=StrategyId("s-v1"),
                side=PositionSide.LONG,
                quantity=Quantity("1", 6),
                avg_entry_price=Price("100", 2),
                ts_opened=T0,
                ts_last_update=T0,
            )
            for i in range(3)
        )
        full = Portfolio(
            ts=T0, cash=Decimal(100_000), positions=positions, peak_equity=Decimal(100_000)
        )
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snapshot, portfolio=full
        )
        assert decision.deny_reason is DenyReason.MAX_POSITIONS

    def test_rate_limit_denies_a_hot_loop(
        self, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        engine = RiskEngine(
            RiskConfig(max_orders_per_minute_per_strategy=2), TestClock(T0)
        )
        for i in range(2):
            engine.evaluate(
                intent(btc_id, f"0.1{i}"),
                instrument=instrument, snapshot=snapshot, portfolio=portfolio,
            )
        decision = engine.evaluate(
            intent(btc_id, "0.13"), instrument=instrument, snapshot=snapshot, portfolio=portfolio
        )
        assert decision.deny_reason is DenyReason.RATE_LIMIT

    def test_wide_spread_denies(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, portfolio
    ) -> None:
        wide = OrderBook(
            instrument_id=btc_id,
            ts_event=T0,
            ts_init=T0,
            bids=(BookLevel(price=Price("49000", 2), size=Quantity("10", 6)),),
            asks=(BookLevel(price=Price("51000", 2), size=Quantity("10", 6)),),
        )
        snap = MarketSnapshot(instrument_id=btc_id, as_of=T0, book=wide)
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snap, portfolio=portfolio
        )
        assert decision.deny_reason is DenyReason.SPREAD_TOO_WIDE

    def test_venue_and_model_health_gate_trading(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        engine.set_venue_health(False)
        assert (
            engine.evaluate(
                intent(btc_id, "0.1"),
                instrument=instrument, snapshot=snapshot, portfolio=portfolio,
            ).deny_reason
            is DenyReason.VENUE_UNHEALTHY
        )
        engine.set_venue_health(True)
        engine.set_model_health(False)
        assert (
            engine.evaluate(
                intent(btc_id, "0.11"),
                instrument=instrument, snapshot=snapshot, portfolio=portfolio,
            ).deny_reason
            is DenyReason.MODEL_UNHEALTHY
        )


class TestTradingStateEnforcement:
    def test_halted_denies_everything_ordinary(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        engine.set_trading_state(TradingState.HALTED)
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snapshot, portfolio=portfolio
        )
        assert decision.deny_reason is DenyReason.TRADING_HALTED

    def test_halted_still_permits_a_reduce_only_exit(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot
    ) -> None:
        # A halted system that stops honouring stop-losses has made things worse.
        from core.domain import ExecutionConstraints

        engine.set_trading_state(TradingState.HALTED)
        held = Portfolio(
            ts=T0,
            cash=Decimal(100_000),
            positions=(
                Position(
                    position_id=PositionId("p1"),
                    instrument_id=btc_id,
                    strategy_id=StrategyId("s-v1"),
                    side=PositionSide.LONG,
                    quantity=Quantity("1", 6),
                    avg_entry_price=Price("50000", 2),
                    ts_opened=T0,
                    ts_last_update=T0,
                ),
            ),
            marks={btc_id: Decimal(50_000)},
            peak_equity=Decimal(100_000),
        )
        decision = engine.evaluate(
            intent(
                btc_id, "0.1", side=OrderSide.SELL,
                constraints=ExecutionConstraints(reduce_only=True),
            ),
            instrument=instrument,
            snapshot=snapshot,
            portfolio=held,
        )
        assert decision.is_approved

    def test_reducing_denies_an_increase_but_allows_a_decrease(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot
    ) -> None:
        engine.set_trading_state(TradingState.REDUCING)
        held = Portfolio(
            ts=T0,
            cash=Decimal(100_000),
            positions=(
                Position(
                    position_id=PositionId("p1"),
                    instrument_id=btc_id,
                    strategy_id=StrategyId("s-v1"),
                    side=PositionSide.LONG,
                    quantity=Quantity("1", 6),
                    avg_entry_price=Price("50000", 2),
                    ts_opened=T0,
                    ts_last_update=T0,
                ),
            ),
            marks={btc_id: Decimal(50_000)},
            peak_equity=Decimal(100_000),
        )
        buy = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snapshot, portfolio=held
        )
        sell = engine.evaluate(
            intent(btc_id, "0.1", side=OrderSide.SELL),
            instrument=instrument, snapshot=snapshot, portfolio=held,
        )
        assert buy.deny_reason is DenyReason.TRADING_STATE_REDUCING
        assert sell.is_approved


class TestReduceOnly:
    def test_reduce_only_without_a_position_is_denied(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        # A missing position is not permission.
        from core.domain import ExecutionConstraints

        decision = engine.evaluate(
            intent(
                btc_id, "0.1", side=OrderSide.SELL,
                constraints=ExecutionConstraints(reduce_only=True),
            ),
            instrument=instrument, snapshot=snapshot, portfolio=portfolio,
        )
        assert decision.deny_reason is DenyReason.POSITION_NOT_FOUND

    def test_reduce_only_in_the_wrong_direction_is_denied(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot
    ) -> None:
        from core.domain import ExecutionConstraints

        held = Portfolio(
            ts=T0,
            cash=Decimal(100_000),
            positions=(
                Position(
                    position_id=PositionId("p1"),
                    instrument_id=btc_id,
                    strategy_id=StrategyId("s-v1"),
                    side=PositionSide.LONG,
                    quantity=Quantity("1", 6),
                    avg_entry_price=Price("50000", 2),
                    ts_opened=T0,
                    ts_last_update=T0,
                ),
            ),
            marks={btc_id: Decimal(50_000)},
            peak_equity=Decimal(100_000),
        )
        decision = engine.evaluate(
            intent(
                btc_id, "0.1", side=OrderSide.BUY,
                constraints=ExecutionConstraints(reduce_only=True),
            ),
            instrument=instrument, snapshot=snapshot, portfolio=held,
        )
        assert decision.deny_reason is DenyReason.REDUCE_ONLY_WOULD_INCREASE


class TestCollateralLocking:
    def test_batch_locking_prevents_collective_overallocation(
        self, btc_id: InstrumentId, instrument, snapshot
    ) -> None:
        """N individually-affordable orders must not collectively over-allocate."""
        engine = RiskEngine(
            RiskConfig(
                max_notional_per_order=Decimal(50_000),
                max_gross_exposure=Decimal(1_000_000),
                max_net_exposure=Decimal(1_000_000),
                max_exposure_per_instrument=Decimal(1_000_000),
                max_concurrent_positions=10,
                max_orders_per_minute_per_strategy=100,
            ),
            TestClock(T0),
        )
        # Cash covers roughly one 0.5 BTC order at 50k; three are requested.
        portfolio = Portfolio(ts=T0, cash=Decimal(26_000), peak_equity=Decimal(26_000))
        intents = [
            intent(btc_id, "0.5").model_copy(update={"intent_id": IntentId(f"batch-{i}")})
            for i in range(3)
        ]
        decisions = engine.evaluate_batch(
            intents,
            instruments={btc_id: instrument},
            snapshots={btc_id: snapshot},
            portfolio=portfolio,
        )
        approved_notional = sum(
            (
                d.approved_quantity.value * Decimal(50_000)
                for d in decisions
                if d.approved_quantity is not None
            ),
            Decimal(0),
        )
        assert approved_notional <= portfolio.cash

    def test_without_locking_the_same_batch_would_overallocate(
        self, btc_id: InstrumentId, instrument, snapshot
    ) -> None:
        # Demonstrates that the locking is what does the work, not the other limits.
        engine = RiskEngine(
            RiskConfig(
                max_notional_per_order=Decimal(50_000),
                max_gross_exposure=Decimal(1_000_000),
                max_net_exposure=Decimal(1_000_000),
                max_exposure_per_instrument=Decimal(1_000_000),
                max_concurrent_positions=10,
                max_orders_per_minute_per_strategy=100,
            ),
            TestClock(T0),
        )
        portfolio = Portfolio(ts=T0, cash=Decimal(26_000), peak_equity=Decimal(26_000))
        unlocked = [
            engine.evaluate(
                intent(btc_id, "0.5").model_copy(update={"intent_id": IntentId(f"u-{i}")}),
                instrument=instrument, snapshot=snapshot, portfolio=portfolio,
                lock_collateral=False,
            )
            for i in range(3)
        ]
        total = sum(
            (
                d.approved_quantity.value * Decimal(50_000)
                for d in unlocked
                if d.approved_quantity is not None
            ),
            Decimal(0),
        )
        assert total > portfolio.cash


class TestBypassGuard:
    def test_bypass_is_refused_outside_research(self) -> None:
        for environment in (Environment.PAPER, Environment.LIVE):
            with pytest.raises(ValueError, match="only permitted in RESEARCH"):
                RiskEngine(
                    RiskConfig(), TestClock(T0), environment=environment, bypass=True
                )

    def test_bypass_is_allowed_in_research_for_isolated_tests(self) -> None:
        engine = RiskEngine(
            RiskConfig(), TestClock(T0), environment=Environment.RESEARCH, bypass=True
        )
        assert engine.bypass


class TestProtections:
    def test_stoploss_guard_locks_after_repeated_stops(self, btc_id: InstrumentId) -> None:
        clock = TestClock(T0)
        registry = ProtectionRegistry(clock)
        lock = None
        for _ in range(3):
            clock.advance_by(MINUTE)
            lock = registry.record_exit(
                btc_id, CloseType.STOP_LOSS, guard_count=3, window_ns=HOUR, lock_ns=HOUR
            )
        assert lock is not None
        assert "stop-losses" in lock.reason  # actionable, not just "locked until"
        assert registry.find_lock(instrument_id=btc_id) is not None

    def test_locks_expire_on_their_own(self, btc_id: InstrumentId) -> None:
        clock = TestClock(T0)
        registry = ProtectionRegistry(clock)
        for _ in range(3):
            clock.advance_by(MINUTE)
            registry.record_exit(
                btc_id, CloseType.STOP_LOSS, guard_count=3, window_ns=HOUR, lock_ns=HOUR
            )
        clock.advance_by(2 * HOUR)
        assert registry.find_lock(instrument_id=btc_id) is None

    def test_window_is_rolling_so_a_slow_bleed_does_not_lock(
        self, btc_id: InstrumentId
    ) -> None:
        clock = TestClock(T0)
        registry = ProtectionRegistry(clock)
        for _ in range(5):
            clock.advance_by(2 * HOUR)  # spread beyond the 1h window
            lock = registry.record_exit(
                btc_id, CloseType.STOP_LOSS, guard_count=3, window_ns=HOUR, lock_ns=HOUR
            )
            assert lock is None

    def test_non_stoploss_exits_do_not_trigger_the_guard(
        self, btc_id: InstrumentId
    ) -> None:
        registry = ProtectionRegistry(TestClock(T0))
        for _ in range(5):
            assert (
                registry.record_exit(
                    btc_id, CloseType.TAKE_PROFIT, guard_count=3, window_ns=HOUR, lock_ns=HOUR
                )
                is None
            )

    def test_rejection_guard_locks(self, btc_id: InstrumentId) -> None:
        clock = TestClock(T0)
        registry = ProtectionRegistry(clock)
        lock = None
        for _ in range(5):
            clock.advance_by(MINUTE)
            lock = registry.record_rejection(
                btc_id, guard_count=5, window_ns=HOUR, lock_ns=HOUR
            )
        assert lock is not None

    def test_locked_instrument_is_denied_by_the_engine(
        self, engine: RiskEngine, btc_id: InstrumentId, instrument, snapshot, portfolio
    ) -> None:
        engine.protections.lock_instrument(
            btc_id, UnixNanos(int(T0) + HOUR), "test lock"
        )
        decision = engine.evaluate(
            intent(btc_id, "0.1"), instrument=instrument, snapshot=snapshot, portfolio=portfolio
        )
        assert decision.deny_reason is DenyReason.PROTECTION_LOCK


class TestKillSwitch:
    def test_drawdown_triggers_flattening(self) -> None:
        switch = KillSwitch(clock=TestClock(T0))
        switch.evaluate(
            drawdown=Decimal("0.15"),
            daily_loss_pct=Decimal(0),
            max_drawdown_pct=Decimal("0.10"),
            daily_loss_limit_pct=Decimal("0.02"),
        )
        assert switch.state is TradingState.FLATTENING

    def test_reconciliation_mismatch_halts(self) -> None:
        switch = KillSwitch(clock=TestClock(T0))
        switch.evaluate(
            drawdown=Decimal(0),
            daily_loss_pct=Decimal(0),
            max_drawdown_pct=Decimal("0.10"),
            daily_loss_limit_pct=Decimal("0.02"),
            reconciliation_ok=False,
        )
        assert switch.state is TradingState.HALTED

    def test_clock_drift_halts(self) -> None:
        switch = KillSwitch(clock=TestClock(T0))
        switch.evaluate(
            drawdown=Decimal(0),
            daily_loss_pct=Decimal(0),
            max_drawdown_pct=Decimal("0.10"),
            daily_loss_limit_pct=Decimal("0.02"),
            clock_drift_ns=30_000_000_000,
        )
        assert switch.state is TradingState.HALTED

    def test_halt_cannot_be_relaxed_automatically(self) -> None:
        switch = KillSwitch(clock=TestClock(T0))
        switch.halt(TriggerReason.CORRUPTED_STATE, "test")
        switch.reduce(TriggerReason.MANUAL, "attempt to relax")
        switch.flatten(TriggerReason.MANUAL, "attempt to relax")
        assert switch.state is TradingState.HALTED
        assert not switch.try_auto_recover(cooldown_ns=0, conditions_clear=True)

    def test_resume_requires_a_named_authoriser(self) -> None:
        switch = KillSwitch(clock=TestClock(T0))
        switch.halt(TriggerReason.MANUAL, "test")
        with pytest.raises(ValueError, match="named authoriser"):
            switch.resume(authorised_by="   ")

    def test_resume_requires_clean_reconciliation(self) -> None:
        switch = KillSwitch(clock=TestClock(T0))
        switch.halt(TriggerReason.MANUAL, "test")
        assert not switch.resume(authorised_by="ops", reconciliation_ok=False)
        assert switch.state is TradingState.HALTED
        assert switch.resume(authorised_by="ops", reconciliation_ok=True)
        assert switch.state is TradingState.ACTIVE

    def test_reducing_auto_recovers_after_a_cooldown(self) -> None:
        clock = TestClock(T0)
        switch = KillSwitch(clock=clock)
        switch.reduce(TriggerReason.VENUE_UNREACHABLE, "venue down")
        assert not switch.try_auto_recover(cooldown_ns=HOUR, conditions_clear=True)
        clock.advance_by(2 * HOUR)
        assert switch.try_auto_recover(cooldown_ns=HOUR, conditions_clear=True)
        assert switch.state is TradingState.ACTIVE

    def test_transitions_are_recorded_and_published(self) -> None:
        store = InMemoryEventStore()
        switch = KillSwitch(clock=TestClock(T0), bus=MessageBus(store))
        switch.halt(TriggerReason.DRAWDOWN, "test")
        assert len(switch.history) == 1
        assert switch.history[0]["reason"] == "DRAWDOWN"
        assert len(store) == 1


class TestSizing:
    @pytest.fixture
    def ctx(self, instrument, snapshot, portfolio) -> SizingContext:
        return SizingContext(
            instrument=instrument,
            snapshot=snapshot,
            portfolio=portfolio,
            conviction=1.0,
            reference_price=Decimal(50_000),
            volatility=0.02,
            stop_distance=Decimal(1_000),
            win_rate=0.55,
            payoff_ratio=1.5,
        )

    def test_fixed_notional(self, ctx: SizingContext) -> None:
        assert FixedNotional(Decimal(10_000)).size(ctx).value * Decimal(50_000) == Decimal(10_000)

    def test_conviction_scales_size(self, ctx: SizingContext) -> None:
        full = FixedFractional(Decimal("0.1")).size(ctx)
        half = FixedFractional(Decimal("0.1")).size(
            SizingContext(**{**_as_dict(ctx), "conviction": 0.5})
        )
        assert half.value * 2 == full.value

    def test_missing_estimate_returns_zero_rather_than_guessing(
        self, ctx: SizingContext
    ) -> None:
        no_vol = SizingContext(**{**_as_dict(ctx), "volatility": None})
        assert VolatilityTargeted().size(no_vol).is_zero
        no_stop = SizingContext(**{**_as_dict(ctx), "stop_distance": None})
        assert RiskPerTrade().size(no_stop).is_zero

    def test_kelly_declines_a_negative_edge(self, ctx: SizingContext) -> None:
        no_edge = SizingContext(**{**_as_dict(ctx), "win_rate": 0.3, "payoff_ratio": 1.0})
        assert KellyFractional().size(no_edge).is_zero

    def test_kelly_is_hard_capped(self, ctx: SizingContext) -> None:
        # Full Kelly on a mis-estimated edge is ruin; the cap is not optional.
        huge_edge = SizingContext(**{**_as_dict(ctx), "win_rate": 0.99, "payoff_ratio": 10.0})
        sized = KellyFractional(max_fraction=Decimal("0.20")).size(huge_edge)
        assert sized.value * Decimal(50_000) <= ctx.portfolio.equity * Decimal("0.20")

    def test_unaffordable_target_returns_zero(self, ctx: SizingContext) -> None:
        broke = SizingContext(
            **{
                **_as_dict(ctx),
                "portfolio": Portfolio(ts=T0, cash=Decimal(5), peak_equity=Decimal(5)),
            }
        )
        assert FixedNotional(Decimal(10_000)).size(broke).is_zero

    def test_rounds_down_never_up(self, ctx: SizingContext) -> None:
        sized = FixedNotional(Decimal("12345.67")).size(ctx)
        assert sized.value * Decimal(50_000) <= Decimal("12345.67")

    def test_advisory_band_is_asymmetric(self, instrument) -> None:
        # An advisory may reduce freely and increase only within the fence.
        base = Quantity("1", 6)
        low = apply_advisory_band(
            base, 0.0, low=Decimal("0.5"), high=Decimal("1.0"), instrument=instrument
        )
        high = apply_advisory_band(
            base, 1.0, low=Decimal("0.5"), high=Decimal("1.0"), instrument=instrument
        )
        assert low.value == Decimal("0.5")
        assert high.value == Decimal(1)
        assert high.value <= base.value  # never exceeds the deterministic size


def _as_dict(ctx: SizingContext) -> dict:
    return {f: getattr(ctx, f) for f in SizingContext.__slots__}
