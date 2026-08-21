"""Execution: state machine, venue port, simulator, engine, executor, reconciliation."""

from __future__ import annotations

import logging
from decimal import Decimal

import pytest

from core.clock import TestClock
from core.domain import (
    BookLevel,
    ClientOrderId,
    CloseType,
    DecisionId,
    Fill,
    Instrument,
    InstrumentId,
    IntentId,
    Order,
    OrderBook,
    OrderIntent,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    PositionId,
    PositionSide,
    Price,
    Quantity,
    RiskDecision,
    RiskDecisionType,
    StrategyId,
    TradeId,
    VenueId,
)
from core.events import EventType, InMemoryEventStore, MessageBus
from core.state import Cache
from data.market.interfaces import VenueError
from execution.broker.engine import ExecutionEngine
from execution.broker.port import MassStatus, OrderRequest, PositionReport
from execution.exchange.simulated import SimulatedVenue, SimulatedVenueConfig
from execution.orders.executor import BarrierConfig, ExecutorStatus, PositionExecutor
from execution.orders.state_machine import (
    InvalidTransition,
    OrderEvent,
    apply_event,
    apply_fill,
    can_transition,
    next_status,
)
from execution.reconciliation.reconciler import Reconciler
from research.backtesting.costs import FillModelConfig
from tests.conftest import HOUR, T0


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
        min_size=Decimal("0.001"),
        max_size=Decimal(100),
        min_notional=Decimal(10),
        maker_fee=Decimal("0.0005"),
        taker_fee=Decimal("0.001"),
    )


@pytest.fixture
def deep_book(btc_id: InstrumentId) -> OrderBook:
    return OrderBook(
        instrument_id=btc_id,
        ts_event=T0,
        ts_init=T0,
        sequence=1,
        bids=(BookLevel(price=Price("49990", 2), size=Quantity("10", 6)),),
        asks=(BookLevel(price=Price("50010", 2), size=Quantity("10", 6)),),
    )


def make_order(btc_id: InstrumentId, quantity: str = "1", side: OrderSide = OrderSide.BUY) -> Order:
    intent = OrderIntent(
        intent_id=IntentId(f"i-{quantity}-{side.value}"),
        decision_id=DecisionId("d1"),
        strategy_id=StrategyId("s-v1"),
        instrument_id=btc_id,
        side=side,
        quantity=Quantity(quantity, 6),
        ts_created=T0,
    )
    verdict = RiskDecision(
        intent_id=intent.intent_id,
        decision=RiskDecisionType.ALLOW,
        approved_quantity=intent.quantity,
        ts_evaluated=T0,
    )
    return Order.from_approved_intent(intent, verdict)


class TestOrderStateMachine:
    def test_happy_path(self, btc_id: InstrumentId) -> None:
        order = make_order(btc_id)
        assert order.status is OrderStatus.INITIALIZED
        order = apply_event(order, OrderEvent.SUBMITTED, ts=T0).order
        assert order.is_in_flight
        order = apply_event(order, OrderEvent.ACCEPTED, ts=T0).order
        assert order.is_open

    def test_terminal_states_absorb_nothing(self, btc_id: InstrumentId) -> None:
        order = make_order(btc_id)
        order = apply_event(order, OrderEvent.SUBMITTED, ts=T0).order
        order = apply_event(order, OrderEvent.REJECTED, ts=T0).order
        assert order.is_terminal
        for event in OrderEvent:
            with pytest.raises(InvalidTransition):
                apply_event(order, event, ts=T0)

    def test_undefined_transitions_raise_rather_than_overwrite(
        self, btc_id: InstrumentId
    ) -> None:
        # Silently accepting a bad transition is how an order ends up in a state
        # nothing downstream expects.
        order = make_order(btc_id)
        with pytest.raises(InvalidTransition):
            apply_event(order, OrderEvent.FILLED, ts=T0)

    @pytest.mark.parametrize(
        ("status", "event", "expected"),
        [
            # Entries that exist because venues actually do this.
            (OrderStatus.PENDING_CANCEL, OrderEvent.FILLED, OrderStatus.FILLED),
            (OrderStatus.PENDING_CANCEL, OrderEvent.CANCEL_REJECTED, OrderStatus.ACCEPTED),
            (OrderStatus.PENDING_UPDATE, OrderEvent.MODIFY_REJECTED, OrderStatus.ACCEPTED),
            (OrderStatus.PENDING_UPDATE, OrderEvent.SUBMITTED, OrderStatus.PENDING_UPDATE),
            (OrderStatus.ACCEPTED, OrderEvent.ACCEPTED, OrderStatus.ACCEPTED),
            (OrderStatus.SUBMITTED, OrderEvent.SUBMITTED, OrderStatus.SUBMITTED),
            (OrderStatus.ACCEPTED, OrderEvent.REJECTED, OrderStatus.REJECTED),
        ],
    )
    def test_real_world_venue_behaviour_is_modelled(
        self, status: OrderStatus, event: OrderEvent, expected: OrderStatus
    ) -> None:
        assert next_status(status, event) is expected

    def test_partial_then_full_fill_computes_vwap(self, btc_id: InstrumentId) -> None:
        order = make_order(btc_id)
        order = apply_event(order, OrderEvent.SUBMITTED, ts=T0).order
        order = apply_event(order, OrderEvent.ACCEPTED, ts=T0).order

        first = Fill(
            trade_id=TradeId("t1"),
            client_order_id=order.client_order_id,
            instrument_id=btc_id,
            side=OrderSide.BUY,
            quantity=Quantity("0.4", 6),
            price=Price("50000", 2),
            ts_event=T0,
        )
        order = apply_fill(order, first).order
        assert order.status is OrderStatus.PARTIALLY_FILLED

        second = first.model_copy(
            update={
                "trade_id": TradeId("t2"),
                "quantity": Quantity("0.6", 6),
                "price": Price("50100", 2),
            }
        )
        order = apply_fill(order, second).order
        assert order.status is OrderStatus.FILLED
        assert order.avg_fill_price == Price("50060", 2)  # 0.4*50000 + 0.6*50100
        assert order.remaining_quantity.is_zero

    def test_overfill_is_rejected(self, btc_id: InstrumentId) -> None:
        # A venue reporting more filled than ordered means a duplicate we failed to
        # deduplicate, or a mis-mapped order. Both are worse than a loud failure.
        order = apply_event(make_order(btc_id), OrderEvent.SUBMITTED, ts=T0).order
        too_big = Fill(
            trade_id=TradeId("t1"),
            client_order_id=order.client_order_id,
            instrument_id=btc_id,
            side=OrderSide.BUY,
            quantity=Quantity("5", 6),
            price=Price("50000", 2),
            ts_event=T0,
        )
        with pytest.raises(ValueError, match="exceed order quantity"):
            apply_fill(order, too_big)

    def test_fill_for_a_different_order_is_rejected(self, btc_id: InstrumentId) -> None:
        order = apply_event(make_order(btc_id), OrderEvent.SUBMITTED, ts=T0).order
        foreign = Fill(
            trade_id=TradeId("t1"),
            client_order_id=ClientOrderId("someone-else"),
            instrument_id=btc_id,
            side=OrderSide.BUY,
            quantity=Quantity("0.1", 6),
            price=Price("50000", 2),
            ts_event=T0,
        )
        with pytest.raises(ValueError, match="applied to order"):
            apply_fill(order, foreign)

    def test_can_transition_matches_next_status(self) -> None:
        for status in OrderStatus:
            for event in OrderEvent:
                if can_transition(status, event) and not status.is_terminal:
                    assert next_status(status, event) in OrderStatus


class TestSimulatedVenue:
    @pytest.fixture
    def venue(self, instrument: Instrument, deep_book: OrderBook) -> SimulatedVenue:
        clock = TestClock(T0)
        venue = SimulatedVenue(
            "binance",
            clock,
            config=SimulatedVenueConfig(
                fill_model=FillModelConfig(max_book_participation=Decimal(1))
            ),
            instruments={instrument.instrument_id: instrument},
        )
        venue.update_book(deep_book)
        return venue

    async def test_market_order_fills_against_real_depth(
        self, venue: SimulatedVenue, btc_id: InstrumentId
    ) -> None:
        ack = await venue.submit_order(
            OrderRequest(ClientOrderId("c1"), btc_id, "BUY", OrderType.MARKET, Quantity("1", 6))
        )
        assert ack.accepted
        fills = await venue.fetch_fills()
        assert len(fills) == 1
        assert fills[0].price == Price("50010", 2)  # crossed the spread
        assert fills[0].fee > 0

    async def test_duplicate_client_order_id_is_idempotent(
        self, venue: SimulatedVenue, btc_id: InstrumentId
    ) -> None:
        """A repeat submission is the same order, exactly as a venue treats it."""
        request = OrderRequest(
            ClientOrderId("c1"), btc_id, "BUY", OrderType.MARKET, Quantity("1", 6)
        )
        first = await venue.submit_order(request)
        second = await venue.submit_order(request)
        assert second.accepted
        assert second.venue_order_id == first.venue_order_id
        assert len(await venue.fetch_fills()) == 1  # not two positions

    @pytest.mark.parametrize(
        ("quantity", "fragment"),
        [
            ("0.0001", "min size"),
            ("500", "max size"),
            ("0.0011115", "precision"),
        ],
    )
    async def test_venue_side_validation(
        self, venue: SimulatedVenue, btc_id: InstrumentId, quantity: str, fragment: str
    ) -> None:
        ack = await venue.submit_order(
            OrderRequest(
                ClientOrderId(f"c-{quantity}"), btc_id, "BUY", OrderType.MARKET,
                Quantity(quantity, 7),
            )
        )
        assert not ack.accepted
        assert fragment in ack.reason

    async def test_outage_raises_unknown_outcome(
        self, venue: SimulatedVenue, btc_id: InstrumentId
    ) -> None:
        venue.inject_outage(HOUR)
        with pytest.raises(VenueError) as excinfo:
            await venue.submit_order(
                OrderRequest(
                    ClientOrderId("c1"), btc_id, "BUY", OrderType.MARKET, Quantity("1", 6)
                )
            )
        assert excinfo.value.is_unknown_outcome

    async def test_cancelling_a_filled_order_is_refused(
        self, venue: SimulatedVenue, btc_id: InstrumentId
    ) -> None:
        # A real race: the order filled before the cancel landed.
        await venue.submit_order(
            OrderRequest(ClientOrderId("c1"), btc_id, "BUY", OrderType.MARKET, Quantity("1", 6))
        )
        ack = await venue.cancel_order(ClientOrderId("c1"))
        assert not ack.accepted
        assert "FILLED" in ack.reason

    async def test_resting_limit_does_not_fill_when_uncrossed(
        self, venue: SimulatedVenue, btc_id: InstrumentId
    ) -> None:
        ack = await venue.submit_order(
            OrderRequest(
                ClientOrderId("c1"), btc_id, "BUY", OrderType.LIMIT, Quantity("1", 6),
                limit_price=Price("40000", 2),
            )
        )
        assert ack.accepted
        assert await venue.fetch_fills() == ()

    async def test_position_and_balance_track_fills(
        self, venue: SimulatedVenue, btc_id: InstrumentId
    ) -> None:
        await venue.submit_order(
            OrderRequest(ClientOrderId("c1"), btc_id, "BUY", OrderType.MARKET, Quantity("1", 6))
        )
        positions = await venue.fetch_positions()
        assert len(positions) == 1
        assert positions[0].signed_quantity == Decimal(1)
        # Round trip back to flat.
        await venue.submit_order(
            OrderRequest(ClientOrderId("c2"), btc_id, "SELL", OrderType.MARKET, Quantity("1", 6))
        )
        assert await venue.fetch_positions() == ()
        account = await venue.fetch_account()
        # Crossed the spread twice and paid two fees; the balance must reflect it.
        assert account.total_equity < Decimal(100_000)

    async def test_mass_status_declares_complete_history(
        self, venue: SimulatedVenue
    ) -> None:
        # The simulator controls both sides, so its history is always complete.
        assert (await venue.mass_status()).can_prove_economics


class TestExecutionEngine:
    @pytest.fixture
    def wired(self, instrument: Instrument, deep_book: OrderBook, btc_id: InstrumentId):
        clock = TestClock(T0)
        cache = Cache()
        cache.add_instrument(instrument)
        cache.set_cash(Decimal(100_000))
        store = InMemoryEventStore()
        bus = MessageBus(store)
        venue = SimulatedVenue(
            "binance",
            clock,
            config=SimulatedVenueConfig(
                fill_model=FillModelConfig(max_book_participation=Decimal(1))
            ),
            instruments={btc_id: instrument},
        )
        venue.update_book(deep_book)
        engine = ExecutionEngine(venue, cache, clock, bus=bus)
        return engine, venue, cache, store, clock

    @staticmethod
    def _approved(btc_id: InstrumentId, quantity: str, side: OrderSide, tag: str = ""):
        intent = OrderIntent(
            intent_id=IntentId(f"i-{tag or quantity}-{side.value}"),
            decision_id=DecisionId("d1"),
            strategy_id=StrategyId("s-v1"),
            instrument_id=btc_id,
            side=side,
            quantity=Quantity(quantity, 6),
            ts_created=T0,
        )
        verdict = RiskDecision(
            intent_id=intent.intent_id,
            decision=RiskDecisionType.ALLOW,
            approved_quantity=intent.quantity,
            ts_evaluated=T0,
        )
        return intent, verdict

    async def test_submit_and_fill_updates_position(self, wired, btc_id) -> None:
        engine, venue, cache, _, _ = wired
        intent, verdict = self._approved(btc_id, "1", OrderSide.BUY)
        order = await engine.submit(intent, verdict)
        assert order.status is OrderStatus.ACCEPTED

        for fill in await venue.fetch_fills():
            engine.on_fill(fill)
        position = cache.open_positions()[0]
        assert position.side is PositionSide.LONG
        assert position.quantity == Quantity("1", 6)

    async def test_duplicate_fills_do_not_double_the_position(self, wired, btc_id) -> None:
        engine, venue, cache, _, _ = wired
        intent, verdict = self._approved(btc_id, "1", OrderSide.BUY)
        await engine.submit(intent, verdict)
        fills = await venue.fetch_fills()
        for _ in range(5):
            for fill in fills:
                engine.on_fill(fill)
        assert len(cache.open_positions()) == 1
        assert cache.open_positions()[0].quantity == Quantity("1", 6)

    async def test_round_trip_realises_pnl_and_closes(self, wired, btc_id) -> None:
        engine, venue, cache, _, _ = wired
        buy, buy_verdict = self._approved(btc_id, "1", OrderSide.BUY, "buy")
        await engine.submit(buy, buy_verdict)
        for fill in await venue.fetch_fills():
            engine.on_fill(fill)

        sell, sell_verdict = self._approved(btc_id, "1", OrderSide.SELL, "sell")
        await engine.submit(sell, sell_verdict)
        for fill in await venue.fetch_fills():
            engine.on_fill(fill)

        assert cache.open_positions() == ()
        assert len(engine.closed_trades) == 1
        trade = engine.closed_trades[0]
        # Bought the ask, sold the bid, paid two fees: this must be a loss.
        assert trade.net_pnl < 0

    async def test_unknown_outcome_leaves_the_order_in_flight(
        self, wired, btc_id, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A blind retry here is how one intended position becomes two."""
        engine, venue, _cache, _, _ = wired
        venue.inject_outage(HOUR)
        intent, verdict = self._approved(btc_id, "1", OrderSide.BUY)
        with caplog.at_level(logging.WARNING):
            order = await engine.submit(intent, verdict)
        assert order.is_in_flight
        assert engine.stats.unknown_outcome == 1
        assert engine.stats.rejected == 0  # NOT resolved by guessing

    async def test_venue_rejection_is_terminal_and_not_retried(self, wired, btc_id) -> None:
        engine, _venue, _cache, _, _ = wired
        # Positive at the venue's size precision, but below its minimum size.
        intent, verdict = self._approved(btc_id, "0.0001", OrderSide.BUY)
        order = await engine.submit(intent, verdict)
        assert order.status is OrderStatus.REJECTED
        assert engine.stats.rejected == 1

    async def test_events_carry_the_correlation_chain(self, wired, btc_id) -> None:
        engine, venue, _cache, store, _ = wired
        intent, verdict = self._approved(btc_id, "1", OrderSide.BUY)
        await engine.submit(intent, verdict)
        for fill in await venue.fetch_fills():
            engine.on_fill(fill)
        correlations = {e.correlation_id for e in store.events}
        assert correlations == {str(intent.decision_id)}

    async def test_fill_events_are_deduplicated_in_the_store(self, wired, btc_id) -> None:
        engine, venue, _cache, store, _ = wired
        intent, verdict = self._approved(btc_id, "1", OrderSide.BUY)
        await engine.submit(intent, verdict)
        fills = await venue.fetch_fills()
        for _ in range(3):
            for fill in fills:
                engine.on_fill(fill)
        fill_events = [e for e in store.events if e.event_type is EventType.FULL_FILL]
        assert len(fill_events) == 1


class TestPositionExecutor:
    def _executor(self, instrument: Instrument, clock: TestClock, **kw) -> PositionExecutor:
        defaults = {
            "executor_id": "e1",
            "instrument": instrument,
            "strategy_id": StrategyId("s-v1"),
            "side": PositionSide.LONG,
            "entry_price": Price("50000", 2),
            "quantity": Quantity("1", 6),
            "ts_opened": T0,
            "clock": clock,
        }
        defaults.update(kw)
        return PositionExecutor(**defaults)  # type: ignore[arg-type]

    def test_stop_loss_fires(self, instrument: Instrument) -> None:
        executor = self._executor(
            instrument, TestClock(T0), barriers=BarrierConfig(stop_loss_pct=Decimal("0.02"))
        )
        assert executor.on_tick(Decimal(49_500)) is None
        assert executor.on_tick(Decimal(48_900)) is CloseType.STOP_LOSS
        assert executor.status is ExecutorStatus.SHUTTING_DOWN

    def test_take_profit_fires(self, instrument: Instrument) -> None:
        executor = self._executor(
            instrument, TestClock(T0), barriers=BarrierConfig(take_profit_pct=Decimal("0.05"))
        )
        assert executor.on_tick(Decimal(53_000)) is CloseType.TAKE_PROFIT

    def test_stop_loss_has_priority_over_take_profit(self, instrument: Instrument) -> None:
        # Only one barrier may fire per tick, or the executor issues two exits.
        executor = self._executor(
            instrument,
            TestClock(T0),
            barriers=BarrierConfig(
                stop_loss_pct=Decimal("0.01"), take_profit_pct=Decimal("0.01")
            ),
        )
        assert executor.on_tick(Decimal(48_000)) is CloseType.STOP_LOSS

    def test_only_one_barrier_fires_per_tick(self, instrument: Instrument) -> None:
        executor = self._executor(
            instrument, TestClock(T0), barriers=BarrierConfig(stop_loss_pct=Decimal("0.02"))
        )
        assert executor.on_tick(Decimal(40_000)) is CloseType.STOP_LOSS
        assert executor.on_tick(Decimal(30_000)) is None  # already shutting down

    def test_trailing_stop_arms_only_in_profit(self, instrument: Instrument) -> None:
        executor = self._executor(
            instrument,
            TestClock(T0),
            barriers=BarrierConfig(
                trailing_stop_pct=Decimal("0.03"), trailing_activation_pct=Decimal("0.02")
            ),
        )
        executor.on_tick(Decimal(50_500))  # +1%: below activation
        assert not executor._trailing_armed
        executor.on_tick(Decimal(51_500))  # +3%: arms
        assert executor._trailing_armed
        assert executor.on_tick(Decimal(49_700)) is CloseType.TRAILING_STOP

    def test_short_position_barriers_invert(self, instrument: Instrument) -> None:
        executor = self._executor(
            instrument,
            TestClock(T0),
            side=PositionSide.SHORT,
            barriers=BarrierConfig(stop_loss_pct=Decimal("0.02")),
        )
        assert executor.on_tick(Decimal(49_000)) is None  # profit for a short
        assert executor.on_tick(Decimal(51_500)) is CloseType.STOP_LOSS

    def test_time_limit_uses_the_injected_clock(self, instrument: Instrument) -> None:
        clock = TestClock(T0)
        executor = self._executor(
            instrument, clock, barriers=BarrierConfig(time_limit_ns=HOUR)
        )
        assert executor.on_tick(Decimal(50_000)) is None
        clock.advance_by(2 * HOUR)
        assert executor.on_tick(Decimal(50_000)) is CloseType.TIME_LIMIT

    def test_dust_position_suppresses_price_barriers(self, instrument: Instrument) -> None:
        # A residual below the venue minimum cannot be exited; attempting it
        # produces an infinite loop of rejected orders.
        executor = self._executor(
            instrument,
            TestClock(T0),
            quantity=Quantity("0.0000001", 6),
            barriers=BarrierConfig(stop_loss_pct=Decimal("0.01")),
        )
        assert not executor.can_be_exited
        assert executor.on_tick(Decimal(1)) is None

    def test_retries_are_bounded(self, instrument: Instrument) -> None:
        executor = self._executor(instrument, TestClock(T0), max_retries=3)
        for _ in range(3):
            assert executor.record_exit_attempt()
        assert not executor.record_exit_attempt()
        assert executor.status is ExecutorStatus.TERMINATED
        assert executor.close_type is CloseType.FAILED

    def test_forced_stop_preserves_exposure_and_marks_the_abnormal_end(
        self, instrument: Instrument
    ) -> None:
        # Both must be true: exposure survives, and the abnormal end stays visible.
        executor = self._executor(instrument, TestClock(T0))
        held = executor.force_stop_with_position_hold()
        assert held["close_type"] == CloseType.POSITION_HOLD.value
        assert Decimal(held["held_quantity"]) == Decimal(1)
        assert executor.status is ExecutorStatus.TERMINATED

    def test_forced_stop_with_nothing_executed_is_failed(
        self, instrument: Instrument
    ) -> None:
        executor = self._executor(instrument, TestClock(T0), quantity=Quantity("0", 6))
        assert executor.force_stop_with_position_hold()["close_type"] == CloseType.FAILED.value

    def test_barrier_config_validates(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            BarrierConfig(stop_loss_pct=Decimal(0))
        with pytest.raises(ValueError, match="time_limit_ns"):
            BarrierConfig(time_limit_ns=-1)


class TestReconciliation:
    def test_adopts_an_unknown_venue_position(self, btc_id: InstrumentId) -> None:
        cache = Cache()
        reconciler = Reconciler(cache, TestClock(T0))
        status = MassStatus(
            venue=VenueId("binance"),
            ts=T0,
            positions=(PositionReport(btc_id, Decimal("1.5"), Price("50000", 2), T0),),
        )
        report = reconciler.reconcile(status)
        assert report.positions_adopted == 1
        position = cache.open_positions()[0]
        assert position.economics_proven
        assert position.unrealized_pnl(Price("51000", 2)) == Decimal(1500)

    def test_bounded_history_does_not_fabricate_economics(
        self, btc_id: InstrumentId
    ) -> None:
        """We know the size; we do not know the cost basis, so we say so."""
        cache = Cache()
        reconciler = Reconciler(cache, TestClock(T0))
        status = MassStatus(
            venue=VenueId("binance"),
            ts=T0,
            positions=(PositionReport(btc_id, Decimal("1.5"), None, T0),),
            lookback_start=T0,
            reports_complete=False,
        )
        report = reconciler.reconcile(status)
        position = cache.open_positions()[0]
        assert not position.economics_proven
        assert position.unrealized_pnl(Price("51000", 2)) == Decimal(0)
        assert str(btc_id) in report.economics_unproven

    def test_position_mismatch_is_reported_and_blocks_trading(
        self, btc_id: InstrumentId
    ) -> None:
        cache = Cache()
        cache.upsert_position(
            Position(
                position_id=PositionId("p1"),
                instrument_id=btc_id,
                strategy_id=StrategyId("s-v1"),
                side=PositionSide.LONG,
                quantity=Quantity("5", 6),
                avg_entry_price=Price("50000", 2),
                ts_opened=T0,
                ts_last_update=T0,
            )
        )
        reconciler = Reconciler(cache, TestClock(T0))
        status = MassStatus(
            venue=VenueId("binance"),
            ts=T0,
            positions=(PositionReport(btc_id, Decimal(1), Price("50000", 2), T0),),
        )
        report = reconciler.reconcile(status)
        assert not report.is_clean
        assert report.mismatches[0]["kind"] == "position_mismatch"

    def test_matching_positions_are_clean(self, btc_id: InstrumentId) -> None:
        cache = Cache()
        cache.upsert_position(
            Position(
                position_id=PositionId("p1"),
                instrument_id=btc_id,
                strategy_id=StrategyId("s-v1"),
                side=PositionSide.LONG,
                quantity=Quantity("1", 6),
                avg_entry_price=Price("50000", 2),
                ts_opened=T0,
                ts_last_update=T0,
            )
        )
        reconciler = Reconciler(cache, TestClock(T0))
        status = MassStatus(
            venue=VenueId("binance"),
            ts=T0,
            positions=(PositionReport(btc_id, Decimal(1), Price("50000", 2), T0),),
        )
        assert reconciler.reconcile(status).is_clean

    def test_duplicate_fills_across_reconciliations_are_idempotent(
        self, btc_id: InstrumentId
    ) -> None:
        cache = Cache()
        reconciler = Reconciler(cache, TestClock(T0))
        fill = Fill(
            trade_id=TradeId("venue-1"),
            client_order_id=ClientOrderId("c1"),
            instrument_id=btc_id,
            side=OrderSide.BUY,
            quantity=Quantity("1", 6),
            price=Price("50000", 2),
            ts_event=T0,
        )
        status = MassStatus(venue=VenueId("binance"), ts=T0, fills=(fill,))
        first = reconciler.reconcile(status)
        second = reconciler.reconcile(status)
        assert first.fills_applied == 1
        assert second.fills_applied == 0
        assert second.fills_duplicate == 1

    def test_inflight_submitted_resolves_to_rejected_after_retries(
        self, btc_id: InstrumentId
    ) -> None:
        """No acceptance before the retry limit means the order never existed."""
        clock = TestClock(T0)
        cache = Cache()
        order = apply_event(make_order(btc_id), OrderEvent.SUBMITTED, ts=T0).order
        cache.add_order(order)
        reconciler = Reconciler(
            cache, clock, inflight_timeout_ns=HOUR, inflight_retries=2
        )
        clock.advance_by(2 * HOUR)
        assert reconciler.resolve_inflight() == []  # first attempt
        assert len(reconciler.resolve_inflight()) == 1
        assert cache.order(order.client_order_id).status is OrderStatus.REJECTED

    def test_pending_cancel_is_left_unresolved(self, btc_id: InstrumentId) -> None:
        """A missing report does not prove a cancel outcome; the order may have filled."""
        from execution.reconciliation.reconciler import ReconciliationReport

        clock = TestClock(T0)
        cache = Cache()
        order = apply_event(make_order(btc_id), OrderEvent.SUBMITTED, ts=T0).order
        order = apply_event(order, OrderEvent.PENDING_CANCEL, ts=T0).order
        cache.add_order(order)
        reconciler = Reconciler(cache, clock, inflight_timeout_ns=HOUR, inflight_retries=1)
        clock.advance_by(2 * HOUR)
        report = ReconciliationReport()
        reconciler.resolve_inflight(report)
        assert cache.order(order.client_order_id).status is OrderStatus.PENDING_CANCEL
        assert report.unresolved
