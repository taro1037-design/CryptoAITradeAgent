"""Domain model invariants."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from core.domain import (
    AdvisoryId,
    AdvisoryPacket,
    AdvisoryView,
    BookLevel,
    ClientOrderId,
    DataQuality,
    DecisionId,
    DenyReason,
    Instrument,
    InstrumentId,
    InstrumentKind,
    IntentId,
    ModelId,
    ModelVersion,
    Order,
    OrderBook,
    OrderIntent,
    OrderSide,
    OrderType,
    Portfolio,
    Position,
    PositionId,
    PositionSide,
    Prediction,
    Price,
    Quantity,
    RiskDecision,
    RiskDecisionType,
    Signal,
    SignalDirection,
    StrategyId,
    UnixNanos,
    VenueId,
)
from tests.conftest import DAY, HOUR, make_candle


class TestInstrument:
    def test_rounds_size_down_never_up(self, btc: Instrument) -> None:
        # Rounding up can turn an affordable order unaffordable and can push a
        # position past a limit checked before rounding (ADR-018).
        assert str(btc.round_quantity_down("1.99999")) == "1.9999"
        assert str(btc.round_quantity_down("0.00005")) == "0.0000"

    def test_linear_notional(self, btc: Instrument) -> None:
        assert btc.notional(Quantity("2", 4), Price("50000", 2)) == Decimal(100_000)

    def test_inverse_notional_uses_reciprocal(self, btc_id: InstrumentId) -> None:
        inv = Instrument(
            instrument_id=btc_id,
            venue=VenueId("binance"),
            symbol="BTC/USD",
            base="BTC",
            quote="USD",
            kind=InstrumentKind.FUTURE,
            is_inverse=True,
            contract_size=Decimal(100),
        )
        assert inv.notional(Quantity(1), Price("50000", 2)) == Decimal(100) / Decimal(50000)

    def test_point_in_time_listing_window(self, btc_id: InstrumentId) -> None:
        inst = Instrument(
            instrument_id=btc_id,
            venue=VenueId("binance"),
            symbol="X/USDT",
            base="X",
            quote="USDT",
            listed_at=UnixNanos.from_iso("2022-01-01T00:00:00+00:00"),
            delisted_at=UnixNanos.from_iso("2023-01-01T00:00:00+00:00"),
        )
        assert not inst.was_live_at(UnixNanos.from_iso("2021-06-01T00:00:00+00:00"))
        assert inst.was_live_at(UnixNanos.from_iso("2022-06-01T00:00:00+00:00"))
        assert not inst.was_live_at(UnixNanos.from_iso("2024-01-01T00:00:00+00:00"))

    def test_venue_mismatch_rejected(self, btc_id: InstrumentId) -> None:
        with pytest.raises(ValidationError, match="venue"):
            Instrument(
                instrument_id=btc_id,
                venue=VenueId("kraken"),
                symbol="BTC/USDT",
                base="BTC",
                quote="USDT",
            )

    def test_perpetual_must_declare_funding_interval(self, btc_id: InstrumentId) -> None:
        with pytest.raises(ValidationError, match="funding_interval"):
            Instrument(
                instrument_id=btc_id,
                venue=VenueId("binance"),
                symbol="BTC/USDT",
                base="BTC",
                quote="USDT",
                kind=InstrumentKind.PERPETUAL,
            )


class TestCandle:
    def test_available_at_close_not_open(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        # A forming bar treated as closed is lookahead of the most direct kind.
        c = make_candle(btc_id, t0)
        assert c.is_available_at == c.ts_close
        assert int(c.is_available_at) > int(c.ts_open)

    def test_rejects_high_below_low(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="high"):
            make_candle(btc_id, t0, h="100", low="200", o="150", c="150")

    def test_rejects_close_outside_range(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="close"):
            make_candle(btc_id, t0, o="100", h="110", low="90", c="200")


class TestOrderBook:
    def test_mid_and_spread(self, book: OrderBook) -> None:
        assert book.mid == Decimal(50_000)
        assert book.spread == Decimal(10)
        assert book.spread_bps == Decimal(2)

    def test_walk_returns_depth_weighted_cost(self, book: OrderBook) -> None:
        filled, notional = book.walk(OrderSide.BUY, Decimal(3))
        assert filled == Decimal(3)
        # 2 @ 50005 + 1 @ 50010
        assert notional == Decimal(2) * Decimal(50005) + Decimal(50010)
        assert notional / filled > Decimal(50005)  # slippage is real

    def test_walk_caps_at_available_depth(self, book: OrderBook) -> None:
        filled, _ = book.walk(OrderSide.BUY, Decimal(1000))
        assert filled == Decimal(17)  # 2 + 5 + 10, not 1000

    def test_rejects_crossed_book_unless_marked_suspect(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        crossed = {
            "instrument_id": btc_id,
            "ts_event": t0,
            "ts_init": t0,
            "bids": (BookLevel(price=Price("101", 2), size=Quantity(1)),),
            "asks": (BookLevel(price=Price("99", 2), size=Quantity(1)),),
        }
        with pytest.raises(ValidationError, match="crossed"):
            OrderBook(**crossed)
        assert OrderBook(**crossed, quality=DataQuality.SUSPECT).mid == Decimal(100)

    def test_rejects_misordered_levels(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="descending"):
            OrderBook(
                instrument_id=btc_id,
                ts_event=t0,
                ts_init=t0,
                bids=(
                    BookLevel(price=Price("99", 2), size=Quantity(1)),
                    BookLevel(price=Price("100", 2), size=Quantity(1)),
                ),
            )


class TestTimestampedRecord:
    def test_rejects_receipt_before_event_unless_flagged(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        earlier = UnixNanos(int(t0) - HOUR)
        with pytest.raises(ValidationError, match="precedes"):
            OrderBook(instrument_id=btc_id, ts_event=t0, ts_init=earlier)
        OrderBook(
            instrument_id=btc_id, ts_event=t0, ts_init=earlier, quality=DataQuality.SUSPECT
        )


class TestSignal:
    def test_availability_cannot_precede_event(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        with pytest.raises(ValidationError, match="ts_available"):
            Signal(
                signal_id="s1",
                instrument_id=btc_id,
                strategy_id=StrategyId("s-v1"),
                direction=SignalDirection.LONG,
                strength=0.5,
                ts_event=t0,
                ts_available=UnixNanos(int(t0) - 1),
            )


class TestPrediction:
    def test_requires_full_provenance(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        # Design principle 8 enforced by the type, not by a logging convention.
        required = {"model_id", "model_version", "ts_event", "ts_inference", "input_hash"}
        assert required <= set(Prediction.model_fields)
        for field in required:
            assert Prediction.model_fields[field].is_required()

    def test_inference_cannot_predate_input(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="ts_inference"):
            Prediction(
                prediction_id="p1",
                model_id=ModelId("m"),
                model_version="v1",
                instrument_id=btc_id,
                ts_event=t0,
                ts_inference=UnixNanos(int(t0) - 1),
                input_hash="h",
                value=0.1,
                confidence=0.5,
                horizon_ns=HOUR,
            )

    def test_make_derives_stable_id(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        model = ModelVersion(
            model_id=ModelId("m"),
            version="v1",
            model_type="linear",
            training_start=UnixNanos(int(t0) - DAY),
            training_end=t0,
            feature_set_id="fs",
            feature_schema_hash="abc",
            created_at=t0,
        )
        kwargs = {
            "model": model,
            "instrument_id": btc_id,
            "ts_event": t0,
            "ts_inference": t0,
            "input_hash": "h1",
            "value": 0.1,
            "confidence": 0.5,
            "horizon_ns": HOUR,
        }
        assert Prediction.make(**kwargs).prediction_id == Prediction.make(**kwargs).prediction_id


class TestRiskDecisionInvariants:
    def test_deny_requires_reason(self, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="deny_reason"):
            RiskDecision(
                intent_id=IntentId("i"), decision=RiskDecisionType.DENY, ts_evaluated=t0
            )

    def test_deny_must_not_approve_quantity(self, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="approved_quantity"):
            RiskDecision(
                intent_id=IntentId("i"),
                decision=RiskDecisionType.DENY,
                deny_reason=DenyReason.KILL_SWITCH,
                approved_quantity=Quantity(1),
                ts_evaluated=t0,
            )

    def test_allow_must_carry_nonzero_quantity(self, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="approved_quantity"):
            RiskDecision(
                intent_id=IntentId("i"), decision=RiskDecisionType.ALLOW, ts_evaluated=t0
            )
        with pytest.raises(ValidationError, match="zero"):
            RiskDecision(
                intent_id=IntentId("i"),
                decision=RiskDecisionType.ALLOW,
                approved_quantity=Quantity(0),
                ts_evaluated=t0,
            )


def _intent(btc_id: InstrumentId, t0: UnixNanos, **kw: object) -> OrderIntent:
    base: dict[str, object] = {
        "intent_id": IntentId("i1"),
        "decision_id": DecisionId("d1"),
        "strategy_id": StrategyId("s-v1"),
        "instrument_id": btc_id,
        "side": OrderSide.BUY,
        "quantity": Quantity("1", 4),
        "ts_created": t0,
    }
    base.update(kw)
    return OrderIntent(**base)  # type: ignore[arg-type]


class TestOrderIntent:
    def test_limit_requires_price(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="limit_price"):
            _intent(btc_id, t0, order_type=OrderType.LIMIT)

    def test_market_must_not_carry_limit_price(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        with pytest.raises(ValidationError, match="MARKET"):
            _intent(btc_id, t0, order_type=OrderType.MARKET, limit_price=Price("1", 2))

    def test_stop_requires_trigger(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="trigger_price"):
            _intent(btc_id, t0, order_type=OrderType.STOP)

    def test_zero_quantity_rejected(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="positive"):
            _intent(btc_id, t0, quantity=Quantity(0))


class TestOrderConstruction:
    """The type-level enforcement of design principle 5."""

    def test_approved_intent_produces_order(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        intent = _intent(btc_id, t0)
        verdict = RiskDecision(
            intent_id=intent.intent_id,
            decision=RiskDecisionType.ALLOW,
            approved_quantity=Quantity("1", 4),
            ts_evaluated=t0,
        )
        order = Order.from_approved_intent(intent, verdict)
        assert order.quantity == Quantity("1", 4)
        assert order.status.name == "INITIALIZED"

    def test_reduced_approval_shrinks_the_order(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        intent = _intent(btc_id, t0, quantity=Quantity("10", 4))
        verdict = RiskDecision(
            intent_id=intent.intent_id,
            decision=RiskDecisionType.ALLOW_REDUCED,
            approved_quantity=Quantity("3", 4),
            ts_evaluated=t0,
        )
        assert Order.from_approved_intent(intent, verdict).quantity == Quantity("3", 4)

    def test_denied_intent_cannot_become_an_order(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        intent = _intent(btc_id, t0)
        verdict = RiskDecision(
            intent_id=intent.intent_id,
            decision=RiskDecisionType.DENY,
            deny_reason=DenyReason.DRAWDOWN_LIMIT,
            ts_evaluated=t0,
        )
        with pytest.raises(ValueError, match="denied intent"):
            Order.from_approved_intent(intent, verdict)

    def test_verdict_for_another_intent_is_not_transferable(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        # Otherwise one approval could authorise an unbounded number of orders.
        intent = _intent(btc_id, t0)
        foreign = RiskDecision(
            intent_id=IntentId("someone-else"),
            decision=RiskDecisionType.ALLOW,
            approved_quantity=Quantity("999", 4),
            ts_evaluated=t0,
        )
        with pytest.raises(ValueError, match="not transferable"):
            Order.from_approved_intent(intent, foreign)

    def test_filled_beyond_quantity_rejected(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        with pytest.raises(ValidationError, match="exceeds"):
            Order(
                client_order_id=ClientOrderId("c1"),
                intent_id=IntentId("i1"),
                strategy_id=StrategyId("s-v1"),
                instrument_id=btc_id,
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=Quantity(1),
                filled_quantity=Quantity(2),
                ts_created=t0,
                ts_last_event=t0,
            )


class TestPosition:
    def _pos(self, btc_id: InstrumentId, t0: UnixNanos, **kw: object) -> Position:
        base: dict[str, object] = {
            "position_id": PositionId("p1"),
            "instrument_id": btc_id,
            "strategy_id": StrategyId("s-v1"),
            "side": PositionSide.LONG,
            "quantity": Quantity("2", 4),
            "avg_entry_price": Price("50000", 2),
            "ts_opened": t0,
            "ts_last_update": t0,
        }
        base.update(kw)
        return Position(**base)  # type: ignore[arg-type]

    def test_long_unrealized_pnl(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        pos = self._pos(btc_id, t0)
        assert pos.unrealized_pnl(Price("51000", 2)) == Decimal(2000)

    def test_short_unrealized_pnl_has_opposite_sign(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        pos = self._pos(btc_id, t0, side=PositionSide.SHORT)
        assert pos.unrealized_pnl(Price("51000", 2)) == Decimal(-2000)

    def test_unprovable_economics_yield_zero_pnl(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        # Evidence-gated economics: a position recovered from bounded venue history
        # has a known size but an unknown cost basis. We decline to invent PnL.
        pos = self._pos(btc_id, t0, economics_proven=False)
        assert pos.unrealized_pnl(Price("51000", 2)) == Decimal(0)


class TestPortfolio:
    def test_equity_exposure_and_drawdown(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        # A coherent portfolio: started with 200,000, bought 2 BTC at 50,000, so
        # cash is debited the full 100,000 cost basis. Equity must add the
        # position's market value back, not merely its unrealized PnL.
        pos = Position(
            position_id=PositionId("p1"),
            instrument_id=btc_id,
            strategy_id=StrategyId("s-v1"),
            side=PositionSide.LONG,
            quantity=Quantity("2", 4),
            avg_entry_price=Price("50000", 2),
            ts_opened=t0,
            ts_last_update=t0,
        )
        pf = Portfolio(
            ts=t0,
            cash=Decimal(100_000),
            positions=(pos,),
            marks={btc_id: Decimal(51_000)},
            peak_equity=Decimal(210_000),
        )
        assert pf.unrealized_pnl == Decimal(2000)
        assert pf.position_value == Decimal(102_000)
        assert pf.equity == Decimal(202_000)  # 100,000 cash + 102,000 marked
        assert pf.gross_exposure == Decimal(102_000)
        assert pf.net_exposure == Decimal(102_000)
        assert pf.drawdown == Decimal(8000) / Decimal(210_000)

    def test_equity_matches_first_principles_for_a_round_trip(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        """Start 100k, buy 1 BTC at 50k, mark to 51k -> equity must be 101k."""
        pos = Position(
            position_id=PositionId("p1"),
            instrument_id=btc_id,
            strategy_id=StrategyId("s-v1"),
            side=PositionSide.LONG,
            quantity=Quantity("1", 4),
            avg_entry_price=Price("50000", 2),
            ts_opened=t0,
            ts_last_update=t0,
        )
        pf = Portfolio(
            ts=t0,
            cash=Decimal(50_000),  # debited for the position
            positions=(pos,),
            marks={btc_id: Decimal(51_000)},
            peak_equity=Decimal(100_000),
        )
        assert pf.equity == Decimal(101_000)

    def test_short_equity_matches_first_principles(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        """Start 100k, short 1 BTC at 50k (cash credited), mark to 49k -> 101k."""
        pos = Position(
            position_id=PositionId("p1"),
            instrument_id=btc_id,
            strategy_id=StrategyId("s-v1"),
            side=PositionSide.SHORT,
            quantity=Quantity("1", 4),
            avg_entry_price=Price("50000", 2),
            ts_opened=t0,
            ts_last_update=t0,
        )
        pf = Portfolio(
            ts=t0,
            cash=Decimal(150_000),
            positions=(pos,),
            marks={btc_id: Decimal(49_000)},
            peak_equity=Decimal(100_000),
        )
        assert pf.equity == Decimal(101_000)

    def test_unproven_position_carries_market_value_but_no_pnl(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        # V-08: market value is quantity x mark and needs no cost basis, so an
        # unproven position belongs in equity. Only *PnL* needs the entry price,
        # and that stays excluded. Counting the position in gross_exposure while
        # dropping it from equity reported a 1x book as 50x leverage.
        pos = Position(
            position_id=PositionId("p1"),
            instrument_id=btc_id,
            strategy_id=StrategyId("s-v1"),
            side=PositionSide.LONG,
            quantity=Quantity("1", 4),
            avg_entry_price=Price("50000", 2),
            ts_opened=t0,
            ts_last_update=t0,
            economics_proven=False,
        )
        pf = Portfolio(
            ts=t0,
            cash=Decimal(50_000),
            positions=(pos,),
            marks={btc_id: Decimal(51_000)},
            peak_equity=Decimal(100_000),
        )
        assert pf.equity == Decimal(50_000) + Decimal(51_000)
        assert pf.unrealized_pnl == Decimal(0)
        assert pf.unproven_positions == (pos,)

    def test_drawdown_is_never_negative(self, t0: UnixNanos) -> None:
        pf = Portfolio(ts=t0, cash=Decimal(200), peak_equity=Decimal(100))
        assert pf.drawdown == Decimal(0)

    def test_unmarked_position_still_counts_toward_exposure(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        # V-01: skipping unmarked positions made the exposure limits silently
        # stop existing. The entry price is stale, but stale-and-nonzero is a
        # limit that still binds, and the position is flagged as unmarked.
        pos = Position(
            position_id=PositionId("p1"),
            instrument_id=btc_id,
            strategy_id=StrategyId("s-v1"),
            side=PositionSide.LONG,
            quantity=Quantity("2", 4),
            avg_entry_price=Price("50000", 2),
            ts_opened=t0,
            ts_last_update=t0,
        )
        pf = Portfolio(ts=t0, cash=Decimal(100), positions=(pos,), marks={})
        assert pf.gross_exposure == Decimal(100_000)
        assert pf.net_exposure == Decimal(100_000)
        assert pf.exposure_for(btc_id) == Decimal(100_000)
        assert pf.unmarked_positions == (pos,)
        assert pf.unmarked_exposure == Decimal(100_000)
        assert not pf.is_fully_priced
        # PnL is not fabricated from the fallback price.
        assert pf.unrealized_pnl == Decimal(0)


class TestAdvisoryContainment:
    """ADR-010: the AI plane's output cannot express an order."""

    FORBIDDEN = {
        "quantity", "size", "price", "limit_price", "order_type", "side",
        "venue", "time_in_force", "stop_loss", "take_profit", "leverage", "notional",
    }

    def test_advisory_carries_no_order_fields(self) -> None:
        assert not (self.FORBIDDEN & set(AdvisoryPacket.model_fields))

    def test_agent_report_carries_no_order_fields(self) -> None:
        from core.domain import AgentReport

        assert not (self.FORBIDDEN & set(AgentReport.model_fields))

    def test_ttl_is_mandatory_and_must_be_positive(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        assert AdvisoryPacket.model_fields["valid_until"].is_required()
        with pytest.raises(ValidationError, match="valid_until"):
            AdvisoryPacket(
                advisory_id=AdvisoryId("a"),
                instrument_id=btc_id,
                produced_by="p",
                produced_at=t0,
                valid_until=t0,
                view=AdvisoryView.LONG,
                conviction=0.5,
                time_horizon_ns=HOUR,
            )

    def test_expired_packet_is_not_fresh(self, btc_id: InstrumentId, t0: UnixNanos) -> None:
        packet = AdvisoryPacket(
            advisory_id=AdvisoryId("a"),
            instrument_id=btc_id,
            produced_by="p",
            produced_at=t0,
            valid_until=UnixNanos(int(t0) + HOUR),
            view=AdvisoryView.LONG,
            conviction=0.5,
            time_horizon_ns=HOUR,
        )
        assert packet.is_fresh_at(t0)
        assert not packet.is_fresh_at(UnixNanos(int(t0) + HOUR))

    def test_neutral_view_cannot_carry_conviction(
        self, btc_id: InstrumentId, t0: UnixNanos
    ) -> None:
        with pytest.raises(ValidationError, match="NEUTRAL"):
            AdvisoryPacket(
                advisory_id=AdvisoryId("a"),
                instrument_id=btc_id,
                produced_by="p",
                produced_at=t0,
                valid_until=UnixNanos(int(t0) + HOUR),
                view=AdvisoryView.NEUTRAL,
                conviction=0.9,
                time_horizon_ns=HOUR,
            )
