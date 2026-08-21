"""Regression tests for every vulnerability found in the adversarial audit.

Each class reproduces the original exploit as closely as the test harness allows
and then asserts the fixed behaviour. The docstrings state what the system did
*before* the fix, because a test named after a fix stops explaining itself once
the fix is a year old.

See docs/RED_TEAM_REPORT.md for the full findings.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from ai.memory.journal import (
    DecisionJournal,
    OutcomeAttribution,
    OutcomeEvidence,
    attribute_outcome,
)
from core.clock import TestClock
from core.configuration import RiskConfig
from core.domain import (
    DataQuality,
    DecisionId,
    DenyReason,
    Instrument,
    InstrumentId,
    IntentId,
    MarketSnapshot,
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
    VenueId,
)
from core.domain.enums import SignalDirection
from core.domain.portfolio import DecisionRecord
from core.domain.trading import DecisionProvenance, StrategyDecision
from risk.limits import RiskEngine
from tests.conftest import HOUR, T0


def make_position(
    instrument_id: InstrumentId,
    *,
    qty: str,
    entry: str,
    side: PositionSide = PositionSide.LONG,
    proven: bool = True,
    pid: str = "p",
) -> Position:
    return Position(
        position_id=PositionId(pid),
        instrument_id=instrument_id,
        strategy_id=StrategyId("s-v1"),
        side=side,
        quantity=Quantity(qty, 6),
        avg_entry_price=Price(entry, 2),
        ts_opened=T0,
        ts_last_update=T0,
        economics_proven=proven,
    )


def make_instrument(instrument_id: InstrumentId) -> Instrument:
    return Instrument(
        instrument_id=instrument_id,
        venue=VenueId(instrument_id.venue),
        symbol=instrument_id.symbol,
        base=instrument_id.symbol.split("/")[0],
        quote="USDT",
        price_precision=2,
        size_precision=6,
        min_size=Decimal("0.0001"),
        max_size=Decimal(1000),
        min_notional=Decimal(10),
        taker_fee=Decimal("0.001"),
    )


def make_intent(
    instrument_id: InstrumentId, qty: str, *, side: OrderSide = OrderSide.BUY
) -> OrderIntent:
    return OrderIntent(
        intent_id=IntentId(f"i-{instrument_id.symbol}-{qty}-{side.value}"),
        decision_id=DecisionId("d1"),
        strategy_id=StrategyId("s-v1"),
        instrument_id=instrument_id,
        side=side,
        quantity=Quantity(qty, 6),
        ts_created=T0,
    )


# ==================================================================================
# V-01 / V-08 — exposure blindness on unmarked positions
# ==================================================================================


class TestUnmarkedExposureBlindness:
    """V-01 (CRITICAL). ``gross_exposure`` skipped any position with no mark.

    A portfolio of ten unmarked 9,000 positions — 90,000 of real exposure —
    reported ``gross_exposure == 0``, ``equity == cash`` and ``leverage == 0``,
    so an eleventh order sailed past a 20,000 gross cap. Marks go missing for
    real: a position adopted by reconciliation in an instrument the data plane
    never subscribed to has no mark at all. The limit did not merely mis-measure,
    it stopped existing.
    """

    @pytest.fixture
    def ten_unmarked(self) -> tuple[Position, ...]:
        return tuple(
            make_position(
                InstrumentId.of(f"ALT{i}/USDT", "binance"),
                qty="90",
                entry="100",
                pid=f"p{i}",
            )
            for i in range(10)
        )

    def test_unmarked_positions_are_counted_at_entry_price(
        self, ten_unmarked: tuple[Position, ...]
    ) -> None:
        pf = Portfolio(ts=T0, cash=Decimal(10_000), positions=ten_unmarked, marks={})
        assert pf.gross_exposure == Decimal(90_000)
        assert pf.net_exposure == Decimal(90_000)
        assert pf.unmarked_exposure == Decimal(90_000)
        assert len(pf.unmarked_positions) == 10
        assert not pf.is_fully_priced
        # Equity includes the market value, so leverage is finite and sane.
        assert pf.equity == Decimal(100_000)
        assert pf.leverage == Decimal("0.9")

    def test_gross_exposure_limit_still_binds_without_marks(
        self, ten_unmarked: tuple[Position, ...]
    ) -> None:
        """The original exploit: the eleventh order was ALLOWed. It must not be."""
        target = InstrumentId.of("BTC/USDT", "binance")
        engine = RiskEngine(
            RiskConfig(
                max_gross_exposure=Decimal(20_000),
                max_net_exposure=Decimal(20_000),
                max_exposure_per_instrument=Decimal(20_000),
                max_notional_per_order=Decimal(20_000),
                max_account_leverage=Decimal(1),
                max_concurrent_positions=20,
                block_new_risk_when_unmarked=False,  # isolate the exposure maths
            ),
            TestClock(T0),
        )
        decision = engine.evaluate(
            make_intent(target, "0.18"),
            instrument=make_instrument(target),
            snapshot=MarketSnapshot(
                instrument_id=target,
                as_of=T0,
                last_price=Price("50000", 2),
                quality=DataQuality.OK,
            ),
            portfolio=Portfolio(
                ts=T0, cash=Decimal(500_000), positions=ten_unmarked, marks={}
            ),
        )
        assert decision.decision is RiskDecisionType.DENY
        assert decision.deny_reason is DenyReason.GROSS_EXPOSURE_LIMIT

    def test_new_risk_is_refused_while_any_position_is_unmarked(
        self, ten_unmarked: tuple[Position, ...]
    ) -> None:
        """An entry price is not a valuation, so the default posture is to stop."""
        target = InstrumentId.of("BTC/USDT", "binance")
        engine = RiskEngine(RiskConfig(max_concurrent_positions=20), TestClock(T0))
        decision = engine.evaluate(
            make_intent(target, "0.01"),
            instrument=make_instrument(target),
            snapshot=MarketSnapshot(
                instrument_id=target,
                as_of=T0,
                last_price=Price("50000", 2),
                quality=DataQuality.OK,
            ),
            portfolio=Portfolio(
                ts=T0, cash=Decimal(500_000), positions=ten_unmarked, marks={}
            ),
        )
        assert decision.decision is RiskDecisionType.DENY
        assert decision.deny_reason is DenyReason.UNMARKED_EXPOSURE

    def test_exits_are_never_blocked_by_a_missing_mark(self) -> None:
        """The way out of an unpriced book is to shrink it. Never deny the exit."""
        target = InstrumentId.of("BTC/USDT", "binance")
        held = make_position(target, qty="1", entry="50000")
        engine = RiskEngine(RiskConfig(), TestClock(T0))
        decision = engine.evaluate(
            make_intent(target, "1", side=OrderSide.SELL),
            instrument=make_instrument(target),
            snapshot=MarketSnapshot(
                instrument_id=target,
                as_of=T0,
                last_price=Price("50000", 2),
                quality=DataQuality.OK,
            ),
            portfolio=Portfolio(
                ts=T0, cash=Decimal(100_000), positions=(held,), marks={}
            ),
        )
        assert decision.decision is not RiskDecisionType.DENY

    def test_unmarked_pnl_is_not_fabricated(self) -> None:
        """The fallback price must not manufacture a PnL of exactly zero."""
        target = InstrumentId.of("BTC/USDT", "binance")
        pf = Portfolio(
            ts=T0,
            cash=Decimal(0),
            positions=(make_position(target, qty="1", entry="50000"),),
            marks={},
        )
        assert pf.unrealized_pnl == Decimal(0)
        assert pf.unmarked_positions  # ...and the reason is visible, not implied


class TestUnprovenEconomicsConsistency:
    """V-08 (MEDIUM). A position reconciliation could not price was counted in
    ``gross_exposure`` but dropped from ``equity``, so a 1x book reported 50x
    leverage — a fake limit breach that would flatten a healthy account.

    Market value is ``quantity x price`` and needs no cost basis. Only PnL does.
    """

    def test_unproven_position_is_consistent_between_exposure_and_equity(self) -> None:
        target = InstrumentId.of("BTC/USDT", "binance")
        pos = make_position(target, qty="1", entry="50000", proven=False)
        pf = Portfolio(
            ts=T0,
            cash=Decimal(50_000),
            positions=(pos,),
            marks={target: Decimal(50_000)},
            peak_equity=Decimal(100_000),
        )
        assert pf.gross_exposure == Decimal(50_000)
        assert pf.equity == Decimal(100_000)
        assert pf.leverage == Decimal("0.5")
        assert pf.unrealized_pnl == Decimal(0)  # unknowable, so not invented
        assert pf.unproven_positions == (pos,)
        assert pf.drawdown == Decimal(0)


# ==================================================================================
# V-04 — a loss is not a lesson
# ==================================================================================


def _decision_record(
    decision_id: str, instrument_id: InstrumentId, *, conviction: float = 0.8
) -> DecisionRecord:
    decision = StrategyDecision(
        decision_id=DecisionId(decision_id),
        strategy_id=StrategyId("s-v1"),
        instrument_id=instrument_id,
        ts_decision=T0,
        direction=SignalDirection.LONG,
        conviction=conviction,
        rationale="trend and momentum agree",
        provenance=DecisionProvenance(score_breakdown={"signal": 0.8}),
    )
    return DecisionRecord(
        decision_id=DecisionId(decision_id),
        strategy_id=StrategyId("s-v1"),
        instrument_id=instrument_id,
        ts_decision=T0,
        decision=decision,
    )


class TestOutcomeAttribution:
    """V-04 (MEDIUM). The journal recorded *what* happened and never *why*.

    Every resolved entry was a bare direction and a return, so the only inference
    available to anything reading it — a prompt, a training run, the calibration
    table — was "this direction lost, prefer the other one". Losses caused by a bad
    fill, stale data, an unhealthy model, a regime break, or ordinary variance were
    indistinguishable from a wrong call.
    """

    @pytest.fixture
    def btc(self) -> InstrumentId:
        return InstrumentId.of("BTC/USDT", "binance")

    @pytest.mark.parametrize(
        ("evidence", "expected"),
        [
            (
                OutcomeEvidence(data_quality_ok=False),
                OutcomeAttribution.DATA_ERROR,
            ),
            (
                OutcomeEvidence(model_healthy=False),
                OutcomeAttribution.MODEL_ERROR,
            ),
            (
                OutcomeEvidence(slippage_bps=250.0, expected_slippage_bps=5.0),
                OutcomeAttribution.BAD_EXECUTION,
            ),
            (
                OutcomeEvidence(regime_at_entry="NORMAL_VOL", regime_at_exit="HIGH_VOL"),
                OutcomeAttribution.REGIME_CHANGE,
            ),
            (
                OutcomeEvidence(expected_move_pct=0.05),
                OutcomeAttribution.BAD_LUCK,
            ),
            (
                OutcomeEvidence(expected_move_pct=0.001),
                OutcomeAttribution.BAD_DECISION,
            ),
            (None, OutcomeAttribution.UNATTRIBUTED),
        ],
    )
    def test_every_failure_mode_is_distinguished(
        self, evidence: OutcomeEvidence | None, expected: OutcomeAttribution
    ) -> None:
        attribution, rationale = attribute_outcome(-0.02, evidence)
        assert attribution is expected
        assert rationale  # never silently classified

    def test_attribution_is_deterministic(self) -> None:
        evidence = OutcomeEvidence(expected_move_pct=0.001)
        first = attribute_outcome(-0.02, evidence)
        assert all(attribute_outcome(-0.02, evidence) == first for _ in range(20))

    def test_a_bad_fill_is_not_a_training_label(self, btc: InstrumentId) -> None:
        """The core of V-04: a loss the strategy did not cause must not teach it."""
        journal = DecisionJournal()
        for i in range(40):
            journal.record(_decision_record(f"d{i}", btc))
            journal.resolve(
                DecisionId(f"d{i}"),
                ts_resolved=T0,
                realised_pnl=Decimal(-100),
                realised_return=-0.02,
                holding_ns=HOUR,
                evidence=OutcomeEvidence(slippage_bps=400.0, expected_slippage_bps=5.0),
            )
        assert all(
            e.attribution is OutcomeAttribution.BAD_EXECUTION for e in journal.resolved()
        )
        assert journal.training_labels(min_entries=10) == ()
        assert journal.calibration()["scored"] == 0

    def test_a_genuine_bad_call_is_kept_as_a_label(self, btc: InstrumentId) -> None:
        """The fix must not throw away the evidence that *is* about the decision."""
        journal = DecisionJournal()
        for i in range(40):
            journal.record(_decision_record(f"d{i}", btc))
            journal.resolve(
                DecisionId(f"d{i}"),
                ts_resolved=T0,
                realised_pnl=Decimal(-100),
                realised_return=-0.02,
                holding_ns=HOUR,
                evidence=OutcomeEvidence(expected_move_pct=0.001),
            )
        assert journal.training_labels(min_entries=10) != ()
        assert journal.calibration()["scored"] == 40

    def test_an_unexplained_outcome_defaults_to_unattributed_not_bad_decision(
        self, btc: InstrumentId
    ) -> None:
        journal = DecisionJournal()
        journal.record(_decision_record("d0", btc))
        entry = journal.resolve(
            DecisionId("d0"),
            ts_resolved=T0,
            realised_pnl=Decimal(-100),
            realised_return=-0.02,
            holding_ns=HOUR,
        )
        assert entry is not None
        assert entry.attribution is OutcomeAttribution.UNATTRIBUTED
        assert not entry.tests_the_decision_rule
        assert journal.calibration()["excluded"]["UNATTRIBUTED"] == 1

    def test_the_lesson_text_always_carries_the_cause(self, btc: InstrumentId) -> None:
        """A prompt must never see a bare 'LONG -> -2%' with no cause attached."""
        journal = DecisionJournal()
        journal.record(_decision_record("d0", btc))
        journal.resolve(
            DecisionId("d0"),
            ts_resolved=T0,
            realised_pnl=Decimal(-100),
            realised_return=-0.02,
            holding_ns=HOUR,
            evidence=OutcomeEvidence(slippage_bps=400.0, expected_slippage_bps=5.0),
        )
        context = journal.context_for(btc)
        assert "BAD_EXECUTION" in context
        assert "cause:" in context
        for entry in journal.resolved():
            assert "BAD_EXECUTION" in entry.format_lesson(full=False)
