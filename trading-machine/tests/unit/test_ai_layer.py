"""AI plane: providers, agents, research graph, Gate A, decision engine, memory, registry."""

from __future__ import annotations

from decimal import Decimal

import pytest

from ai.analysts.agents import (
    AgentContext,
    MacroAnalyst,
    MarketAnalyst,
    NewsAnalyst,
    SentimentAnalyst,
    TechnicalAnalyst,
    build_ground_truth,
)
from ai.decision.engine import DecisionEngine, ScoreWeights
from ai.decision.gate import AdvisoryGate, RejectionReason
from ai.memory.journal import (
    DecisionJournal,
    OutcomeAttribution,
    OutcomeEvidence,
    OutcomeState,
)
from ai.model_registry.registry import (
    DeploymentStatus,
    ModelRegistry,
    SchemaMismatchError,
    UnvalidatedModelError,
    ValidationResult,
)
from ai.prediction.providers import (
    NullLLMProvider,
    ScriptedLLMProvider,
    get_capabilities,
)
from ai.researchers.graph import ResearchGraph, ResearchGraphConfig
from core.domain import (
    AdvisoryId,
    AdvisoryPacket,
    AdvisoryView,
    BookLevel,
    DataQuality,
    DecisionId,
    DecisionRecord,
    EvidenceRef,
    InstrumentId,
    MarketSnapshot,
    ModelId,
    ModelVersion,
    OrderBook,
    Portfolio,
    Prediction,
    Price,
    Quantity,
    RegimeState,
    Signal,
    SignalDirection,
    StrategyDecision,
    StrategyId,
    UnixNanos,
)
from tests.conftest import DAY, HOUR, T0

EVIDENCE = (
    EvidenceRef(kind="news", ref_id="n1", summary="protocol upgrade shipped"),
    EvidenceRef(kind="feature", ref_id="f1", summary="rsi_14 = 45.2"),
    EvidenceRef(kind="candle", ref_id="c1", summary="last close 50000"),
    EvidenceRef(kind="sentiment", ref_id="s1", summary="score +0.3, n=40"),
    EvidenceRef(kind="funding", ref_id="fu1", summary="funding +0.01%"),
    EvidenceRef(kind="book", ref_id="b1", summary="2bps spread"),
)
EVIDENCE_IDS = [e.ref_id for e in EVIDENCE]


@pytest.fixture
def snapshot(btc_id: InstrumentId) -> MarketSnapshot:
    return MarketSnapshot(
        instrument_id=btc_id,
        as_of=T0,
        last_price=Price("50000", 2),
        book=OrderBook(
            instrument_id=btc_id,
            ts_event=T0,
            ts_init=T0,
            bids=(BookLevel(price=Price("49995", 2), size=Quantity("10", 6)),),
            asks=(BookLevel(price=Price("50005", 2), size=Quantity("10", 6)),),
        ),
    )


@pytest.fixture
def ctx(btc_id: InstrumentId, snapshot: MarketSnapshot) -> AgentContext:
    return AgentContext(
        instrument_id=btc_id,
        as_of=T0,
        ground_truth=build_ground_truth(snapshot, {"rsi_14": 45.2}),
        evidence=EVIDENCE,
    )


def bullish(**overrides: object) -> ScriptedLLMProvider:
    payload = {
        "view": "LONG",
        "confidence": 0.7,
        "findings": "constructive",
        "evidence_ids": EVIDENCE_IDS,
        "invalidating_conditions": ["funding flips negative"],
    }
    payload.update(overrides)
    return ScriptedLLMProvider([payload])


class TestGroundTruth:
    def test_is_computed_deterministically_without_a_model(
        self, snapshot: MarketSnapshot
    ) -> None:
        assert build_ground_truth(snapshot) == build_ground_truth(snapshot)

    def test_carries_verifiable_market_state(self, snapshot: MarketSnapshot) -> None:
        truth = build_ground_truth(snapshot, {"rsi_14": 45.2})
        assert truth["reference_price"] == "50000.00"
        assert truth["spread_bps"] == pytest.approx(2.0)
        assert truth["features"]["rsi_14"] == 45.2
        assert truth["data_quality"] == "OK"

    def test_nan_features_are_dropped(self, snapshot: MarketSnapshot) -> None:
        truth = build_ground_truth(snapshot, {"good": 1.0, "bad": float("nan")})
        assert "bad" not in truth["features"]


class TestAgentCapabilitySeparation:
    """A role an agent cannot physically perform is a role it cannot perform badly."""

    @pytest.mark.parametrize(
        ("agent_cls", "allowed"),
        [
            (NewsAnalyst, {"news"}),
            (TechnicalAnalyst, {"feature", "candle"}),
            (MacroAnalyst, {"funding", "feature"}),
            (SentimentAnalyst, {"sentiment", "news"}),
        ],
    )
    def test_agent_can_only_cite_its_own_evidence_kinds(
        self, agent_cls: type, allowed: set[str], ctx: AgentContext
    ) -> None:
        # The agent claims every evidence id; only the permitted kinds resolve.
        report = agent_cls(bullish()).analyse(ctx)
        cited_kinds = {ref.kind for ref in report.evidence}
        assert cited_kinds <= allowed

    def test_uncited_evidence_does_not_appear(self, ctx: AgentContext) -> None:
        report = NewsAnalyst(bullish(evidence_ids=[])).analyse(ctx)
        assert report.evidence == ()


class TestAgentDegradation:
    """AI failure must degrade, never raise."""

    def test_null_provider_returns_a_neutral_degraded_report(
        self, ctx: AgentContext
    ) -> None:
        report = MarketAnalyst(NullLLMProvider()).analyse(ctx)
        assert report.view is AdvisoryView.NEUTRAL
        assert report.confidence == 0.0
        assert report.degraded

    @pytest.mark.parametrize(
        "payload",
        [
            {"view": "SIDEWAYS", "confidence": 0.5, "findings": "x"},  # bad enum
            {"view": "LONG", "confidence": 5.0, "findings": "x"},  # out of range
            {"view": "LONG", "confidence": "high", "findings": "x"},  # wrong type
            {"confidence": 0.5, "findings": "x"},  # missing field
        ],
    )
    def test_schema_violations_degrade_rather_than_raise(
        self, ctx: AgentContext, payload: dict
    ) -> None:
        report = TechnicalAnalyst(ScriptedLLMProvider([payload])).analyse(ctx)
        assert report.degraded
        assert report.view is AdvisoryView.NEUTRAL

    def test_provider_failure_degrades(self, ctx: AgentContext) -> None:
        provider = ScriptedLLMProvider([{"view": "LONG", "confidence": 0.5}], fail_after=0)
        assert MacroAnalyst(provider).analyse(ctx).degraded

    def test_neutral_view_is_forced_to_zero_confidence(self, ctx: AgentContext) -> None:
        provider = bullish(view="NEUTRAL", confidence=0.9)
        assert MarketAnalyst(provider).analyse(ctx).confidence == 0.0


class TestUnknownProviderCapabilities:
    def test_unknown_provider_gets_restrictive_defaults(self) -> None:
        # Assuming a capability the model lacks fails in production; assuming it
        # lacks one it has merely costs a fallback path.
        capabilities = get_capabilities("mystery-vendor")
        assert not capabilities.supports_json_schema
        assert capabilities.preferred_structured_method == "none"


class TestResearchGraph:
    def test_produces_an_advisory_never_a_decision(
        self, btc_id: InstrumentId, snapshot: MarketSnapshot
    ) -> None:
        graph = ResearchGraph(provider=bullish())
        advisory = graph.run(
            instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE,
            features={"rsi_14": 45.2},
        )
        assert isinstance(advisory, AdvisoryPacket)
        assert advisory.view.sign > 0
        assert advisory.citations

    def test_debate_terminates_on_a_hard_counter(
        self, btc_id: InstrumentId, snapshot: MarketSnapshot
    ) -> None:
        # A model asked "are we done?" will sometimes say no indefinitely.
        provider = bullish()
        graph = ResearchGraph(
            provider=provider, config=ResearchGraphConfig(max_debate_rounds=3)
        )
        advisory = graph.run(instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE)
        # 5 analysts + 3 rounds x 2 researchers
        assert len(advisory.reports) == 5 + 6

    def test_debate_rounds_are_bounded_by_config(self) -> None:
        with pytest.raises(ValueError, match="max_debate_rounds"):
            ResearchGraphConfig(max_debate_rounds=99)

    def test_a_failed_panel_produces_a_degraded_neutral_advisory(
        self, btc_id: InstrumentId, snapshot: MarketSnapshot
    ) -> None:
        advisory = ResearchGraph(provider=NullLLMProvider()).run(
            instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE
        )
        assert advisory.view is AdvisoryView.NEUTRAL
        assert advisory.conviction == 0.0
        assert advisory.degraded

    def test_disagreement_reduces_conviction(
        self, btc_id: InstrumentId, snapshot: MarketSnapshot
    ) -> None:
        """A split panel should not produce a confident advisory."""
        unanimous = ResearchGraph(provider=bullish()).run(
            instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE
        )
        split = ResearchGraph(
            provider=ScriptedLLMProvider(
                [
                    {"view": "LONG", "confidence": 0.8, "findings": "up", "evidence_ids": EVIDENCE_IDS},
                    {"view": "SHORT", "confidence": 0.8, "findings": "down", "evidence_ids": EVIDENCE_IDS},
                ]
            )
        ).run(instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE)
        assert split.conviction < unanimous.conviction

    def test_uncited_directional_view_is_neutralised(
        self, btc_id: InstrumentId, snapshot: MarketSnapshot
    ) -> None:
        # An uncited directional view is an assertion, not a finding.
        advisory = ResearchGraph(
            provider=bullish(evidence_ids=[]),
            config=ResearchGraphConfig(require_citations=True),
        ).run(instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE)
        assert advisory.view is AdvisoryView.NEUTRAL

    def test_advisory_id_is_deterministic(
        self, btc_id: InstrumentId, snapshot: MarketSnapshot
    ) -> None:
        first = ResearchGraph(provider=bullish()).run(
            instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE
        )
        second = ResearchGraph(provider=bullish()).run(
            instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE
        )
        assert first.advisory_id == second.advisory_id

    def test_structured_output_shape_matches_the_spec(
        self, btc_id: InstrumentId, snapshot: MarketSnapshot
    ) -> None:
        advisory = ResearchGraph(provider=bullish()).run(
            instrument_id=btc_id, snapshot=snapshot, evidence=EVIDENCE
        )
        structured = advisory.to_structured()
        assert set(structured) == {
            "symbol", "timestamp", "direction", "confidence", "expected_return",
            "expected_risk", "time_horizon", "thesis", "invalidating_conditions",
            "evidence", "model_version",
        }
        assert structured["direction"] in {"LONG", "SHORT", "FLAT"}


def make_advisory(
    btc_id: InstrumentId, *, view: AdvisoryView = AdvisoryView.LONG, conviction: float = 0.8,
    produced_at: UnixNanos = T0, ttl_ns: int = HOUR, degraded: bool = False,
    citations: tuple[EvidenceRef, ...] = EVIDENCE[:1],
) -> AdvisoryPacket:
    return AdvisoryPacket(
        advisory_id=AdvisoryId("a1"),
        instrument_id=btc_id,
        produced_by="graph:v1",
        produced_at=produced_at,
        valid_until=UnixNanos(int(produced_at) + ttl_ns),
        view=view,
        conviction=conviction,
        time_horizon_ns=DAY,
        citations=citations,
        degraded=degraded,
    )


class TestAdvisoryGate:
    def test_accepts_a_well_formed_advisory(self, btc_id: InstrumentId) -> None:
        gate = AdvisoryGate(min_conviction=0.3)
        result = gate.validate(
            make_advisory(btc_id), as_of=T0, expected_instrument=btc_id,
            known_evidence_ids=EVIDENCE_IDS,
        )
        assert result.accepted
        assert result.usable is not None

    @pytest.mark.parametrize(
        ("kwargs", "as_of", "reason"),
        [
            ({}, UnixNanos(int(T0) + 10 * HOUR), RejectionReason.EXPIRED),
            ({"degraded": True}, T0, RejectionReason.DEGRADED),
            ({"conviction": 0.05}, T0, RejectionReason.BELOW_CONFIDENCE_FLOOR),
            ({"citations": ()}, T0, RejectionReason.NO_CITATIONS),
        ],
    )
    def test_rejections(
        self, btc_id: InstrumentId, kwargs: dict, as_of: UnixNanos, reason: RejectionReason
    ) -> None:
        gate = AdvisoryGate(min_conviction=0.3)
        result = gate.validate(make_advisory(btc_id, **kwargs), as_of=as_of)
        assert not result.accepted
        assert result.reason is reason
        assert result.usable is None

    def test_unresolvable_citation_is_rejected(self, btc_id: InstrumentId) -> None:
        # Turns "the model made it up" into a mechanical finding.
        gate = AdvisoryGate()
        result = gate.validate(
            make_advisory(btc_id), as_of=T0, known_evidence_ids=["something-else"]
        )
        assert result.reason is RejectionReason.UNRESOLVED_CITATION

    def test_instrument_mismatch_is_rejected(
        self, btc_id: InstrumentId, eth_id: InstrumentId
    ) -> None:
        gate = AdvisoryGate()
        result = gate.validate(
            make_advisory(btc_id), as_of=T0, expected_instrument=eth_id,
            known_evidence_ids=EVIDENCE_IDS,
        )
        assert result.reason is RejectionReason.INSTRUMENT_MISMATCH

    def test_missing_advisory_is_handled(self) -> None:
        assert AdvisoryGate().validate(None, as_of=T0).reason is RejectionReason.DEGRADED

    def test_neutral_advisories_pass_carrying_no_influence(
        self, btc_id: InstrumentId
    ) -> None:
        gate = AdvisoryGate(min_conviction=0.9)
        result = gate.validate(
            make_advisory(btc_id, view=AdvisoryView.NEUTRAL, conviction=0.0), as_of=T0
        )
        assert result.accepted
        assert result.usable is not None
        assert result.usable.signed_conviction == 0.0

    def test_budget_exhaustion_rejects(self, btc_id: InstrumentId) -> None:
        gate = AdvisoryGate(max_cost_per_period=Decimal("1"))
        gate.record_cost(Decimal("5"))
        result = gate.validate(make_advisory(btc_id), as_of=T0)
        assert result.reason is RejectionReason.BUDGET_EXCEEDED

    def test_rate_limit_rejects(self, btc_id: InstrumentId) -> None:
        gate = AdvisoryGate(max_advisories_per_period=1, require_citations=False)
        assert gate.validate(make_advisory(btc_id), as_of=T0).accepted
        assert gate.validate(make_advisory(btc_id), as_of=T0).reason is RejectionReason.RATE_EXCEEDED

    def test_rejection_rate_is_reported(self, btc_id: InstrumentId) -> None:
        gate = AdvisoryGate()
        gate.validate(make_advisory(btc_id, degraded=True), as_of=T0)
        assert gate.stats()["rejections_by_reason"]["DEGRADED"] == 1


class TestDecisionEngine:
    @pytest.fixture
    def engine(self) -> DecisionEngine:
        return DecisionEngine(strategy_id=StrategyId("s-v1"))

    @pytest.fixture
    def portfolio(self) -> Portfolio:
        return Portfolio(ts=T0, cash=Decimal(100_000), peak_equity=Decimal(100_000))

    def _signal(
        self, btc_id: InstrumentId, direction: SignalDirection, strength: float
    ) -> Signal:
        return Signal(
            signal_id="s1",
            instrument_id=btc_id,
            strategy_id=StrategyId("s-v1"),
            direction=direction,
            strength=strength,
            ts_event=T0,
            ts_available=T0,
        )

    def test_advisory_weight_is_hard_capped(self) -> None:
        with pytest.raises(ValueError, match="hard cap"):
            ScoreWeights(advisory=0.5)

    def test_deterministic_weight_must_exceed_advisory(self) -> None:
        with pytest.raises(ValueError, match="must exceed advisory"):
            ScoreWeights(
                signal=0.05, model=0.0, regime=0.0, liquidity=0.0, risk=0.0, advisory=0.2
            )

    def test_advisory_alone_cannot_produce_a_position(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        """AI output is never sufficient by itself."""
        decision = engine.decide(
            instrument_id=btc_id,
            as_of=T0,
            snapshot=snapshot,
            portfolio=portfolio,
            advisory=make_advisory(btc_id, view=AdvisoryView.STRONG_LONG, conviction=1.0),
        )
        assert decision.direction is SignalDirection.FLAT
        assert not decision.used_advisory

    def test_advisory_only_is_refused_even_with_a_permissive_threshold(
        self, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        # Belt and braces: even if the threshold were reachable, the explicit
        # deterministic-support guard refuses it.
        engine = DecisionEngine(
            strategy_id=StrategyId("s-v1"),
            weights=ScoreWeights(
                signal=0.3, model=0.0, regime=0.1, liquidity=0.1, risk=0.1, advisory=0.25
            ),
            entry_threshold=0.01,
        )
        decision = engine.decide(
            instrument_id=btc_id,
            as_of=T0,
            snapshot=snapshot,
            portfolio=portfolio,
            advisory=make_advisory(btc_id, view=AdvisoryView.STRONG_LONG, conviction=1.0),
        )
        assert decision.direction is SignalDirection.FLAT
        assert "not sufficient by itself" in decision.rationale

    def test_signals_alone_produce_a_decision(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        decision = engine.decide(
            instrument_id=btc_id,
            as_of=T0,
            snapshot=snapshot,
            portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 0.9),),
        )
        assert decision.direction is SignalDirection.LONG
        assert not decision.used_advisory

    def test_advisory_strengthens_an_existing_view(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        base = engine.decide(
            instrument_id=btc_id, as_of=T0, snapshot=snapshot, portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 0.9),),
        )
        boosted = engine.decide(
            instrument_id=btc_id, as_of=T0, snapshot=snapshot, portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 0.9),),
            advisory=make_advisory(btc_id, view=AdvisoryView.STRONG_LONG, conviction=1.0),
        )
        assert boosted.conviction > base.conviction
        assert boosted.used_advisory

    def test_opposing_advisory_cannot_invert_the_decision(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        decision = engine.decide(
            instrument_id=btc_id, as_of=T0, snapshot=snapshot, portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 0.9),),
            advisory=make_advisory(btc_id, view=AdvisoryView.STRONG_SHORT, conviction=1.0),
        )
        assert decision.direction is not SignalDirection.SHORT

    @pytest.mark.parametrize("regime", [RegimeState.EXTREME])
    def test_extreme_regime_gates_everything(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio, regime
    ) -> None:
        decision = engine.decide(
            instrument_id=btc_id, as_of=T0, snapshot=snapshot, portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 1.0),),
            regime=regime,
        )
        assert decision.direction is SignalDirection.FLAT

    def test_stale_snapshot_gates_everything(
        self, engine: DecisionEngine, btc_id: InstrumentId, portfolio
    ) -> None:
        stale = MarketSnapshot(
            instrument_id=btc_id, as_of=T0, last_price=Price("50000", 2),
            quality=DataQuality.STALE,
        )
        decision = engine.decide(
            instrument_id=btc_id, as_of=T0, snapshot=stale, portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 1.0),),
        )
        assert decision.direction is SignalDirection.FLAT

    def test_expired_advisory_contributes_nothing(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        base = engine.decide(
            instrument_id=btc_id, as_of=T0, snapshot=snapshot, portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 0.9),),
        )
        with_stale = engine.decide(
            instrument_id=btc_id,
            as_of=UnixNanos(int(T0) + 10 * HOUR),
            snapshot=snapshot,
            portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 0.9),),
            advisory=make_advisory(btc_id, view=AdvisoryView.STRONG_LONG, conviction=1.0),
        )
        assert with_stale.conviction == pytest.approx(base.conviction)
        assert not with_stale.used_advisory

    def test_score_breakdown_makes_the_decision_rederivable(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        decision = engine.decide(
            instrument_id=btc_id, as_of=T0, snapshot=snapshot, portfolio=portfolio,
            signals=(self._signal(btc_id, SignalDirection.LONG, 0.9),),
        )
        breakdown = decision.provenance.score_breakdown
        assert {"signal", "model", "regime", "liquidity", "risk", "advisory", "final"} <= set(
            breakdown
        )

    def test_predictions_gated_on_inference_time(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        future = Prediction(
            prediction_id="p1",
            model_id=ModelId("m"),
            model_version="v1",
            instrument_id=btc_id,
            ts_event=UnixNanos(int(T0) + HOUR),
            ts_inference=UnixNanos(int(T0) + HOUR),
            input_hash="h",
            value=0.05,
            confidence=1.0,
            horizon_ns=HOUR,
        )
        decision = engine.decide(
            instrument_id=btc_id, as_of=T0, snapshot=snapshot, portfolio=portfolio,
            predictions=(future,),
        )
        assert decision.provenance.score_breakdown["model"] == 0.0

    def test_is_deterministic(
        self, engine: DecisionEngine, btc_id: InstrumentId, snapshot, portfolio
    ) -> None:
        kwargs = {
            "instrument_id": btc_id, "as_of": T0, "snapshot": snapshot,
            "portfolio": portfolio,
            "signals": (self._signal(btc_id, SignalDirection.LONG, 0.7),),
        }
        first = engine.decide(**kwargs)
        second = engine.decide(**kwargs)
        assert first.decision_id == second.decision_id
        assert first.conviction == second.conviction


def _record(decision_id: str, btc_id: InstrumentId, direction: SignalDirection, **kw) -> DecisionRecord:
    decision = StrategyDecision(
        decision_id=DecisionId(decision_id),
        strategy_id=StrategyId("s-v1"),
        instrument_id=btc_id,
        direction=direction,
        conviction=kw.get("conviction", 0.8),
        ts_decision=T0,
        used_advisory=kw.get("used_advisory", False),
        rationale="test",
    )
    return DecisionRecord(
        decision_id=DecisionId(decision_id),
        strategy_id=StrategyId("s-v1"),
        instrument_id=btc_id,
        ts_decision=T0,
        decision=decision,
    )


class TestDecisionJournal:
    def test_records_as_pending(self, btc_id: InstrumentId) -> None:
        journal = DecisionJournal()
        entry = journal.record(_record("d1", btc_id, SignalDirection.LONG))
        assert entry.state is OutcomeState.PENDING

    def test_recording_is_idempotent(self, btc_id: InstrumentId) -> None:
        journal = DecisionJournal()
        first = journal.record(_record("d1", btc_id, SignalDirection.LONG))
        second = journal.record(_record("d1", btc_id, SignalDirection.LONG))
        assert first is second
        assert len(journal) == 1

    def test_pending_entries_never_reach_prompt_context(
        self, btc_id: InstrumentId
    ) -> None:
        """The rule that makes the feedback loop leakage-free."""
        journal = DecisionJournal()
        journal.record(_record("d1", btc_id, SignalDirection.LONG))
        assert journal.context_for(btc_id) == ""

    def test_unresolved_entries_refuse_to_render_a_lesson(
        self, btc_id: InstrumentId
    ) -> None:
        journal = DecisionJournal()
        entry = journal.record(_record("d1", btc_id, SignalDirection.LONG))
        with pytest.raises(ValueError, match="no lesson"):
            entry.format_lesson()

    def test_resolved_entries_appear_in_context(self, btc_id: InstrumentId) -> None:
        journal = DecisionJournal()
        journal.record(_record("d1", btc_id, SignalDirection.LONG))
        journal.resolve(
            DecisionId("d1"),
            ts_resolved=UnixNanos(int(T0) + HOUR),
            realised_pnl=Decimal(100),
            realised_return=0.02,
            holding_ns=HOUR,
            reflection="Momentum held.",
        )
        assert "Momentum held." in journal.context_for(btc_id)

    def test_resolving_twice_is_refused(self, btc_id: InstrumentId) -> None:
        journal = DecisionJournal()
        journal.record(_record("d1", btc_id, SignalDirection.LONG))
        kwargs = {
            "ts_resolved": UnixNanos(int(T0) + HOUR),
            "realised_pnl": Decimal(100),
            "realised_return": 0.02,
            "holding_ns": HOUR,
        }
        assert journal.resolve(DecisionId("d1"), **kwargs) is not None
        assert journal.resolve(DecisionId("d1"), **kwargs) is None

    def test_reflections_are_length_capped(self, btc_id: InstrumentId) -> None:
        # Memory that grows without bound consumes the context it exists to enrich.
        journal = DecisionJournal()
        journal.record(_record("d1", btc_id, SignalDirection.LONG))
        entry = journal.resolve(
            DecisionId("d1"),
            ts_resolved=UnixNanos(int(T0) + HOUR),
            realised_pnl=Decimal(0),
            realised_return=0.0,
            holding_ns=HOUR,
            reflection="x" * 5000,
        )
        assert entry is not None
        assert len(entry.reflection) <= 600

    def test_abandoned_entries_never_resolve(self, btc_id: InstrumentId) -> None:
        journal = DecisionJournal()
        journal.record(_record("d1", btc_id, SignalDirection.LONG))
        journal.abandon(DecisionId("d1"), "instrument delisted")
        assert journal.resolve(
            DecisionId("d1"), ts_resolved=T0, realised_pnl=Decimal(0),
            realised_return=0.0, holding_ns=1,
        ) is None

    def test_training_labels_require_a_meaningful_sample(
        self, btc_id: InstrumentId
    ) -> None:
        # A model fitted on a handful of outcomes has learned the noise.
        journal = DecisionJournal()
        for i in range(5):
            journal.record(_record(f"d{i}", btc_id, SignalDirection.LONG))
            journal.resolve(
                DecisionId(f"d{i}"), ts_resolved=T0, realised_pnl=Decimal(1),
                realised_return=0.01, holding_ns=HOUR,
            )
        assert journal.training_labels(min_entries=30) == ()

    def test_calibration_buckets_by_conviction(self, btc_id: InstrumentId) -> None:
        journal = DecisionJournal()
        for i, (conviction, ret) in enumerate([(0.9, 0.02), (0.9, 0.01), (0.2, -0.01)]):
            journal.record(
                _record(f"d{i}", btc_id, SignalDirection.LONG, conviction=conviction)
            )
            journal.resolve(
                DecisionId(f"d{i}"), ts_resolved=T0, realised_pnl=Decimal(1),
                realised_return=ret, holding_ns=HOUR,
                evidence=OutcomeEvidence(),
            )
        calibration = journal.calibration()
        assert calibration["buckets"]["0.6-1.0"]["count"] == 2
        assert calibration["buckets"]["0.6-1.0"]["hit_rate"] == 1.0
        assert calibration["scored"] == 3

    def test_calibration_excludes_outcomes_that_did_not_test_the_decision(
        self, btc_id: InstrumentId
    ) -> None:
        # V-04: a loss caused by a bad fill is not a failed forecast, and counting
        # it as one teaches the system that its high-conviction calls are noise.
        journal = DecisionJournal()
        journal.record(_record("d0", btc_id, SignalDirection.LONG, conviction=0.9))
        journal.resolve(
            DecisionId("d0"), ts_resolved=T0, realised_pnl=Decimal(-1),
            realised_return=-0.02, holding_ns=HOUR,
            evidence=OutcomeEvidence(slippage_bps=300.0, expected_slippage_bps=5.0),
        )
        calibration = journal.calibration()
        assert calibration["scored"] == 0
        assert calibration["excluded"]["BAD_EXECUTION"] == 1
        entry = journal.get(DecisionId("d0"))
        assert entry is not None
        assert entry.attribution is OutcomeAttribution.BAD_EXECUTION

    def test_advisory_contribution_is_measured(self, btc_id: InstrumentId) -> None:
        # The comparison that decides whether the AI plane earns its place.
        journal = DecisionJournal()
        journal.record(_record("a", btc_id, SignalDirection.LONG, used_advisory=True))
        journal.record(_record("b", btc_id, SignalDirection.LONG, used_advisory=False))
        for key, ret in (("a", 0.01), ("b", 0.03)):
            journal.resolve(
                DecisionId(key), ts_resolved=T0, realised_pnl=Decimal(1),
                realised_return=ret, holding_ns=HOUR,
            )
        stats = journal.stats()
        assert stats["mean_return_with_advisory"] == pytest.approx(0.01)
        assert stats["mean_return_without_advisory"] == pytest.approx(0.03)

    def test_roundtrip_through_disk(self, btc_id: InstrumentId, tmp_path) -> None:
        path = tmp_path / "journal.ndjson"
        journal = DecisionJournal(path)
        journal.record(_record("d1", btc_id, SignalDirection.LONG))
        journal.resolve(
            DecisionId("d1"), ts_resolved=UnixNanos(int(T0) + HOUR),
            realised_pnl=Decimal(100), realised_return=0.02, holding_ns=HOUR,
            reflection="lesson",
        )
        journal.persist()

        reloaded = DecisionJournal(path)
        assert len(reloaded) == 1
        entry = reloaded.get(DecisionId("d1"))
        assert entry is not None
        assert entry.is_resolved
        assert entry.reflection == "lesson"


def _model(version: str = "v1", schema: str = "abc123") -> ModelVersion:
    return ModelVersion(
        model_id=ModelId("ret_1h"),
        version=version,
        model_type="ridge",
        training_start=UnixNanos(int(T0) - 30 * DAY),
        training_end=T0,
        feature_set_id="default",
        feature_schema_hash=schema,
        created_at=T0,
    )


PASSING = ValidationResult(
    bias_audit_passed=True,
    walk_forward_folds=10,
    walk_forward_consistency=0.7,
    robustness_passed=True,
    ablation_passed=True,
)


class TestModelRegistry:
    def test_artifacts_are_immutable(self) -> None:
        registry = ModelRegistry()
        registry.register(_model())
        with pytest.raises(ValueError, match="immutable"):
            registry.register(_model())

    def test_unvalidated_models_cannot_be_promoted(self) -> None:
        registry = ModelRegistry()
        model = _model()
        registry.register(model)
        with pytest.raises(UnvalidatedModelError, match="no validation"):
            registry.promote(model.key, DeploymentStatus.SHADOW, ts=T0)

    @pytest.mark.parametrize(
        "failing",
        [
            ValidationResult(False, 10, 0.7, True, True),
            ValidationResult(True, 3, 0.7, True, True),
            ValidationResult(True, 10, 0.7, False, True),
            ValidationResult(True, 10, 0.7, True, False),
        ],
    )
    def test_every_gate_must_pass(self, failing: ValidationResult) -> None:
        registry = ModelRegistry()
        model = _model()
        registry.register(model)
        registry.record_validation(model.key, failing)
        assert not failing.passed
        with pytest.raises(UnvalidatedModelError):
            registry.promote(model.key, DeploymentStatus.SHADOW, ts=T0)

    def test_shadow_period_cannot_be_skipped(self) -> None:
        """Shadow is the step most systems omit and the one that catches the most."""
        registry = ModelRegistry()
        model = _model()
        registry.register(model)
        registry.record_validation(model.key, PASSING)
        with pytest.raises(UnvalidatedModelError, match="shadow period is required"):
            registry.promote(model.key, DeploymentStatus.DEPLOYED, ts=T0, authorised_by="ops")

    def test_shadow_models_serve_but_never_influence(self) -> None:
        registry = ModelRegistry()
        model = _model()
        registry.register(model)
        registry.record_validation(model.key, PASSING)
        entry = registry.promote(model.key, DeploymentStatus.SHADOW, ts=T0)
        assert entry.status.may_serve_predictions
        assert not entry.status.may_influence_trading

    def test_deployment_requires_a_named_authoriser(self) -> None:
        registry = ModelRegistry()
        model = _model()
        registry.register(model)
        registry.record_validation(model.key, PASSING)
        registry.promote(model.key, DeploymentStatus.SHADOW, ts=T0)
        with pytest.raises(UnvalidatedModelError, match="named authoriser"):
            registry.promote(model.key, DeploymentStatus.DEPLOYED, ts=T0, authorised_by="  ")

    def test_schema_mismatch_refuses_to_serve(self) -> None:
        # A refactor must not silently feed the model misaligned inputs.
        registry = ModelRegistry()
        model = _model(schema="abc123")
        registry.register(model)
        registry.record_validation(model.key, PASSING)
        registry.promote(model.key, DeploymentStatus.SHADOW, ts=T0)
        assert registry.load_for_serving(model.key, feature_schema_hash="abc123")
        with pytest.raises(SchemaMismatchError, match="Refusing to serve"):
            registry.load_for_serving(model.key, feature_schema_hash="changed")

    def test_candidate_models_cannot_serve(self) -> None:
        registry = ModelRegistry()
        model = _model()
        registry.register(model)
        with pytest.raises(UnvalidatedModelError, match="may not serve"):
            registry.load_for_serving(model.key, feature_schema_hash="abc123")

    def test_drift_breaches_auto_retire(self) -> None:
        registry = ModelRegistry()
        model = _model()
        registry.register(model)
        registry.record_validation(model.key, PASSING)
        registry.promote(model.key, DeploymentStatus.SHADOW, ts=T0)
        registry.promote(model.key, DeploymentStatus.DEPLOYED, ts=T0, authorised_by="ops")
        for _ in range(3):
            registry.record_drift_breach(model.key)
        assert registry.get(model.key).status is DeploymentStatus.RETIRED

    def test_latest_is_by_training_window_not_registration_order(self) -> None:
        # A model *is* its training window.
        registry = ModelRegistry()
        older = ModelVersion(
            model_id=ModelId("ret_1h"), version="v2", model_type="ridge",
            training_start=UnixNanos(int(T0) - 60 * DAY),
            training_end=UnixNanos(int(T0) - 30 * DAY),
            feature_set_id="default", feature_schema_hash="abc", created_at=T0,
        )
        newer = _model(version="v1")
        registry.register(older)
        registry.register(newer)
        assert registry.latest_for("ret_1h").version.version == "v1"

    def test_roundtrip_through_disk(self, tmp_path) -> None:
        path = tmp_path / "registry.ndjson"
        registry = ModelRegistry(path)
        model = _model()
        registry.register(model)
        registry.record_validation(model.key, PASSING)
        registry.persist()

        reloaded = ModelRegistry(path)
        entry = reloaded.get(model.key)
        assert entry is not None
        assert entry.status is DeploymentStatus.VALIDATED
        assert entry.validation is not None
        assert entry.validation.passed
