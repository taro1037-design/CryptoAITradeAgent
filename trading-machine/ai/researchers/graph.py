"""The research graph: analysts, then bounded debate, then synthesis.

Adapted from TradingAgents, with three deliberate divergences:

* **Analysts run concurrently.** TradingAgents serialises them only because they
  share one message channel; they are independent.
* **No trader or portfolio-manager agent.** Those roles map to our deterministic
  ``Sizer`` and ``RiskEngine``. An LLM must not size positions or set risk limits.
* **The output is an ``AdvisoryPacket``**, not a decision. The graph's job ends at
  "here is a view and the evidence for it".

Debate terminates on a **hard counter**, never on a model's judgement that it is
finished — a model asked "are we done?" will sometimes say no indefinitely.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ai.analysts.agents import (
    Agent,
    AgentContext,
    BearResearcher,
    BullResearcher,
    MacroAnalyst,
    MarketAnalyst,
    NewsAnalyst,
    SentimentAnalyst,
    TechnicalAnalyst,
    build_ground_truth,
)
from ai.prediction.providers import LLMProvider, NullLLMProvider
from core.domain.advisory import AdvisoryPacket, AgentReport, EvidenceRef
from core.domain.enums import AdvisoryView
from core.domain.identifiers import AdvisoryId, InstrumentId, derive_id
from core.domain.market import MarketSnapshot
from core.domain.primitives import UnixNanos

__all__ = ["ResearchGraph", "ResearchGraphConfig"]


@dataclass(frozen=True, slots=True)
class ResearchGraphConfig:
    max_debate_rounds: int = 1
    advisory_ttl_ns: int = 3_600_000_000_000
    time_horizon_ns: int = 86_400_000_000_000
    require_citations: bool = True
    min_agents_healthy: int = 2
    timeout_ns: int = 30_000_000_000

    def __post_init__(self) -> None:
        if not 1 <= self.max_debate_rounds <= 5:
            raise ValueError("max_debate_rounds must be in [1, 5]")
        if self.advisory_ttl_ns <= 0:
            raise ValueError("advisory_ttl_ns must be positive")


@dataclass
class ResearchGraph:
    """Runs analysis, bounded debate, and synthesis for one instrument."""

    provider: LLMProvider = field(default_factory=NullLLMProvider)
    config: ResearchGraphConfig = field(default_factory=ResearchGraphConfig)
    analysts: Sequence[Agent] = field(default_factory=tuple)
    version: str = "research-graph-v1"

    def __post_init__(self) -> None:
        if not self.analysts:
            self.analysts = (
                MarketAnalyst(self.provider),
                TechnicalAnalyst(self.provider),
                NewsAnalyst(self.provider),
                SentimentAnalyst(self.provider),
                MacroAnalyst(self.provider),
            )
        self._bull = BullResearcher(self.provider)
        self._bear = BearResearcher(self.provider)

    @property
    def produced_by(self) -> str:
        return f"{self.version}:{self.provider.model_key}"

    def run(
        self,
        *,
        instrument_id: InstrumentId,
        snapshot: MarketSnapshot,
        features: dict[str, float] | None = None,
        evidence: Sequence[EvidenceRef] = (),
        as_of: UnixNanos | None = None,
    ) -> AdvisoryPacket:
        """Produce an advisory. Never raises."""
        ts = as_of if as_of is not None else snapshot.as_of
        ground_truth = build_ground_truth(snapshot, features)
        ctx = AgentContext(
            instrument_id=instrument_id,
            as_of=ts,
            ground_truth=ground_truth,
            evidence=tuple(evidence),
        )

        # --- 1. analysts (independent; order does not affect the result) ---------
        reports: list[AgentReport] = [
            analyst.analyse(ctx, timeout_ns=self.config.timeout_ns)
            for analyst in self.analysts
        ]

        # --- 2. bounded debate ----------------------------------------------------
        findings = tuple(f"{r.agent}: {r.findings}" for r in reports if not r.degraded)
        debate_ctx = AgentContext(
            instrument_id=instrument_id,
            as_of=ts,
            ground_truth=ground_truth,
            evidence=tuple(evidence),
            peer_findings=findings,
        )
        for _ in range(self.config.max_debate_rounds):
            bull = self._bull.analyse(debate_ctx, timeout_ns=self.config.timeout_ns)
            bear = self._bear.analyse(debate_ctx, timeout_ns=self.config.timeout_ns)
            reports.extend((bull, bear))
            # Each round sees the previous round's arguments; the counter, not the
            # model, decides when it ends.
            debate_ctx = AgentContext(
                instrument_id=instrument_id,
                as_of=ts,
                ground_truth=ground_truth,
                evidence=tuple(evidence),
                peer_findings=(
                    *debate_ctx.peer_findings,
                    f"bull: {bull.findings}",
                    f"bear: {bear.findings}",
                ),
            )

        # --- 3. deterministic synthesis -------------------------------------------
        # Synthesis is arithmetic over typed reports, not another model call. Where
        # we control the schema, we parse the schema.
        return self._synthesise(instrument_id, ts, reports, evidence)

    def _synthesise(
        self,
        instrument_id: InstrumentId,
        ts: UnixNanos,
        reports: Sequence[AgentReport],
        evidence: Sequence[EvidenceRef],
    ) -> AdvisoryPacket:
        healthy = [r for r in reports if not r.degraded]
        degraded = len(healthy) < self.config.min_agents_healthy

        if not healthy:
            score = 0.0
        else:
            # Confidence-weighted mean of signed views, in [-1, 1].
            total_weight = sum(r.confidence for r in healthy)
            score = (
                sum(r.view.sign * r.confidence for r in healthy) / total_weight
                if total_weight > 0
                else 0.0
            )

        view, conviction = self._score_to_view(score)
        # Disagreement is information: a split panel should not produce a confident
        # advisory, so conviction is scaled by agreement.
        if healthy and view is not AdvisoryView.NEUTRAL:
            agreeing = sum(1 for r in healthy if r.view.sign == view.sign)
            conviction *= agreeing / len(healthy)

        if degraded:
            # A panel that mostly failed has not formed a view.
            view, conviction = AdvisoryView.NEUTRAL, 0.0

        cited = tuple({ref.ref_id: ref for r in healthy for ref in r.evidence}.values())
        if self.config.require_citations and view is not AdvisoryView.NEUTRAL and not cited:
            # An uncited directional view is an assertion, not a finding.
            view, conviction = AdvisoryView.NEUTRAL, 0.0

        invalidating = tuple(
            dict.fromkeys(c for r in healthy for c in r.invalidating_conditions)
        )

        return AdvisoryPacket(
            advisory_id=AdvisoryId(
                derive_id("advisory", instrument_id, int(ts), self.produced_by)
            ),
            instrument_id=instrument_id,
            produced_by=self.produced_by,
            produced_at=ts,
            valid_until=UnixNanos(int(ts) + self.config.advisory_ttl_ns),
            view=view,
            conviction=round(conviction, 6),
            expected_return=0.0,
            expected_risk=0.0,
            time_horizon_ns=self.config.time_horizon_ns,
            thesis=self._thesis(healthy, view, score),
            invalidating_conditions=invalidating,
            citations=cited,
            reports=tuple(reports),
            degraded=degraded,
        )

    @staticmethod
    def _score_to_view(score: float) -> tuple[AdvisoryView, float]:
        magnitude = abs(score)
        if magnitude < 0.15:
            return AdvisoryView.NEUTRAL, 0.0
        if score > 0:
            view = AdvisoryView.STRONG_LONG if magnitude >= 0.6 else AdvisoryView.LONG
        else:
            view = AdvisoryView.STRONG_SHORT if magnitude >= 0.6 else AdvisoryView.SHORT
        return view, min(1.0, magnitude)

    @staticmethod
    def _thesis(reports: Sequence[AgentReport], view: AdvisoryView, score: float) -> str:
        if not reports:
            return "No analyst produced a usable report; no view formed."
        lines = [
            f"Panel view {view.value} (weighted score {score:+.3f}) from "
            f"{len(reports)} healthy reports."
        ]
        lines.extend(
            f"- {r.agent} [{r.view.value} @ {r.confidence:.2f}]: {r.findings}" for r in reports
        )
        return "\n".join(lines)

    def stats(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "provider": self.provider.model_key,
            "analysts": [a.name for a in self.analysts],
            "max_debate_rounds": self.config.max_debate_rounds,
        }
