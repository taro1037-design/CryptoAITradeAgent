"""Analyst and researcher agents (Ring 4).

Every agent emits a typed ``AgentReport``. Prose lives in ``findings`` for humans;
everything a machine consumes is typed. Where we control the schema, we parse the
schema — never an LLM parsing another LLM's output.

Three structural safeguards, all from the audit:

* **Capability separation, not prompt separation.** Each analyst is constructed
  with the specific evidence it may read. An analyst that cannot reach the order
  book cannot misuse it. A role an agent cannot physically perform is a role it
  cannot perform badly.

* **Deterministic ground truth.** Every agent receives a computed snapshot of the
  market state and is instructed that it is the source of truth for exact figures.
  TradingAgents built this because analysts confabulated specific numbers the data
  did not support.

* **Degraded output on failure.** An agent that fails returns a neutral report
  flagged ``degraded``, never an exception. AI failure must be a degradation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ai.prediction.providers import LLMProvider, NullLLMProvider
from core.domain.advisory import AgentReport, EvidenceRef
from core.domain.enums import AdvisoryView
from core.domain.identifiers import InstrumentId
from core.domain.market import MarketSnapshot
from core.domain.primitives import UnixNanos

__all__ = [
    "Agent",
    "AgentContext",
    "BearResearcher",
    "BullResearcher",
    "MacroAnalyst",
    "MarketAnalyst",
    "NewsAnalyst",
    "SentimentAnalyst",
    "TechnicalAnalyst",
    "build_ground_truth",
]

_REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "view": {
            "type": "string",
            "enum": [v.value for v in AdvisoryView],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "findings": {"type": "string"},
        "invalidating_conditions": {"type": "array", "items": {"type": "string"}},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["view", "confidence", "findings"],
}


def build_ground_truth(
    snapshot: MarketSnapshot, features: dict[str, float] | None = None
) -> dict[str, Any]:
    """A deterministic, fixed-shape snapshot of verifiable market state.

    Computed without any model involvement. Agents are told to treat it as the
    source of truth for every exact numeric claim, which is what stops an agent
    citing a level the data does not support.

    Note the defensive posture: this is a verification path, so it derives every
    figure itself rather than trusting anything passed in.
    """
    truth: dict[str, Any] = {
        "instrument": str(snapshot.instrument_id),
        "as_of": snapshot.as_of.to_iso(),
        "data_quality": snapshot.quality.value,
        "staleness_seconds": round(snapshot.staleness_ns / 1e9, 3),
        "is_tradeable": snapshot.is_tradeable,
    }
    reference = snapshot.reference_price
    truth["reference_price"] = str(reference) if reference is not None else None

    if snapshot.book is not None:
        truth["best_bid"] = str(snapshot.book.best_bid) if snapshot.book.best_bid else None
        truth["best_ask"] = str(snapshot.book.best_ask) if snapshot.book.best_ask else None
        spread_bps = snapshot.book.spread_bps
        truth["spread_bps"] = float(spread_bps) if spread_bps is not None else None
    if snapshot.latest_candle is not None:
        candle = snapshot.latest_candle
        truth["last_bar"] = {
            "open": str(candle.open),
            "high": str(candle.high),
            "low": str(candle.low),
            "close": str(candle.close),
            "volume": str(candle.volume),
            "closed_at": candle.ts_close.to_iso(),
        }
    if snapshot.funding_rate is not None:
        truth["funding_rate"] = str(snapshot.funding_rate.rate)
        truth["funding_is_realized"] = snapshot.funding_rate.is_realized
    if features:
        truth["features"] = {
            k: round(v, 8) for k, v in sorted(features.items()) if v == v  # drop NaN
        }
    return truth


@dataclass(frozen=True, slots=True)
class AgentContext:
    """What an agent may read. Narrow by construction."""

    instrument_id: InstrumentId
    as_of: UnixNanos
    ground_truth: dict[str, Any]
    evidence: tuple[EvidenceRef, ...] = ()
    peer_findings: tuple[str, ...] = ()


class Agent(ABC):
    """Base agent. Emits a typed report or a degraded neutral one."""

    def __init__(self, name: str, provider: LLMProvider | None = None) -> None:
        self.name = name
        self.provider = provider or NullLLMProvider()

    @property
    @abstractmethod
    def role_prompt(self) -> str:
        """The agent's system prompt. Defines its role and its evidence discipline."""

    @property
    def evidence_kinds(self) -> tuple[str, ...]:
        """Evidence types this agent may read. Capability separation, enforced here."""
        return ()

    def _visible_evidence(self, ctx: AgentContext) -> tuple[EvidenceRef, ...]:
        allowed = set(self.evidence_kinds)
        if not allowed:
            return ()
        return tuple(ref for ref in ctx.evidence if ref.kind in allowed)

    def _user_prompt(self, ctx: AgentContext) -> str:
        import json

        parts = [
            "GROUND TRUTH (authoritative; every exact figure you cite must come from here):",
            json.dumps(ctx.ground_truth, indent=2, sort_keys=True),
        ]
        evidence = self._visible_evidence(ctx)
        if evidence:
            parts.append("\nEVIDENCE AVAILABLE TO YOU:")
            parts.extend(f"- [{ref.ref_id}] {ref.kind}: {ref.summary}" for ref in evidence)
        if ctx.peer_findings:
            parts.append("\nOTHER ANALYSTS' FINDINGS:")
            parts.extend(f"- {f}" for f in ctx.peer_findings)
        return "\n".join(parts)

    def analyse(self, ctx: AgentContext, *, timeout_ns: int = 30_000_000_000) -> AgentReport:
        """Produce a report. Never raises."""
        visible = self._visible_evidence(ctx)
        response = self.provider.complete(
            system=self.role_prompt,
            user=self._user_prompt(ctx),
            schema=_REPORT_SCHEMA,
            timeout_ns=timeout_ns,
        )
        if response.degraded or not response.content:
            return self._neutral(ctx, response.error or "no response")

        try:
            view = AdvisoryView(str(response.content["view"]))
            confidence = float(response.content["confidence"])
            findings = str(response.content.get("findings", ""))
        except (KeyError, ValueError, TypeError) as exc:
            # Schema violation is a model failure, not an opinion.
            return self._neutral(ctx, f"schema violation: {exc}")

        if not 0.0 <= confidence <= 1.0:
            return self._neutral(ctx, f"confidence {confidence} out of range")
        if view is AdvisoryView.NEUTRAL:
            confidence = 0.0  # the domain type requires it, and it is the honest value

        # Citations must resolve to evidence this agent could actually see.
        cited_ids = {str(i) for i in response.content.get("evidence_ids", [])}
        resolved = tuple(ref for ref in visible if ref.ref_id in cited_ids)

        return AgentReport(
            agent=self.name,
            instrument_id=ctx.instrument_id,
            ts_produced=ctx.as_of,
            view=view,
            confidence=confidence,
            findings=findings,
            evidence=resolved,
            invalidating_conditions=tuple(
                str(c) for c in response.content.get("invalidating_conditions", [])
            ),
            model_key=response.model_key,
        )

    def _neutral(self, ctx: AgentContext, reason: str) -> AgentReport:
        return AgentReport(
            agent=self.name,
            instrument_id=ctx.instrument_id,
            ts_produced=ctx.as_of,
            view=AdvisoryView.NEUTRAL,
            confidence=0.0,
            findings=f"unavailable: {reason}",
            model_key=self.provider.model_key,
            degraded=True,
        )


_EVIDENCE_DISCIPLINE = (
    "Cite only evidence supplied to you, by its id. Every exact number you state "
    "must appear in the GROUND TRUTH block; if a figure is not there, do not state "
    "it. If the evidence does not support a directional view, answer NEUTRAL with "
    "zero confidence — that is a useful answer, not a failure."
)


class MarketAnalyst(Agent):
    def __init__(self, provider: LLMProvider | None = None) -> None:
        super().__init__("market_analyst", provider)

    @property
    def evidence_kinds(self) -> tuple[str, ...]:
        return ("candle", "tick", "book")

    @property
    def role_prompt(self) -> str:
        return (
            "You are a market analyst. Assess price action, liquidity, and spread "
            f"from the supplied market state alone. {_EVIDENCE_DISCIPLINE}"
        )


class TechnicalAnalyst(Agent):
    def __init__(self, provider: LLMProvider | None = None) -> None:
        super().__init__("technical_analyst", provider)

    @property
    def evidence_kinds(self) -> tuple[str, ...]:
        return ("feature", "candle")

    @property
    def role_prompt(self) -> str:
        return (
            "You are a technical analyst. Interpret the supplied indicator values. "
            "Do not recompute them and do not infer values that were not supplied. "
            f"{_EVIDENCE_DISCIPLINE}"
        )


class NewsAnalyst(Agent):
    def __init__(self, provider: LLMProvider | None = None) -> None:
        super().__init__("news_analyst", provider)

    @property
    def evidence_kinds(self) -> tuple[str, ...]:
        return ("news",)

    @property
    def role_prompt(self) -> str:
        return (
            "You are a news analyst. Assess the supplied items for material impact. "
            "Treat a headline republished by several outlets as one story, not "
            f"several. {_EVIDENCE_DISCIPLINE}"
        )


class SentimentAnalyst(Agent):
    def __init__(self, provider: LLMProvider | None = None) -> None:
        super().__init__("sentiment_analyst", provider)

    @property
    def evidence_kinds(self) -> tuple[str, ...]:
        return ("sentiment", "news")

    @property
    def role_prompt(self) -> str:
        return (
            "You are a sentiment analyst. Weigh supplied sentiment scores by sample "
            "size and source reliability. A small sample is weak evidence regardless "
            f"of how extreme its score. {_EVIDENCE_DISCIPLINE}"
        )


class MacroAnalyst(Agent):
    """Crypto-native macro: funding, basis, open interest — not equity fundamentals."""

    def __init__(self, provider: LLMProvider | None = None) -> None:
        super().__init__("macro_analyst", provider)

    @property
    def evidence_kinds(self) -> tuple[str, ...]:
        return ("funding", "feature")

    @property
    def role_prompt(self) -> str:
        return (
            "You are a crypto macro analyst. Assess funding rates, perpetual basis, "
            "and open interest. There is no balance sheet or earnings here; funding "
            "and basis are the fundamental layer. Distinguish a realized funding "
            f"rate from a predicted one. {_EVIDENCE_DISCIPLINE}"
        )


class BullResearcher(Agent):
    def __init__(self, provider: LLMProvider | None = None) -> None:
        super().__init__("bull_researcher", provider)

    @property
    def evidence_kinds(self) -> tuple[str, ...]:
        return ("candle", "feature", "news", "sentiment", "funding")

    @property
    def role_prompt(self) -> str:
        return (
            "You are a bull-side researcher. Argue the strongest case for a long "
            "position from the supplied analyst findings, and state plainly what "
            "would invalidate it. If the evidence does not support a long case, say "
            f"so — a forced argument is worse than none. {_EVIDENCE_DISCIPLINE}"
        )


class BearResearcher(Agent):
    def __init__(self, provider: LLMProvider | None = None) -> None:
        super().__init__("bear_researcher", provider)

    @property
    def evidence_kinds(self) -> tuple[str, ...]:
        return ("candle", "feature", "news", "sentiment", "funding")

    @property
    def role_prompt(self) -> str:
        return (
            "You are a bear-side researcher. Argue the strongest case against a long "
            "position, including liquidity, funding, and downside risk, and state "
            "what would invalidate it. If the evidence does not support a bear case, "
            f"say so. {_EVIDENCE_DISCIPLINE}"
        )
