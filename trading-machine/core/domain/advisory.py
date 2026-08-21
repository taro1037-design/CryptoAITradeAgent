"""The AI plane's entire output vocabulary (Ring 4 -> Gate A).

This module exists to make containment a property of the type system rather than
of runtime discipline (ADR-010).

``AdvisoryPacket`` carries **no quantity, no price, no order type, no venue, and no
time in force**. It cannot express an order even in principle. There is no
serialisation of an advisory that becomes an ``OrderIntent``; Gate A validates it
and a *deterministic* strategy then uses it as one input among several.

Ring 4 code must not import :mod:`core.domain.trading`. This is checked by a test
(``tests/adversarial/test_ai_containment.py``) rather than left to convention.
"""

from __future__ import annotations

from typing import Self

from pydantic import Field, field_validator, model_validator

from core.domain.enums import AdvisoryView
from core.domain.identifiers import AdvisoryId, InstrumentId
from core.domain.market import DomainModel
from core.domain.primitives import UnixNanos
from core.domain.text import sanitize_model_lines, sanitize_model_text

__all__ = ["AdvisoryPacket", "AgentReport", "EvidenceRef"]


class EvidenceRef(DomainModel):
    """A pointer to a real record supporting a claim.

    Gate A resolves every reference. An unresolvable citation invalidates the
    packet, which turns "the model made it up" from an unfalsifiable worry into a
    mechanical check (AI_ARCHITECTURE.md sec. 2).
    """

    kind: str = Field(min_length=1, description="candle | tick | feature | news | prediction")
    ref_id: str = Field(min_length=1)
    instrument_id: InstrumentId | None = None
    ts_event: UnixNanos | None = None
    summary: str = ""

    @field_validator("summary", mode="after")
    @classmethod
    def _sanitize(cls, v: str) -> str:
        return sanitize_model_text(v, max_chars=400)


class AgentReport(DomainModel):
    """One analyst or researcher agent's typed output.

    Prose lives in ``findings`` for humans; everything a machine consumes is typed.
    Prose is never parsed downstream — where we control the schema, we parse the
    schema (TradingAgents deleted an entire LLM call on exactly this reasoning).
    """

    agent: str = Field(min_length=1)
    instrument_id: InstrumentId
    ts_produced: UnixNanos
    view: AdvisoryView = AdvisoryView.NEUTRAL
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    findings: str = ""
    evidence: tuple[EvidenceRef, ...] = ()
    invalidating_conditions: tuple[str, ...] = ()
    model_key: str = Field(default="", description="provider:model that produced this")
    degraded: bool = Field(
        default=False,
        description="True when the agent failed and returned a neutral fallback",
    )

    @field_validator("findings", mode="after")
    @classmethod
    def _sanitize_findings(cls, v: str) -> str:
        return sanitize_model_text(v)

    @field_validator("invalidating_conditions", mode="after")
    @classmethod
    def _sanitize_conditions(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return sanitize_model_lines(v)


class AdvisoryPacket(DomainModel):
    """The only type Ring 4 may emit toward Ring 3.

    ``valid_until`` is mandatory. Without a TTL, an AI plane that silently stops
    producing leaves its last packet in memory and the strategy keeps acting on a
    view formed hours ago under conditions that no longer hold. With one, a stalled
    AI plane degrades to "no advisory" within a bounded time, automatically, with
    no monitoring required to catch it (ADR-020).
    """

    advisory_id: AdvisoryId
    instrument_id: InstrumentId
    produced_by: str = Field(min_length=1)
    produced_at: UnixNanos
    valid_until: UnixNanos

    view: AdvisoryView
    conviction: float = Field(ge=0.0, le=1.0)
    expected_return: float = Field(default=0.0, description="Fractional, over time_horizon")
    expected_risk: float = Field(default=0.0, ge=0.0, description="Fractional stdev")
    time_horizon_ns: int = Field(gt=0)

    thesis: str = Field(
        default="",
        description=(
            "Human-readable. Never machine-parsed, and sanitised on construction: "
            "a model cannot use it to forge a log line or repaint a terminal (V-06)."
        ),
    )
    invalidating_conditions: tuple[str, ...] = ()
    citations: tuple[EvidenceRef, ...] = ()
    reports: tuple[AgentReport, ...] = ()
    degraded: bool = False

    @field_validator("thesis", mode="after")
    @classmethod
    def _sanitize_thesis(cls, v: str) -> str:
        return sanitize_model_text(v)

    @field_validator("invalidating_conditions", mode="after")
    @classmethod
    def _sanitize_conditions(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return sanitize_model_lines(v)

    @model_validator(mode="after")
    def _check_window(self) -> Self:
        if int(self.valid_until) <= int(self.produced_at):
            raise ValueError("valid_until must be after produced_at — a packet needs a live TTL")
        if self.view is AdvisoryView.NEUTRAL and self.conviction > 0.0:
            raise ValueError("a NEUTRAL view must carry zero conviction")
        return self

    def is_fresh_at(self, ts: UnixNanos) -> bool:
        return int(self.produced_at) <= int(ts) < int(self.valid_until)

    @property
    def signed_conviction(self) -> float:
        """Direction times conviction, in [-1, 1]. The only numeric a strategy reads."""
        return self.view.sign * self.conviction

    def to_structured(self) -> dict[str, object]:
        """The documented external shape (build spec, Phase 5)."""
        direction = {1: "LONG", -1: "SHORT", 0: "FLAT"}[self.view.sign]
        return {
            "symbol": str(self.instrument_id),
            "timestamp": self.produced_at.to_iso(),
            "direction": direction,
            "confidence": self.conviction,
            "expected_return": self.expected_return,
            "expected_risk": self.expected_risk,
            "time_horizon": f"{self.time_horizon_ns // 1_000_000_000}s",
            "thesis": self.thesis,
            "invalidating_conditions": list(self.invalidating_conditions),
            "evidence": [c.model_dump(mode="json") for c in self.citations],
            "model_version": self.produced_by,
        }
