"""The decision journal — two-phase memory (ADR-012).

    Phase A, at decision time: append the record with outcome PENDING. No model
    call, no outcome, no lesson. Idempotent on decision id.

    Phase B, when the outcome is knowable: attach the realised result and a bounded
    reflection, and transition the entry to RESOLVED.

**Only RESOLVED entries are ever re-injected into a prompt or used as a training
label.** A PENDING decision has no outcome attached and therefore no lesson; it
cannot influence a future decision and it cannot leak a not-yet-known result.

This is the rule that makes the feedback loop leakage-free. The naive version —
feed the agent its recent decisions — feeds it decisions whose outcomes are still
unfolding, so the agent's own recent activity becomes its evidence.

The journal serves the whole system, not only the AI plane: it is the substrate for
outcome attribution, supervised labels, calibration measurement, and drift
monitoring.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum, unique
from pathlib import Path
from typing import Any

from core.domain.identifiers import DecisionId, InstrumentId, StrategyId
from core.domain.portfolio import DecisionRecord
from core.domain.primitives import UnixNanos
from core.domain.text import render_model_text, sanitize_model_text

__all__ = [
    "DecisionJournal",
    "JournalEntry",
    "OutcomeAttribution",
    "OutcomeEvidence",
    "OutcomeState",
    "attribute_outcome",
]

MAX_REFLECTION_CHARS = 600


@unique
class OutcomeState(StrEnum):
    PENDING = "PENDING"
    RESOLVED = "RESOLVED"
    ABANDONED = "ABANDONED"  # outcome became unknowable (delisted, data lost)


@unique
class OutcomeAttribution(StrEnum):
    """Why an outcome happened — which is not the same question as what it was.

    A journal that records only "lost 2%" supports exactly one inference, and it is
    the wrong one: do the opposite next time. Most losses are not evidence that the
    decision rule was wrong. They are evidence that the fill was bad, that the data
    was stale, that the regime turned, or that a positive-expectancy bet lost, which
    positive-expectancy bets routinely do.

    Only ``BAD_DECISION`` and ``GOOD_DECISION`` are evidence about the decision
    rule. Everything else is evidence about the machinery around it, and is
    excluded from training labels and from calibration (V-04).
    """

    GOOD_DECISION = "GOOD_DECISION"
    BAD_DECISION = "BAD_DECISION"
    BAD_EXECUTION = "BAD_EXECUTION"
    BAD_LUCK = "BAD_LUCK"
    REGIME_CHANGE = "REGIME_CHANGE"
    DATA_ERROR = "DATA_ERROR"
    MODEL_ERROR = "MODEL_ERROR"
    UNATTRIBUTED = "UNATTRIBUTED"

    @property
    def is_about_the_decision(self) -> bool:
        """True only where the outcome actually tested the decision rule."""
        return self in (OutcomeAttribution.GOOD_DECISION, OutcomeAttribution.BAD_DECISION)


@dataclass(frozen=True, slots=True)
class OutcomeEvidence:
    """What was observed around a decision, used to attribute its outcome.

    Every field is measured, never inferred by a model. Attribution has to be
    deterministic and replayable, or it becomes one more thing the system believes
    without being able to show why.
    """

    data_quality_ok: bool = True
    model_healthy: bool = True
    slippage_bps: float = 0.0
    expected_slippage_bps: float = 0.0
    regime_at_entry: str = ""
    regime_at_exit: str = ""
    expected_move_pct: float = 0.0
    """Typical move over the holding period (e.g. ATR-scaled). The noise floor."""

    max_tolerable_slippage_bps: float = 25.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_quality_ok": self.data_quality_ok,
            "model_healthy": self.model_healthy,
            "slippage_bps": self.slippage_bps,
            "expected_slippage_bps": self.expected_slippage_bps,
            "regime_at_entry": self.regime_at_entry,
            "regime_at_exit": self.regime_at_exit,
            "expected_move_pct": self.expected_move_pct,
            "max_tolerable_slippage_bps": self.max_tolerable_slippage_bps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutcomeEvidence:
        return cls(**{k: v for k, v in data.items() if k in cls.__slots__})


def attribute_outcome(
    realised_return: float, evidence: OutcomeEvidence | None
) -> tuple[OutcomeAttribution, str]:
    """Classify an outcome, deterministically, in a fixed order of precedence.

    The order matters and is not arbitrary: a decision made on bad data was never
    really made, so ``DATA_ERROR`` outranks everything. A trade whose slippage
    exceeded its whole result was decided correctly and executed badly. A trade
    whose regime changed underneath it tested a different market than the one it
    was taken in. Only what survives all of those is evidence about the rule.

    Returns the attribution and a one-line justification, so the classification is
    auditable rather than asserted.
    """
    if evidence is None:
        return OutcomeAttribution.UNATTRIBUTED, "no evidence supplied"
    if not evidence.data_quality_ok:
        return (
            OutcomeAttribution.DATA_ERROR,
            "market data was not OK at decision time; the inputs were wrong",
        )
    if not evidence.model_healthy:
        return (
            OutcomeAttribution.MODEL_ERROR,
            "the model was unhealthy at decision time; its output was not trustworthy",
        )

    excess_slippage_bps = evidence.slippage_bps - evidence.expected_slippage_bps
    if excess_slippage_bps > evidence.max_tolerable_slippage_bps:
        return (
            OutcomeAttribution.BAD_EXECUTION,
            f"slippage {evidence.slippage_bps:.1f}bps exceeded the expected "
            f"{evidence.expected_slippage_bps:.1f}bps by more than "
            f"{evidence.max_tolerable_slippage_bps:.1f}bps",
        )

    regime_changed = (
        bool(evidence.regime_at_entry)
        and bool(evidence.regime_at_exit)
        and evidence.regime_at_entry != evidence.regime_at_exit
    )
    if regime_changed:
        return (
            OutcomeAttribution.REGIME_CHANGE,
            f"regime moved from {evidence.regime_at_entry} to {evidence.regime_at_exit} "
            f"during the hold; a different market than the one entered",
        )

    if evidence.expected_move_pct > 0 and abs(realised_return) < evidence.expected_move_pct:
        return (
            OutcomeAttribution.BAD_LUCK,
            f"|{realised_return:+.4f}| is inside the {evidence.expected_move_pct:.4f} "
            f"noise floor for the holding period; indistinguishable from chance",
        )

    if realised_return > 0:
        return (
            OutcomeAttribution.GOOD_DECISION,
            f"{realised_return:+.4f} beyond the noise floor on clean data and normal "
            f"execution in a stable regime",
        )
    return (
        OutcomeAttribution.BAD_DECISION,
        f"{realised_return:+.4f} beyond the noise floor on clean data and normal "
        f"execution in a stable regime; the call itself was wrong",
    )


@dataclass
class JournalEntry:
    """One decision and, eventually, what came of it."""

    decision_id: DecisionId
    instrument_id: InstrumentId
    strategy_id: StrategyId
    ts_decision: UnixNanos
    direction: str
    conviction: float
    used_advisory: bool
    rationale: str = ""
    score_breakdown: dict[str, float] = field(default_factory=dict)
    state: OutcomeState = OutcomeState.PENDING

    # --- resolved only ---
    ts_resolved: UnixNanos | None = None
    realised_pnl: Decimal | None = None
    realised_return: float | None = None
    holding_ns: int | None = None
    reflection: str = ""
    attribution: OutcomeAttribution = OutcomeAttribution.UNATTRIBUTED
    attribution_rationale: str = ""
    evidence: OutcomeEvidence | None = None

    @property
    def is_resolved(self) -> bool:
        return self.state is OutcomeState.RESOLVED

    @property
    def was_correct(self) -> bool | None:
        """Whether the directional call was right. None while unresolved."""
        if not self.is_resolved or self.realised_return is None:
            return None
        if self.direction == "FLAT":
            return None
        return (self.realised_return > 0) == (self.direction == "LONG")

    @property
    def tests_the_decision_rule(self) -> bool:
        """Whether this outcome is evidence about the decision, or about something else.

        A loss caused by a bad fill, stale data, or a regime break says nothing
        about whether the call was right. Feeding it back as if it did is how a
        system learns to invert a rule that was working.
        """
        return self.is_resolved and self.attribution.is_about_the_decision

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": str(self.decision_id),
            "instrument_id": str(self.instrument_id),
            "strategy_id": str(self.strategy_id),
            "ts_decision": int(self.ts_decision),
            "direction": self.direction,
            "conviction": self.conviction,
            "used_advisory": self.used_advisory,
            "rationale": self.rationale,
            "score_breakdown": self.score_breakdown,
            "state": self.state.value,
            "ts_resolved": int(self.ts_resolved) if self.ts_resolved else None,
            "realised_pnl": str(self.realised_pnl) if self.realised_pnl is not None else None,
            "realised_return": self.realised_return,
            "holding_ns": self.holding_ns,
            "reflection": self.reflection,
            "attribution": self.attribution.value,
            "attribution_rationale": self.attribution_rationale,
            "evidence": self.evidence.to_dict() if self.evidence else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JournalEntry:
        return cls(
            decision_id=DecisionId(data["decision_id"]),
            instrument_id=InstrumentId(data["instrument_id"]),
            strategy_id=StrategyId(data["strategy_id"]),
            ts_decision=UnixNanos(data["ts_decision"]),
            direction=data["direction"],
            conviction=float(data["conviction"]),
            used_advisory=bool(data["used_advisory"]),
            rationale=data.get("rationale", ""),
            score_breakdown=dict(data.get("score_breakdown") or {}),
            state=OutcomeState(data.get("state", "PENDING")),
            ts_resolved=UnixNanos(data["ts_resolved"]) if data.get("ts_resolved") else None,
            realised_pnl=(
                Decimal(data["realised_pnl"]) if data.get("realised_pnl") is not None else None
            ),
            realised_return=data.get("realised_return"),
            holding_ns=data.get("holding_ns"),
            reflection=data.get("reflection", ""),
            attribution=OutcomeAttribution(data.get("attribution", "UNATTRIBUTED")),
            attribution_rationale=data.get("attribution_rationale", ""),
            evidence=(
                OutcomeEvidence.from_dict(data["evidence"]) if data.get("evidence") else None
            ),
        )

    def format_lesson(self, *, full: bool = True) -> str:
        """Render for prompt injection. Only ever called on resolved entries."""
        if not self.is_resolved:
            raise ValueError(
                "an unresolved entry has no lesson; injecting one would leak a "
                "not-yet-known outcome into a future decision"
            )
        outcome = (
            f"{self.realised_return:+.2%}" if self.realised_return is not None else "unknown"
        )
        head = (
            f"[{self.ts_decision.to_iso()[:10]} {self.instrument_id} "
            f"{self.direction} @ {self.conviction:.2f} -> {outcome} "
            f"({self.attribution.value})]"
        )
        # The attribution travels with the outcome, always. A lesson rendered as a
        # bare "LONG -> -2.1%" invites exactly one reading, and it is usually the
        # wrong one (V-04).
        lesson = render_model_text(self.reflection, author="reflection") or "(none)"
        if not full:
            return f"{head} {lesson}"
        return (
            f"{head}\n  rationale: {self.rationale}"
            f"\n  cause: {self.attribution_rationale or 'not attributed'}"
            f"\n  lesson: {lesson}"
        )


class DecisionJournal:
    """Append-only journal with a two-phase outcome protocol."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._entries: dict[DecisionId, JournalEntry] = {}
        self._order: list[DecisionId] = []
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self.load()

    # --- phase A --------------------------------------------------------------------
    def record(self, record: DecisionRecord) -> JournalEntry:
        """Append a decision as PENDING. Idempotent on decision id."""
        existing = self._entries.get(record.decision_id)
        if existing is not None:
            return existing

        decision = record.decision
        entry = JournalEntry(
            decision_id=record.decision_id,
            instrument_id=record.instrument_id,
            strategy_id=record.strategy_id,
            ts_decision=record.ts_decision,
            direction=decision.direction.value if decision else "FLAT",
            conviction=decision.conviction if decision else 0.0,
            used_advisory=decision.used_advisory if decision else False,
            rationale=decision.rationale if decision else "",
            score_breakdown=dict(decision.provenance.score_breakdown) if decision else {},
        )
        self._entries[entry.decision_id] = entry
        self._order.append(entry.decision_id)
        return entry

    # --- phase B --------------------------------------------------------------------
    def resolve(
        self,
        decision_id: DecisionId,
        *,
        ts_resolved: UnixNanos,
        realised_pnl: Decimal,
        realised_return: float,
        holding_ns: int,
        reflection: str = "",
        evidence: OutcomeEvidence | None = None,
    ) -> JournalEntry | None:
        """Attach the realised outcome and transition to RESOLVED.

        ``evidence`` drives failure-mode attribution. Omitting it does not produce
        a default of "the decision was wrong" — it produces ``UNATTRIBUTED``, which
        is excluded from training labels and from calibration. An unexplained loss
        is not a lesson (V-04).

        The reflection is truncated rather than rejected: memory that grows without
        bound consumes the context window it exists to enrich, and a slightly clipped
        lesson is better than a lost one.
        """
        entry = self._entries.get(decision_id)
        if entry is None or entry.state is not OutcomeState.PENDING:
            return None
        entry.state = OutcomeState.RESOLVED
        entry.ts_resolved = ts_resolved
        entry.realised_pnl = realised_pnl
        entry.realised_return = realised_return
        entry.holding_ns = holding_ns
        entry.reflection = sanitize_model_text(
            reflection, max_chars=MAX_REFLECTION_CHARS
        )
        entry.evidence = evidence
        entry.attribution, entry.attribution_rationale = attribute_outcome(
            realised_return, evidence
        )
        return entry

    def abandon(self, decision_id: DecisionId, reason: str) -> JournalEntry | None:
        """Mark an outcome permanently unknowable, so it never resolves by accident."""
        entry = self._entries.get(decision_id)
        if entry is None or entry.state is not OutcomeState.PENDING:
            return None
        entry.state = OutcomeState.ABANDONED
        entry.reflection = sanitize_model_text(
            f"abandoned: {reason}", max_chars=MAX_REFLECTION_CHARS
        )
        return entry

    # --- reads -----------------------------------------------------------------------
    def pending(self, instrument_id: InstrumentId | None = None) -> tuple[JournalEntry, ...]:
        return tuple(
            e
            for e in self._iter()
            if e.state is OutcomeState.PENDING
            and (instrument_id is None or e.instrument_id == instrument_id)
        )

    def resolved(self, instrument_id: InstrumentId | None = None) -> tuple[JournalEntry, ...]:
        return tuple(
            e
            for e in self._iter()
            if e.is_resolved and (instrument_id is None or e.instrument_id == instrument_id)
        )

    def get(self, decision_id: DecisionId) -> JournalEntry | None:
        return self._entries.get(decision_id)

    def _iter(self) -> Iterator[JournalEntry]:
        for decision_id in self._order:
            yield self._entries[decision_id]

    def context_for(
        self, instrument_id: InstrumentId, *, n_same: int = 5, n_cross: int = 3
    ) -> str:
        """Build prompt context from **resolved entries only**.

        Split by relevance: full detail for the same instrument, reflections only for
        others. Specific history where it applies; generalised lessons where it does
        not.
        """
        resolved = list(self.resolved())
        if not resolved:
            return ""

        same: list[JournalEntry] = []
        cross: list[JournalEntry] = []
        for entry in reversed(resolved):
            if entry.instrument_id == instrument_id:
                if len(same) < n_same:
                    same.append(entry)
            elif len(cross) < n_cross:
                cross.append(entry)
            if len(same) >= n_same and len(cross) >= n_cross:
                break

        parts: list[str] = []
        if same:
            parts.append(f"Resolved decisions on {instrument_id} (most recent first):")
            parts.extend(e.format_lesson(full=True) for e in same)
        if cross:
            parts.append("Lessons from other instruments:")
            parts.extend(e.format_lesson(full=False) for e in cross)
        return "\n\n".join(parts)

    def training_labels(
        self, *, min_entries: int = 30
    ) -> tuple[tuple[dict[str, float], float], ...]:
        """Supervised labels from resolved, decision-attributable outcomes only.

        Returns ``()`` below ``min_entries``: a model fitted on a handful of
        outcomes has learned the noise, and returning a tiny dataset invites exactly
        that.

        Outcomes caused by execution, data, model health, regime breaks or plain
        variance are excluded. They are real events worth reviewing, but fitting a
        decision model to them teaches it to avoid the market conditions in which
        the *plumbing* failed (V-04).
        """
        rows = [
            (dict(e.score_breakdown), e.realised_return)
            for e in self.resolved()
            if e.realised_return is not None
            and e.score_breakdown
            and e.tests_the_decision_rule
        ]
        if len(rows) < min_entries:
            return ()
        return tuple(rows)

    def calibration(self) -> dict[str, Any]:
        """Whether conviction means anything.

        Buckets resolved decisions by conviction and reports the hit rate in each.
        A model whose high-conviction calls are no better than its low-conviction
        ones is telling you its confidence is noise.
        """
        buckets: dict[str, list[bool]] = {"0.0-0.3": [], "0.3-0.6": [], "0.6-1.0": []}
        excluded: dict[str, int] = {}
        for entry in self.resolved():
            correct = entry.was_correct
            if correct is None:
                excluded["no_direction_or_return"] = (
                    excluded.get("no_direction_or_return", 0) + 1
                )
                continue
            # Conviction is a claim about the decision, so only outcomes that
            # tested the decision can score it. The exclusions are reported rather
            # than swallowed: an empty calibration table because nothing was
            # attributed looks identical to one because nothing was decided.
            if not entry.tests_the_decision_rule:
                excluded[entry.attribution.value] = excluded.get(entry.attribution.value, 0) + 1
                continue
            key = (
                "0.0-0.3"
                if entry.conviction < 0.3
                else ("0.3-0.6" if entry.conviction < 0.6 else "0.6-1.0")
            )
            buckets[key].append(correct)
        return {
            "buckets": {
                bucket: {
                    "count": len(values),
                    "hit_rate": round(sum(values) / len(values), 4) if values else None,
                }
                for bucket, values in buckets.items()
            },
            "scored": sum(len(v) for v in buckets.values()),
            "excluded": excluded,
        }

    def stats(self) -> dict[str, Any]:
        resolved = self.resolved()
        with_advisory = [e for e in resolved if e.used_advisory]
        without = [e for e in resolved if not e.used_advisory]

        def mean_return(entries: Sequence[JournalEntry]) -> float | None:
            values = [e.realised_return for e in entries if e.realised_return is not None]
            return round(sum(values) / len(values), 6) if values else None

        return {
            "total": len(self._order),
            "pending": len(self.pending()),
            "resolved": len(resolved),
            "abandoned": sum(1 for e in self._iter() if e.state is OutcomeState.ABANDONED),
            "calibration": self.calibration(),
            # The comparison that decides whether the AI plane earns its place.
            "mean_return_with_advisory": mean_return(with_advisory),
            "mean_return_without_advisory": mean_return(without),
        }

    # --- persistence -------------------------------------------------------------------
    def persist(self) -> int:
        if self._path is None:
            raise ValueError("journal has no path; construct with one to persist")
        with self._path.open("w", encoding="utf-8") as handle:
            for entry in self._iter():
                handle.write(json.dumps(entry.to_dict()) + "\n")
        return len(self._order)

    def load(self) -> int:
        if self._path is None or not self._path.exists():
            return 0
        self._entries.clear()
        self._order.clear()
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = JournalEntry.from_dict(json.loads(line))
            self._entries[entry.decision_id] = entry
            self._order.append(entry.decision_id)
        return len(self._order)

    def __len__(self) -> int:
        return len(self._order)
