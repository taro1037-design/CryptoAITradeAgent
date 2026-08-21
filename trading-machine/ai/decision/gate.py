"""Gate A — the advisory gate.

Everything the AI plane emits crosses this before any deterministic component sees
it. Gate A validates *shape and provenance*; it does not know about money. That is
Gate B's job, and keeping them separate is what makes each independently testable.

**Rejection is normal operation, not an error.** The rejection rate is a monitored
quality signal for the AI plane, and a rejected advisory simply means the strategy
runs its deterministic baseline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum, unique
from typing import Any

from core.domain.advisory import AdvisoryPacket
from core.domain.enums import AdvisoryView
from core.domain.primitives import UnixNanos
from core.events import Event, EventType, MessageBus, Severity

__all__ = ["AdvisoryGate", "GateResult", "RejectionReason"]


@unique
class RejectionReason(StrEnum):
    EXPIRED = "EXPIRED"
    NOT_YET_VALID = "NOT_YET_VALID"
    MISSING_PROVENANCE = "MISSING_PROVENANCE"
    UNRESOLVED_CITATION = "UNRESOLVED_CITATION"
    NO_CITATIONS = "NO_CITATIONS"
    BELOW_CONFIDENCE_FLOOR = "BELOW_CONFIDENCE_FLOOR"
    DEGRADED = "DEGRADED"
    INSTRUMENT_MISMATCH = "INSTRUMENT_MISMATCH"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    RATE_EXCEEDED = "RATE_EXCEEDED"
    SELF_CONTRADICTORY = "SELF_CONTRADICTORY"


@dataclass(frozen=True, slots=True)
class GateResult:
    accepted: bool
    advisory: AdvisoryPacket | None
    reason: RejectionReason | None = None
    detail: str = ""

    @property
    def usable(self) -> AdvisoryPacket | None:
        """The advisory, or None. A strategy handling None runs its baseline."""
        return self.advisory if self.accepted else None


@dataclass
class AdvisoryGate:
    """Validates advisories before any deterministic component reads them."""

    min_conviction: float = 0.3
    require_citations: bool = True
    max_cost_per_period: Decimal = Decimal(10)
    max_advisories_per_period: int = 100
    bus: MessageBus | None = None

    accepted_count: int = 0
    rejected_count: int = 0
    rejections: dict[RejectionReason, int] = field(default_factory=dict)
    _period_cost: Decimal = field(default=Decimal(0), repr=False)
    _period_count: int = field(default=0, repr=False)

    def reset_period(self) -> None:
        self._period_cost = Decimal(0)
        self._period_count = 0

    def record_cost(self, cost: Decimal) -> None:
        self._period_cost += cost

    def validate(
        self,
        advisory: AdvisoryPacket | None,
        *,
        as_of: UnixNanos,
        expected_instrument: Any = None,
        known_evidence_ids: Sequence[str] | None = None,
    ) -> GateResult:
        """Validate one advisory. Never raises."""
        if advisory is None:
            return self._reject(None, RejectionReason.DEGRADED, "no advisory produced")

        # --- budget and rate (checked first: cheapest, and they gate everything) ---
        if self._period_cost > self.max_cost_per_period:
            return self._reject(
                advisory,
                RejectionReason.BUDGET_EXCEEDED,
                f"period cost {self._period_cost} exceeds {self.max_cost_per_period}",
            )
        if self._period_count >= self.max_advisories_per_period:
            return self._reject(
                advisory,
                RejectionReason.RATE_EXCEEDED,
                f"{self._period_count} advisories this period",
            )

        # --- freshness: a stale view is worse than no view -------------------------
        if int(as_of) >= int(advisory.valid_until):
            return self._reject(
                advisory,
                RejectionReason.EXPIRED,
                f"expired at {advisory.valid_until.to_iso()}, now {as_of.to_iso()}",
            )
        if int(as_of) < int(advisory.produced_at):
            return self._reject(
                advisory, RejectionReason.NOT_YET_VALID, "produced in the future"
            )

        # --- provenance -------------------------------------------------------------
        if not advisory.produced_by.strip():
            return self._reject(
                advisory, RejectionReason.MISSING_PROVENANCE, "no producer recorded"
            )
        if expected_instrument is not None and advisory.instrument_id != expected_instrument:
            return self._reject(
                advisory,
                RejectionReason.INSTRUMENT_MISMATCH,
                f"advisory is for {advisory.instrument_id}, expected {expected_instrument}",
            )

        # --- degraded ----------------------------------------------------------------
        if advisory.degraded:
            return self._reject(
                advisory, RejectionReason.DEGRADED, "produced by a degraded panel"
            )

        # --- neutral views pass through, carrying no influence ----------------------
        if advisory.view is AdvisoryView.NEUTRAL:
            return self._accept(advisory)

        # --- citations ----------------------------------------------------------------
        if self.require_citations:
            if not advisory.citations:
                return self._reject(
                    advisory, RejectionReason.NO_CITATIONS, "directional view with no citations"
                )
            if known_evidence_ids is not None:
                known = set(known_evidence_ids)
                unresolved = [c.ref_id for c in advisory.citations if c.ref_id not in known]
                if unresolved:
                    # An unresolvable citation turns "the model made it up" from an
                    # unfalsifiable worry into a mechanical finding.
                    return self._reject(
                        advisory,
                        RejectionReason.UNRESOLVED_CITATION,
                        f"citations do not resolve: {unresolved}",
                    )

        # --- self-consistency ----------------------------------------------------------
        healthy = [r for r in advisory.reports if not r.degraded]
        if healthy:
            agreeing = sum(1 for r in healthy if r.view.sign == advisory.view.sign)
            if agreeing == 0:
                return self._reject(
                    advisory,
                    RejectionReason.SELF_CONTRADICTORY,
                    "no constituent report supports the synthesised view",
                )

        # --- confidence floor ------------------------------------------------------------
        if advisory.conviction < self.min_conviction:
            return self._reject(
                advisory,
                RejectionReason.BELOW_CONFIDENCE_FLOOR,
                f"conviction {advisory.conviction:.3f} below floor {self.min_conviction}",
            )

        return self._accept(advisory)

    def _accept(self, advisory: AdvisoryPacket) -> GateResult:
        self.accepted_count += 1
        self._period_count += 1
        return GateResult(accepted=True, advisory=advisory)

    def _reject(
        self, advisory: AdvisoryPacket | None, reason: RejectionReason, detail: str
    ) -> GateResult:
        self.rejected_count += 1
        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        if self.bus is not None and advisory is not None:
            self.bus.publish(
                Event.create(
                    EventType.ADVISORY_REJECTED,
                    timestamp=advisory.produced_at,
                    source="advisory_gate",
                    correlation_id=str(advisory.advisory_id),
                    payload={
                        "advisory_id": str(advisory.advisory_id),
                        "instrument": str(advisory.instrument_id),
                        "reason": reason.value,
                        "detail": detail,
                    },
                    severity=Severity.INFO,
                )
            )
        return GateResult(accepted=False, advisory=None, reason=reason, detail=detail)

    def stats(self) -> dict[str, Any]:
        total = self.accepted_count + self.rejected_count
        return {
            "accepted": self.accepted_count,
            "rejected": self.rejected_count,
            "acceptance_rate": round(self.accepted_count / total, 4) if total else 0.0,
            "rejections_by_reason": {k.value: v for k, v in sorted(
                self.rejections.items(), key=lambda kv: -kv[1]
            )},
            "period_cost": str(self._period_cost),
        }
