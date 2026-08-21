"""Strategy base (Ring 3).

A strategy is a **deterministic** function of market state, features, and an
optional advisory. It emits ``StrategyDecision`` — a direction and a conviction —
and never an order. Sizing is a separate component (ADR-018) and execution is two
rings further in.

Two hard rules, both checked by tests rather than left to convention:

1. **The deterministic baseline is mandatory.** ``decide_baseline`` must produce a
   valid decision with no advisory at all. A strategy that cannot state what it does
   without AI input does not ship (ADR-010).
2. **Advisory influence is bounded.** ``apply_advisory`` may adjust conviction
   within a declared band; it can never flip a FLAT baseline into a position or
   invert a direction. AI may express caution freely and enthusiasm only within a
   fence.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from core.domain.advisory import AdvisoryPacket
from core.domain.enums import SignalDirection
from core.domain.identifiers import DecisionId, InstrumentId, StrategyId, derive_id
from core.domain.market import MarketSnapshot
from core.domain.primitives import UnixNanos
from core.domain.trading import DecisionProvenance, Signal, StrategyDecision
from research.features.store import FeatureSet, FeatureVector

__all__ = ["Strategy", "StrategyContext"]


@dataclass(frozen=True, slots=True)
class StrategyContext:
    """Everything a strategy may read at one decision point.

    Deliberately narrow. A strategy cannot reach the venue, the order book beyond
    this snapshot, the risk engine, or the portfolio's cash — it sees market state
    and features, and it returns a view.
    """

    instrument_id: InstrumentId
    as_of: UnixNanos
    snapshot: MarketSnapshot
    features: FeatureVector | None
    advisory: AdvisoryPacket | None = None
    history: Sequence[FeatureVector] = ()

    @property
    def has_usable_features(self) -> bool:
        return self.features is not None and self.features.warmup_satisfied

    @property
    def has_fresh_advisory(self) -> bool:
        return self.advisory is not None and self.advisory.is_fresh_at(self.as_of)


class Strategy(ABC):
    """Base class for deterministic strategies."""

    def __init__(
        self,
        strategy_id: StrategyId | str,
        feature_set: FeatureSet,
        *,
        min_conviction: float = 0.1,
        advisory_band: tuple[float, float] = (0.5, 1.0),
    ) -> None:
        self.strategy_id = StrategyId(str(strategy_id))
        self.feature_set = feature_set
        self.min_conviction = min_conviction
        low, high = advisory_band
        if not 0.0 <= low <= high:
            raise ValueError(f"advisory band must satisfy 0 <= low <= high, got {advisory_band}")
        self.advisory_band = (low, high)

    @property
    def warmup_bars(self) -> int:
        return self.feature_set.warmup_bars

    @abstractmethod
    def decide_baseline(self, ctx: StrategyContext) -> tuple[SignalDirection, float, str]:
        """The deterministic decision. Returns ``(direction, conviction, rationale)``.

        **Must not read** ``ctx.advisory``. This is what the ablation test checks.
        """

    def apply_advisory(
        self, direction: SignalDirection, conviction: float, advisory: AdvisoryPacket
    ) -> tuple[float, str]:
        """Scale conviction by an advisory, within the declared band.

        The default is deliberately conservative and asymmetric:

        * An advisory **agreeing** with the baseline scales conviction up to at most
          ``band_high`` — it cannot manufacture conviction the baseline lacked.
        * An advisory **disagreeing** scales down to at most ``band_low`` — caution
          is permitted freely.
        * An advisory can never change ``direction``. Only the baseline decides that.
        """
        low, high = self.advisory_band
        agreement = advisory.view.sign == direction.sign
        if advisory.view.sign == 0:
            scale = 1.0
        elif agreement:
            scale = 1.0 + (high - 1.0) * advisory.conviction
        else:
            scale = 1.0 - (1.0 - low) * advisory.conviction
        adjusted = max(0.0, min(1.0, conviction * scale))
        note = (
            f"advisory {advisory.view.value} (conviction {advisory.conviction:.2f}) "
            f"{'reinforced' if agreement else 'tempered'} baseline: "
            f"{conviction:.3f} -> {adjusted:.3f}"
        )
        return adjusted, note

    def decide(self, ctx: StrategyContext) -> StrategyDecision:
        """Produce the decision. The only entry point the engine calls."""
        direction, conviction, rationale = self.decide_baseline(ctx)
        used_advisory = False
        breakdown: dict[str, float] = {"baseline": conviction}

        # An advisory may only modulate an existing view. A FLAT baseline stays flat:
        # the AI plane cannot open a position the deterministic logic did not want.
        if (
            ctx.has_fresh_advisory
            and direction is not SignalDirection.FLAT
            and ctx.advisory is not None
        ):
            conviction, note = self.apply_advisory(direction, conviction, ctx.advisory)
            rationale = f"{rationale} | {note}"
            used_advisory = True
            breakdown["advisory"] = ctx.advisory.signed_conviction
            breakdown["after_advisory"] = conviction

        if conviction < self.min_conviction:
            direction = SignalDirection.FLAT
            conviction = 0.0
            rationale = f"{rationale} | below min_conviction {self.min_conviction}"

        return StrategyDecision(
            decision_id=DecisionId(
                derive_id(
                    "decision", self.strategy_id, ctx.instrument_id, int(ctx.as_of), direction.value
                )
            ),
            strategy_id=self.strategy_id,
            instrument_id=ctx.instrument_id,
            direction=direction,
            conviction=conviction,
            ts_decision=ctx.as_of,
            provenance=DecisionProvenance(
                advisory_ids=(ctx.advisory.advisory_id,) if used_advisory and ctx.advisory else (),
                feature_set_version=self.feature_set.version,
                score_breakdown=breakdown,
            ),
            rationale=rationale,
            used_advisory=used_advisory,
        )

    def make_signal(self, ctx: StrategyContext, decision: StrategyDecision) -> Signal:
        """Expose the decision as a Signal for the decision engine to score."""
        ts_available = (
            ctx.features.ts_available if ctx.features is not None else ctx.as_of
        )
        return Signal(
            signal_id=derive_id("signal", self.strategy_id, ctx.instrument_id, int(ctx.as_of)),
            instrument_id=ctx.instrument_id,
            strategy_id=self.strategy_id,
            direction=decision.direction,
            strength=decision.conviction,
            ts_event=ctx.features.ts_event if ctx.features is not None else ctx.as_of,
            ts_available=ts_available,
            feature_snapshot=dict(ctx.features.values) if ctx.features else {},
            warmup_satisfied=ctx.has_usable_features,
        )
