"""The decision engine — deterministic multi-source scoring (Phase 6).

Combines technical signals, statistical signals, ML predictions, AI research,
market regime, liquidity, volatility, and portfolio exposure into one score.

**AI output is never sufficient by itself.** Two structural rules enforce it:

1. The advisory component's weight is capped, and a configuration that lets it
   exceed the cap is refused at construction. The AI cannot be the majority of a
   decision.

2. ``require_deterministic_support``: a directional decision requires the
   *deterministic* components (signal, model, regime, liquidity) to point the same
   way. An advisory can strengthen or weaken a view the deterministic layer already
   holds; it cannot create one.

Scoring is arithmetic, fully recorded in ``score_breakdown``, so any decision can
be re-derived from its inputs months later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, ClassVar

from core.domain.advisory import AdvisoryPacket
from core.domain.enums import RegimeState, SignalDirection
from core.domain.identifiers import DecisionId, InstrumentId, StrategyId, derive_id
from core.domain.market import MarketSnapshot
from core.domain.portfolio import Portfolio
from core.domain.primitives import UnixNanos
from core.domain.trading import DecisionProvenance, Prediction, Signal, StrategyDecision

__all__ = ["DecisionEngine", "ScoreWeights"]


@dataclass(frozen=True, slots=True)
class ScoreWeights:
    """Component weights. The advisory weight is hard-capped."""

    signal: float = 0.35
    model: float = 0.20
    regime: float = 0.15
    liquidity: float = 0.10
    risk: float = 0.10
    advisory: float = 0.10

    # A hard ceiling on how much of a decision AI output may ever be.
    MAX_ADVISORY_WEIGHT: ClassVar[float] = 0.25

    def __post_init__(self) -> None:
        for name in ("signal", "model", "regime", "liquidity", "risk", "advisory"):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} weight must not be negative")
        if self.advisory > self.MAX_ADVISORY_WEIGHT:
            raise ValueError(
                f"advisory weight {self.advisory} exceeds the hard cap "
                f"{self.MAX_ADVISORY_WEIGHT}. AI output is never sufficient by itself; "
                "a configuration that lets it dominate is not supported."
            )
        if self.total <= 0:
            raise ValueError("at least one weight must be positive")
        deterministic = self.signal + self.model + self.regime + self.liquidity
        if deterministic <= self.advisory:
            raise ValueError(
                f"deterministic weight {deterministic} must exceed advisory weight "
                f"{self.advisory}"
            )

    @property
    def total(self) -> float:
        return self.signal + self.model + self.regime + self.liquidity + self.risk + self.advisory


@dataclass
class DecisionEngine:
    """Scores a candidate decision from all available evidence."""

    strategy_id: StrategyId
    weights: ScoreWeights = field(default_factory=ScoreWeights)
    entry_threshold: float = 0.25
    require_deterministic_support: bool = True
    max_liquidity_participation: Decimal = Decimal("0.20")

    def decide(
        self,
        *,
        instrument_id: InstrumentId,
        as_of: UnixNanos,
        snapshot: MarketSnapshot,
        portfolio: Portfolio,
        signals: tuple[Signal, ...] = (),
        predictions: tuple[Prediction, ...] = (),
        advisory: AdvisoryPacket | None = None,
        regime: RegimeState = RegimeState.NORMAL,
        volatility: float | None = None,
        exposure_limit: Decimal | None = None,
    ) -> StrategyDecision:
        """Produce a scored decision. Deterministic given identical inputs."""
        breakdown: dict[str, float] = {}

        signal_score = self._signal_score(signals, as_of)
        model_score = self._model_score(predictions, as_of)
        regime_score = self._regime_score(regime)
        liquidity_score = self._liquidity_score(snapshot)
        risk_score = self._risk_score(portfolio, instrument_id, exposure_limit, volatility)
        advisory_score = self._advisory_score(advisory, as_of, instrument_id)

        breakdown.update(
            {
                "signal": round(signal_score, 6),
                "model": round(model_score, 6),
                "regime": round(regime_score, 6),
                "liquidity": round(liquidity_score, 6),
                "risk": round(risk_score, 6),
                "advisory": round(advisory_score, 6),
            }
        )

        # Directional components carry a sign; gating components (regime, liquidity,
        # risk) are non-negative multipliers, so poor conditions can only shrink a
        # position, never create or invert one.
        directional = (
            self.weights.signal * signal_score
            + self.weights.model * model_score
            + self.weights.advisory * advisory_score
        )
        gate = (
            self.weights.regime * regime_score
            + self.weights.liquidity * liquidity_score
            + self.weights.risk * risk_score
        )
        gate_weight = self.weights.regime + self.weights.liquidity + self.weights.risk
        gate_factor = gate / gate_weight if gate_weight > 0 else 1.0

        directional_weight = self.weights.signal + self.weights.model + self.weights.advisory
        raw = directional / directional_weight if directional_weight > 0 else 0.0
        final = raw * gate_factor

        breakdown["gate_factor"] = round(gate_factor, 6)
        breakdown["raw_directional"] = round(raw, 6)
        breakdown["final"] = round(final, 6)

        direction, conviction, rationale = self._resolve(
            final, signal_score, model_score, regime_score, liquidity_score, advisory_score
        )
        breakdown["conviction"] = round(conviction, 6)

        used_advisory = (
            advisory is not None
            and advisory_score != 0.0
            and direction is not SignalDirection.FLAT
        )

        return StrategyDecision(
            decision_id=DecisionId(
                derive_id("decision", self.strategy_id, instrument_id, int(as_of), direction.value)
            ),
            strategy_id=self.strategy_id,
            instrument_id=instrument_id,
            direction=direction,
            conviction=conviction,
            ts_decision=as_of,
            provenance=DecisionProvenance(
                signal_ids=tuple(s.signal_id for s in signals),
                prediction_ids=tuple(p.prediction_id for p in predictions),
                advisory_ids=(advisory.advisory_id,) if used_advisory and advisory else (),
                score_breakdown=breakdown,
            ),
            rationale=rationale,
            used_advisory=used_advisory,
        )

    # --- components -------------------------------------------------------------------
    @staticmethod
    def _signal_score(signals: tuple[Signal, ...], as_of: UnixNanos) -> float:
        """Strength-weighted mean of available signals, in [-1, 1].

        Only signals available at ``as_of`` and past warm-up count. This is the
        point-in-time gate applied one more time at the decision boundary.
        """
        usable = [
            s for s in signals if s.warmup_satisfied and int(s.ts_available) <= int(as_of)
        ]
        if not usable:
            return 0.0
        return max(-1.0, min(1.0, sum(s.signed_strength for s in usable) / len(usable)))

    @staticmethod
    def _model_score(predictions: tuple[Prediction, ...], as_of: UnixNanos) -> float:
        """Confidence-weighted mean predicted return, squashed to [-1, 1]."""
        usable = [p for p in predictions if int(p.ts_inference) <= int(as_of)]
        if not usable:
            return 0.0
        weight = sum(p.confidence for p in usable)
        if weight <= 0:
            return 0.0
        weighted = sum(p.value * p.confidence for p in usable) / weight
        # A 2% predicted move saturates the component; beyond that adds nothing, so
        # one extreme prediction cannot dominate the score.
        return max(-1.0, min(1.0, weighted / 0.02))

    @staticmethod
    def _regime_score(regime: RegimeState) -> float:
        """A non-negative gate. Stress shrinks positions; it never creates them."""
        return {
            RegimeState.NORMAL: 1.0,
            RegimeState.ELEVATED: 0.5,
            RegimeState.EXTREME: 0.0,
        }[regime]

    def _liquidity_score(self, snapshot: MarketSnapshot) -> float:
        """A non-negative gate from spread and depth."""
        if not snapshot.is_tradeable:
            return 0.0
        book = snapshot.book
        if book is None or book.spread_bps is None:
            return 0.5  # tradeable but unmeasurable: neither reward nor punish
        spread = float(book.spread_bps)
        # 10bps or tighter is full marks; 100bps or wider is zero.
        return max(0.0, min(1.0, (100.0 - spread) / 90.0))

    def _risk_score(
        self,
        portfolio: Portfolio,
        instrument_id: InstrumentId,
        exposure_limit: Decimal | None,
        volatility: float | None,
    ) -> float:
        """A non-negative gate from remaining exposure headroom and volatility."""
        score = 1.0
        if exposure_limit is not None and exposure_limit > 0:
            used = portfolio.exposure_for(instrument_id)
            headroom = max(Decimal(0), exposure_limit - used) / exposure_limit
            score *= float(headroom)
        if volatility is not None and volatility > 0:
            # Above 5% per-period volatility the gate closes progressively.
            score *= max(0.0, min(1.0, 0.05 / volatility))
        return max(0.0, min(1.0, score))

    def _advisory_score(
        self, advisory: AdvisoryPacket | None, as_of: UnixNanos, instrument_id: InstrumentId
    ) -> float:
        """Signed conviction from a fresh, matching advisory. Zero otherwise."""
        if advisory is None or advisory.instrument_id != instrument_id:
            return 0.0
        if not advisory.is_fresh_at(as_of) or advisory.degraded:
            return 0.0
        return max(-1.0, min(1.0, advisory.signed_conviction))

    def _resolve(
        self,
        final: float,
        signal_score: float,
        model_score: float,
        regime_score: float,
        liquidity_score: float,
        advisory_score: float,
    ) -> tuple[SignalDirection, float, str]:
        if abs(final) < self.entry_threshold:
            return (
                SignalDirection.FLAT,
                0.0,
                f"composite score {final:+.4f} below entry threshold {self.entry_threshold}",
            )

        direction = SignalDirection.LONG if final > 0 else SignalDirection.SHORT

        if self.require_deterministic_support:
            deterministic = signal_score + model_score
            if deterministic == 0.0 or (deterministic > 0) != (final > 0):
                # The advisory is the only thing pointing this way. An advisory may
                # modulate a deterministic view; it may not create one.
                return (
                    SignalDirection.FLAT,
                    0.0,
                    (
                        f"composite {final:+.4f} lacks deterministic support "
                        f"(signal {signal_score:+.3f}, model {model_score:+.3f}); "
                        "AI output is not sufficient by itself"
                    ),
                )
            if regime_score == 0.0 or liquidity_score == 0.0:
                return (
                    SignalDirection.FLAT,
                    0.0,
                    f"gated: regime {regime_score:.2f}, liquidity {liquidity_score:.2f}",
                )

        conviction = min(1.0, abs(final))
        rationale = (
            f"{direction.value} at {conviction:.3f}: signal {signal_score:+.3f}, "
            f"model {model_score:+.3f}, advisory {advisory_score:+.3f}, "
            f"regime {regime_score:.2f}, liquidity {liquidity_score:.2f}"
        )
        return direction, conviction, rationale

    def stats(self) -> dict[str, Any]:
        return {
            "strategy_id": str(self.strategy_id),
            "weights": {
                "signal": self.weights.signal,
                "model": self.weights.model,
                "regime": self.weights.regime,
                "liquidity": self.weights.liquidity,
                "risk": self.weights.risk,
                "advisory": self.weights.advisory,
            },
            "advisory_weight_cap": ScoreWeights.MAX_ADVISORY_WEIGHT,
            "entry_threshold": self.entry_threshold,
            "require_deterministic_support": self.require_deterministic_support,
        }
