"""Reference strategies.

These exist to exercise the machinery end to end, not as trading advice. No claim
is made about their performance; they are deliberately simple and well-understood
so that a failure in a test points at the platform rather than at the strategy.
"""

from __future__ import annotations

from core.domain.enums import SignalDirection
from research.features.store import FeatureDefinition, FeatureSet
from research.indicators import EMA, RSI, SMA, Momentum, RealizedVolatility
from research.strategies.base import Strategy, StrategyContext

__all__ = ["BuyAndHold", "EMACrossStrategy", "RSIMeanReversionStrategy", "build_default_features"]


def build_default_features(*, fast: int = 12, slow: int = 26) -> FeatureSet:
    return FeatureSet(
        feature_set_id="default",
        version="1",
        definitions=[
            FeatureDefinition("ema_fast", EMA(fast)),
            FeatureDefinition("ema_slow", EMA(slow)),
            FeatureDefinition("sma_50", SMA(50)),
            FeatureDefinition("rsi_14", RSI(14)),
            FeatureDefinition("mom_10", Momentum(10)),
            FeatureDefinition("rvol_20", RealizedVolatility(20)),
        ],
    )


class EMACrossStrategy(Strategy):
    """Long when the fast EMA is above the slow EMA, flat otherwise.

    Conviction scales with the normalised separation between the two averages,
    capped so that a single extreme reading cannot saturate it.
    """

    def __init__(
        self,
        strategy_id: str = "ema_cross-v1",
        *,
        fast: int = 12,
        slow: int = 26,
        allow_short: bool = False,
        min_conviction: float = 0.1,
    ) -> None:
        super().__init__(
            strategy_id, build_default_features(fast=fast, slow=slow),
            min_conviction=min_conviction,
        )
        self.allow_short = allow_short

    def decide_baseline(self, ctx: StrategyContext) -> tuple[SignalDirection, float, str]:
        if not ctx.has_usable_features or ctx.features is None:
            return SignalDirection.FLAT, 0.0, "features unavailable or warm-up unmet"

        fast = ctx.features.get("ema_fast")
        slow = ctx.features.get("ema_slow")
        if slow == 0 or fast != fast or slow != slow:  # NaN-safe
            return SignalDirection.FLAT, 0.0, "invalid EMA values"

        separation = (fast - slow) / abs(slow)
        # 2% separation maps to full conviction; beyond that adds nothing, so one
        # outlier bar cannot dominate.
        conviction = min(1.0, abs(separation) / 0.02)

        if separation > 0:
            return SignalDirection.LONG, conviction, f"ema_fast above ema_slow by {separation:.4%}"
        if separation < 0 and self.allow_short:
            return SignalDirection.SHORT, conviction, f"ema_fast below ema_slow by {separation:.4%}"
        return SignalDirection.FLAT, 0.0, f"no long signal (separation {separation:.4%})"


class RSIMeanReversionStrategy(Strategy):
    """Long when RSI is oversold, exit when it normalises."""

    def __init__(
        self,
        strategy_id: str = "rsi_reversion-v1",
        *,
        period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
        allow_short: bool = False,
        min_conviction: float = 0.1,
    ) -> None:
        feature_set = FeatureSet(
            feature_set_id="rsi_reversion",
            version="1",
            definitions=[
                FeatureDefinition("rsi", RSI(period)),
                FeatureDefinition("rvol_20", RealizedVolatility(20)),
            ],
        )
        super().__init__(strategy_id, feature_set, min_conviction=min_conviction)
        self.oversold = oversold
        self.overbought = overbought
        self.allow_short = allow_short

    def decide_baseline(self, ctx: StrategyContext) -> tuple[SignalDirection, float, str]:
        if not ctx.has_usable_features or ctx.features is None:
            return SignalDirection.FLAT, 0.0, "features unavailable or warm-up unmet"
        value = ctx.features.get("rsi")
        if value != value:
            return SignalDirection.FLAT, 0.0, "invalid RSI"
        if value <= self.oversold:
            conviction = min(1.0, (self.oversold - value) / self.oversold)
            return SignalDirection.LONG, max(conviction, 0.2), f"RSI {value:.1f} oversold"
        if value >= self.overbought and self.allow_short:
            conviction = min(1.0, (value - self.overbought) / (100.0 - self.overbought))
            return SignalDirection.SHORT, max(conviction, 0.2), f"RSI {value:.1f} overbought"
        return SignalDirection.FLAT, 0.0, f"RSI {value:.1f} in neutral band"


class BuyAndHold(Strategy):
    """The reference baseline every result should be compared against.

    A strategy that does not beat this on a risk-adjusted basis has not earned its
    complexity, and having it in the codebase makes that comparison the default
    rather than an afterthought.
    """

    def __init__(self, strategy_id: str = "buy_and_hold-v1") -> None:
        super().__init__(
            strategy_id,
            FeatureSet("buy_and_hold", [FeatureDefinition("sma_5", SMA(5))], version="1"),
            min_conviction=0.0,
        )

    def decide_baseline(self, ctx: StrategyContext) -> tuple[SignalDirection, float, str]:
        if not ctx.has_usable_features:
            return SignalDirection.FLAT, 0.0, "warm-up unmet"
        return SignalDirection.LONG, 1.0, "buy and hold"
