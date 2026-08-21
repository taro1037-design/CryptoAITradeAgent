"""Position sizing (ADR-018).

The strategy decides direction and conviction; the **Sizer** decides quantity.
These are different problems with different failure modes: a strategy with a good
edge and bad sizing loses money, and you cannot diagnose that if they are one
function.

A sizer is an *allocation policy*, not a risk control. Its output is then validated
by the risk engine, which may reduce it further. Confusing the two produces a system
where the only thing preventing an oversized order is the correctness of a formula.

Rounding is always **down**: rounding up can turn an affordable order unaffordable
and can push a position past a limit checked before rounding.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal

from core.domain.market import Instrument, MarketSnapshot
from core.domain.portfolio import Portfolio
from core.domain.primitives import Quantity

__all__ = [
    "EqualRiskContribution",
    "FixedFractional",
    "FixedNotional",
    "KellyFractional",
    "RiskPerTrade",
    "Sizer",
    "SizingContext",
    "VolatilityTargeted",
]


@dataclass(frozen=True, slots=True)
class SizingContext:
    instrument: Instrument
    snapshot: MarketSnapshot
    portfolio: Portfolio
    conviction: float
    reference_price: Decimal
    volatility: float | None = None  # fractional per-period stdev
    stop_distance: Decimal | None = None
    win_rate: float | None = None
    payoff_ratio: float | None = None


class Sizer(ABC):
    """Base sizer. Subclasses implement ``_target_notional``."""

    def __init__(self, sizer_id: str) -> None:
        self.sizer_id = sizer_id

    @abstractmethod
    def _target_notional(self, ctx: SizingContext) -> Decimal: ...

    def size(self, ctx: SizingContext) -> Quantity:
        """Compute a quantity at venue precision, rounded down.

        Returns zero where the target is unreachable — below the venue minimum, or
        unaffordable. Zero is a valid answer and the caller must handle it; forcing
        a minimum-size order to avoid returning zero is how a sizer starts
        overriding risk.
        """
        if ctx.reference_price <= 0:
            return Quantity(0, ctx.instrument.size_precision)

        notional = self._target_notional(ctx)
        if notional <= 0:
            return Quantity(0, ctx.instrument.size_precision)

        # Never allocate more than free cash after fees, whatever the policy says.
        affordable = ctx.portfolio.cash / (Decimal(1) + ctx.instrument.taker_fee)
        notional = min(notional, max(Decimal(0), affordable))

        raw = notional / ctx.reference_price
        if ctx.instrument.is_inverse:
            raw = notional * ctx.reference_price / ctx.instrument.contract_size
        elif ctx.instrument.contract_size != 1:
            raw = raw / ctx.instrument.contract_size

        quantity = ctx.instrument.round_quantity_down(raw)
        if quantity.value < ctx.instrument.min_size:
            return Quantity(0, ctx.instrument.size_precision)
        if quantity.value * ctx.reference_price < ctx.instrument.min_notional:
            return Quantity(0, ctx.instrument.size_precision)
        return quantity

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.sizer_id!r})"


class FixedNotional(Sizer):
    """A constant quote-currency amount. Useful precisely because it is boring."""

    def __init__(self, notional: Decimal, sizer_id: str = "fixed_notional") -> None:
        super().__init__(sizer_id)
        if notional <= 0:
            raise ValueError("notional must be positive")
        self.notional = notional

    def _target_notional(self, ctx: SizingContext) -> Decimal:
        return self.notional


class FixedFractional(Sizer):
    """A fraction of equity, scaled by conviction.

    Scaling with equity means the position shrinks after losses — the single most
    useful property a sizer can have.
    """

    def __init__(
        self,
        fraction: Decimal = Decimal("0.1"),
        *,
        scale_with_conviction: bool = True,
        sizer_id: str = "fixed_fractional",
    ) -> None:
        super().__init__(sizer_id)
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        self.fraction = fraction
        self.scale_with_conviction = scale_with_conviction

    def _target_notional(self, ctx: SizingContext) -> Decimal:
        base = ctx.portfolio.equity * self.fraction
        if self.scale_with_conviction:
            base *= Decimal(str(max(0.0, min(1.0, ctx.conviction))))
        return base


class VolatilityTargeted(Sizer):
    """Size so each position contributes a target volatility to the portfolio.

    Positions in calm instruments are larger and in volatile ones smaller, which
    equalises risk contribution rather than capital contribution.
    """

    def __init__(
        self,
        target_volatility: float = 0.15,
        *,
        max_fraction: Decimal = Decimal("0.25"),
        sizer_id: str = "volatility_targeted",
    ) -> None:
        super().__init__(sizer_id)
        if target_volatility <= 0:
            raise ValueError("target_volatility must be positive")
        self.target_volatility = target_volatility
        self.max_fraction = max_fraction

    def _target_notional(self, ctx: SizingContext) -> Decimal:
        # No volatility estimate means no basis for the policy. Returning zero is
        # honest; guessing a default would silently mis-size every position.
        if not ctx.volatility or ctx.volatility <= 0:
            return Decimal(0)
        scale = Decimal(str(self.target_volatility / ctx.volatility))
        fraction = min(self.max_fraction, scale * Decimal(str(max(0.0, ctx.conviction))))
        return ctx.portfolio.equity * max(Decimal(0), fraction)


class RiskPerTrade(Sizer):
    """Size from the distance to the stop and an acceptable loss per trade.

    Couples sizing to the exit, which is usually what people mean by "risk 1% per
    trade" — and it is the only sizer here whose risk statement is literally true.
    """

    def __init__(
        self,
        risk_fraction: Decimal = Decimal("0.01"),
        *,
        max_fraction: Decimal = Decimal("0.25"),
        sizer_id: str = "risk_per_trade",
    ) -> None:
        super().__init__(sizer_id)
        if not 0 < risk_fraction <= Decimal("0.5"):
            raise ValueError("risk_fraction must be in (0, 0.5]")
        self.risk_fraction = risk_fraction
        self.max_fraction = max_fraction

    def _target_notional(self, ctx: SizingContext) -> Decimal:
        if ctx.stop_distance is None or ctx.stop_distance <= 0:
            return Decimal(0)
        budget = ctx.portfolio.equity * self.risk_fraction * Decimal(str(max(0.0, ctx.conviction)))
        quantity = budget / ctx.stop_distance
        notional = quantity * ctx.reference_price
        return min(notional, ctx.portfolio.equity * self.max_fraction)


class KellyFractional(Sizer):
    """A hard-capped fraction of a Kelly estimate.

    The cap is not optional. Kelly on *estimated* parameters is aggressive and the
    estimation error is unbounded; full Kelly on a mis-estimated edge is ruin. The
    default uses a quarter of the computed fraction and caps the result.
    """

    def __init__(
        self,
        *,
        kelly_fraction: Decimal = Decimal("0.25"),
        max_fraction: Decimal = Decimal("0.20"),
        sizer_id: str = "kelly_fractional",
    ) -> None:
        super().__init__(sizer_id)
        if not 0 < kelly_fraction <= 1:
            raise ValueError("kelly_fraction must be in (0, 1]")
        self.kelly_fraction = kelly_fraction
        self.max_fraction = max_fraction

    def _target_notional(self, ctx: SizingContext) -> Decimal:
        if not ctx.win_rate or not ctx.payoff_ratio or ctx.payoff_ratio <= 0:
            return Decimal(0)
        p = max(0.0, min(1.0, ctx.win_rate))
        b = ctx.payoff_ratio
        edge = p - (1.0 - p) / b
        if edge <= 0:
            return Decimal(0)  # no edge, no position
        full = Decimal(str(edge))
        fraction = min(self.max_fraction, full * self.kelly_fraction)
        return ctx.portfolio.equity * fraction * Decimal(str(max(0.0, ctx.conviction)))


class EqualRiskContribution(Sizer):
    """Split the risk budget evenly across a target number of positions.

    Degrades poorly when the covariance estimate is unstable, which in crypto it
    usually is — hence the simple equal-weight form rather than a full risk-parity
    optimisation whose inputs we cannot estimate reliably.
    """

    def __init__(
        self,
        target_positions: int = 5,
        *,
        total_fraction: Decimal = Decimal("0.5"),
        sizer_id: str = "equal_risk",
    ) -> None:
        super().__init__(sizer_id)
        if target_positions < 1:
            raise ValueError("target_positions must be at least 1")
        self.target_positions = target_positions
        self.total_fraction = total_fraction

    def _target_notional(self, ctx: SizingContext) -> Decimal:
        per_position = self.total_fraction / Decimal(self.target_positions)
        return ctx.portfolio.equity * per_position * Decimal(str(max(0.0, ctx.conviction)))


def apply_advisory_band(
    quantity: Quantity,
    conviction: float,
    *,
    low: Decimal,
    high: Decimal,
    instrument: Instrument,
) -> Quantity:
    """Scale a size by advisory conviction, within a declared band.

    Deliberately asymmetric (AI_ARCHITECTURE.md sec. 5): an advisory may reduce a
    position freely and may increase it only up to ``high``. An advisory can never
    be the reason a position is large.
    """
    if low > high:
        raise ValueError("advisory size band is inverted")
    factor = low + (high - low) * Decimal(str(max(0.0, min(1.0, conviction))))
    return instrument.round_quantity_down(quantity.value * factor)
