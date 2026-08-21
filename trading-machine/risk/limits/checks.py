"""Individual risk checks.

Each check is a small, independently testable unit that records **its inputs and
its result whether it passed or failed**. Recording passes is what makes "how close
did we come to this limit?" answerable — a limit never approached is protecting
nothing, and one approached constantly is about to fire. Both are invisible in a
system that logs only failures (RISK_ARCHITECTURE.md sec. 10).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal

from core.configuration import RiskConfig
from core.domain.enums import DenyReason, OrderSide, PositionSide, TradingState
from core.domain.market import Instrument, MarketSnapshot
from core.domain.portfolio import Portfolio
from core.domain.primitives import Quantity, UnixNanos
from core.domain.trading import CheckResult, OrderIntent

__all__ = [
    "CheckContext",
    "CollateralCheck",
    "DataFreshnessCheck",
    "DrawdownCheck",
    "ExposureCheck",
    "InstrumentCheck",
    "LeverageCheck",
    "MarkIntegrityCheck",
    "MaxPositionsCheck",
    "NotionalCheck",
    "PrecisionCheck",
    "RateLimitCheck",
    "ReduceOnlyCheck",
    "RiskCheck",
    "SanityCheck",
    "SpreadCheck",
    "TradingStateCheck",
]


@dataclass(frozen=True, slots=True)
class CheckContext:
    """Everything the checks may read. Assembled once per evaluation."""

    intent: OrderIntent
    instrument: Instrument
    snapshot: MarketSnapshot
    portfolio: Portfolio
    config: RiskConfig
    trading_state: TradingState
    ts: UnixNanos
    reference_price: Decimal
    orders_last_minute: int = 0
    orders_last_minute_global: int = 0
    locked_collateral: Decimal = Decimal(0)
    cluster_exposure: Decimal = Decimal(0)
    daily_realized_pnl: Decimal = Decimal(0)
    venue_healthy: bool = True
    model_healthy: bool = True

    @property
    def notional(self) -> Decimal:
        return self.instrument.notional(self.intent.quantity, self.snapshot_price)

    @property
    def snapshot_price(self):  # type: ignore[no-untyped-def]
        return self.instrument.make_price(self.reference_price)


class RiskCheck(ABC):
    """One risk check.

    ``evaluate`` may return an ``adjusted_quantity`` to scale an intent down rather
    than refuse it — the ``ALLOW_REDUCED`` path. Reducing is usually better than
    denying: it keeps the strategy operating within the limit instead of silently
    dropping its intent entirely.
    """

    name: str = "unnamed"

    @abstractmethod
    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]: ...

    def _pass(
        self, detail: str = "", observed: float | None = None, limit: float | None = None
    ) -> tuple[CheckResult, None]:
        return (
            CheckResult(
                name=self.name, passed=True, detail=detail, observed=observed, limit=limit
            ),
            None,
        )

    def _fail(
        self,
        reason: DenyReason,
        detail: str,
        observed: float | None = None,
        limit: float | None = None,
    ) -> tuple[CheckResult, None]:
        return (
            CheckResult(
                name=self.name,
                passed=False,
                reason=reason,
                detail=detail,
                observed=observed,
                limit=limit,
            ),
            None,
        )

    def _reduce(
        self, quantity: Quantity, detail: str, observed: float, limit: float
    ) -> tuple[CheckResult, Quantity]:
        return (
            CheckResult(
                name=self.name, passed=True, detail=detail, observed=observed, limit=limit
            ),
            quantity,
        )


class TradingStateCheck(RiskCheck):
    """Kill-switch enforcement. Runs early — a halted system should not spend
    effort evaluating an order it will refuse."""

    name = "trading_state"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        state = ctx.trading_state
        if state is TradingState.ACTIVE:
            return self._pass("ACTIVE")

        position = ctx.portfolio.position_for(ctx.instrument.instrument_id)
        # A reducing order is one that shrinks existing exposure. Without a position
        # there is nothing to reduce, so any order increases exposure.
        is_reducing = position is not None and (
            (position.side is PositionSide.LONG and ctx.intent.side is OrderSide.SELL)
            or (position.side is PositionSide.SHORT and ctx.intent.side is OrderSide.BUY)
        )

        if state is TradingState.HALTED:
            # Barrier exits are the exception: a halted system that stops honouring
            # stop-losses has made things worse.
            if is_reducing and ctx.intent.constraints.reduce_only:
                return self._pass("HALTED: reduce-only exit permitted")
            return self._fail(DenyReason.TRADING_HALTED, "trading is halted")

        # REDUCING and FLATTENING are the only remaining states; the match is
        # exhaustive, so adding a state without handling it here is a type error
        # rather than a silent pass.
        assert state in (TradingState.REDUCING, TradingState.FLATTENING)
        if is_reducing:
            return self._pass(f"{state.value}: reducing order permitted")
        return self._fail(
            DenyReason.TRADING_STATE_REDUCING,
            f"{state.value}: order would increase exposure",
        )


class InstrumentCheck(RiskCheck):
    name = "instrument_status"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        if not ctx.instrument.active:
            return self._fail(DenyReason.INSTRUMENT_NOT_TRADEABLE, "instrument inactive")
        if not ctx.instrument.was_live_at(ctx.ts):
            return self._fail(
                DenyReason.INSTRUMENT_NOT_TRADEABLE, "instrument not listed at this time"
            )
        if not ctx.venue_healthy:
            return self._fail(DenyReason.VENUE_UNHEALTHY, "venue reported unhealthy")
        return self._pass("tradeable")


class DataFreshnessCheck(RiskCheck):
    """Acting on stale data is a risk event, not a data event.

    Enforced here, uniformly, rather than trusting each strategy to check.
    """

    name = "data_freshness"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        limit = float(ctx.config.max_data_staleness_ns)
        if not ctx.snapshot.is_tradeable:
            return self._fail(
                DenyReason.STALE_DATA,
                f"snapshot quality {ctx.snapshot.quality.value}",
                observed=float(ctx.snapshot.staleness_ns),
                limit=limit,
            )
        if ctx.snapshot.staleness_ns > ctx.config.max_data_staleness_ns:
            return self._fail(
                DenyReason.STALE_DATA,
                f"data stale by {ctx.snapshot.staleness_ns / 1e9:.1f}s",
                observed=float(ctx.snapshot.staleness_ns),
                limit=limit,
            )
        if not ctx.model_healthy:
            return self._fail(DenyReason.MODEL_UNHEALTHY, "model health check failed")
        return self._pass("fresh", observed=float(ctx.snapshot.staleness_ns), limit=limit)


class PrecisionCheck(RiskCheck):
    """Reject what the venue would reject, before the round trip.

    Keeps the order log free of avoidable rejections — a log full of avoidable
    rejections hides the meaningful ones.
    """

    name = "precision_and_limits"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        instrument, quantity = ctx.instrument, ctx.intent.quantity

        rounded = instrument.round_quantity_down(quantity.value)
        if rounded.is_zero:
            return self._fail(
                DenyReason.BELOW_MIN_SIZE,
                f"quantity {quantity} rounds to zero at size precision "
                f"{instrument.size_precision}",
            )
        if rounded.value < instrument.min_size:
            return self._fail(
                DenyReason.BELOW_MIN_SIZE,
                f"quantity {rounded} below venue minimum {instrument.min_size}",
                observed=float(rounded.value),
                limit=float(instrument.min_size),
            )
        if instrument.max_size is not None and rounded.value > instrument.max_size:
            return self._reduce(
                instrument.round_quantity_down(instrument.max_size),
                f"capped at venue max size {instrument.max_size}",
                float(rounded.value),
                float(instrument.max_size),
            )

        notional = instrument.notional(rounded, ctx.snapshot_price)
        if notional < instrument.min_notional:
            return self._fail(
                DenyReason.BELOW_MIN_NOTIONAL,
                f"notional {notional:.2f} below venue minimum {instrument.min_notional}",
                observed=float(notional),
                limit=float(instrument.min_notional),
            )

        if ctx.intent.limit_price is not None:
            price = ctx.intent.limit_price
            if price.precision > instrument.price_precision:
                return self._fail(
                    DenyReason.PRICE_PRECISION,
                    f"limit price precision {price.precision} exceeds venue "
                    f"{instrument.price_precision}",
                )

        if rounded.value != quantity.value:
            return self._reduce(
                rounded,
                f"rounded down to venue precision: {quantity} -> {rounded}",
                float(quantity.value),
                float(rounded.value),
            )
        return self._pass("within venue limits")


class NotionalCheck(RiskCheck):
    name = "order_notional"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        notional = ctx.notional
        limit = ctx.config.max_notional_per_order
        if notional < ctx.config.min_notional_per_order:
            return self._fail(
                DenyReason.BELOW_MIN_NOTIONAL,
                f"notional {notional:.2f} below configured minimum",
                observed=float(notional),
                limit=float(ctx.config.min_notional_per_order),
            )
        if notional > limit:
            scaled = ctx.instrument.round_quantity_down(
                ctx.intent.quantity.value * limit / notional
            )
            if scaled.is_zero:
                return self._fail(
                    DenyReason.ABOVE_MAX_NOTIONAL,
                    f"notional {notional:.2f} exceeds cap {limit} and cannot be scaled",
                    observed=float(notional),
                    limit=float(limit),
                )
            return self._reduce(
                scaled,
                f"scaled to per-order notional cap {limit}",
                float(notional),
                float(limit),
            )
        return self._pass("within cap", observed=float(notional), limit=float(limit))


class MaxPositionsCheck(RiskCheck):
    name = "max_positions"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        count = ctx.portfolio.position_count
        limit = ctx.config.max_concurrent_positions
        # An order in an instrument we already hold does not open a new position.
        if ctx.portfolio.position_for(ctx.instrument.instrument_id) is not None:
            return self._pass("adjusting an existing position", float(count), float(limit))
        if count >= limit:
            return self._fail(
                DenyReason.MAX_POSITIONS,
                f"{count} open positions at limit {limit}",
                observed=float(count),
                limit=float(limit),
            )
        return self._pass("below limit", float(count), float(limit))


class ExposureCheck(RiskCheck):
    """Gross, net, per-instrument, and correlation-cluster exposure.

    Cluster limits matter in crypto specifically: per-instrument limits alone permit
    a portfolio that is ten expressions of one bet.
    """

    name = "exposure"

    @staticmethod
    def _exposure_delta(ctx: CheckContext) -> tuple[Decimal, Decimal]:
        """Return ``(gross_delta, current_instrument_exposure)``.

        An order does not always *add* exposure. Selling into a long position
        reduces it; selling past flat reverses it. Adding the order notional
        unconditionally would deny the exits that matter most — a position at the
        exposure cap could never be closed.
        """
        portfolio = ctx.portfolio
        instrument_id = ctx.instrument.instrument_id
        price = ctx.reference_price
        position = portfolio.position_for(instrument_id)

        current_signed = position.signed_quantity if position is not None else Decimal(0)
        order_signed = ctx.intent.quantity.value * Decimal(ctx.intent.side.sign)
        projected_signed = current_signed + order_signed

        current_exposure = abs(current_signed) * price
        projected_exposure = abs(projected_signed) * price
        return projected_exposure - current_exposure, current_exposure

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        portfolio, config = ctx.portfolio, ctx.config
        gross_delta, current_instrument = self._exposure_delta(ctx)
        # A reducing order frees exposure everywhere. Nothing to check.
        if gross_delta <= 0:
            return self._pass(
                "order reduces exposure",
                observed=float(portfolio.gross_exposure + gross_delta),
                limit=float(config.max_gross_exposure),
            )

        net_delta = ctx.intent.quantity.value * Decimal(ctx.intent.side.sign) * ctx.reference_price

        projected_gross = portfolio.gross_exposure + gross_delta
        projected_net = abs(portfolio.net_exposure + net_delta)
        projected_instrument = current_instrument + gross_delta
        projected_cluster = ctx.cluster_exposure + gross_delta

        for value, limit, reason, label in (
            (projected_gross, config.max_gross_exposure, DenyReason.GROSS_EXPOSURE_LIMIT, "gross"),
            (projected_net, config.max_net_exposure, DenyReason.NET_EXPOSURE_LIMIT, "net"),
            (
                projected_instrument,
                config.max_exposure_per_instrument,
                DenyReason.POSITION_LIMIT,
                "instrument",
            ),
            (
                projected_cluster,
                config.max_exposure_per_cluster,
                DenyReason.CORRELATION_EXPOSURE_LIMIT,
                "cluster",
            ),
        ):
            if value > limit:
                headroom = limit - (value - gross_delta)
                if headroom <= 0:
                    return self._fail(
                        reason,
                        f"{label} exposure limit already consumed",
                        observed=float(value),
                        limit=float(limit),
                    )
                scaled = ctx.instrument.round_quantity_down(
                    ctx.intent.quantity.value * headroom / gross_delta
                )
                if scaled.is_zero:
                    return self._fail(
                        reason,
                        f"{label} exposure headroom {headroom:.2f} too small to trade",
                        observed=float(value),
                        limit=float(limit),
                    )
                return self._reduce(
                    scaled,
                    f"scaled to {label} exposure headroom {headroom:.2f}",
                    float(value),
                    float(limit),
                )

        return self._pass(
            "within exposure limits",
            observed=float(projected_gross),
            limit=float(config.max_gross_exposure),
        )


class MarkIntegrityCheck(RiskCheck):
    """Refuse to add risk to a book that is not fully priced.

    ``Portfolio.valuation_price`` falls back to the entry price for a position with
    no mark, so the exposure limits keep binding instead of silently evaporating
    (V-01). But an entry price is not a valuation: it does not move, so a position
    carried at entry can be far larger — or smaller — than the number every limit
    is being compared against. The exposure checks downstream are therefore
    working from a figure they cannot vouch for.

    Adding new risk on top of that is the part worth refusing. Reducing is always
    allowed: the way out of an unpriced book is to hold or shrink it, never to
    have the exit denied because the mark is missing.
    """

    name = "mark_integrity"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        if not ctx.config.block_new_risk_when_unmarked:
            return self._pass("mark integrity enforcement disabled by config")
        unmarked = ctx.portfolio.unmarked_positions
        if not unmarked:
            return self._pass("all open positions marked")
        gross_delta, _ = ExposureCheck._exposure_delta(ctx)
        if gross_delta <= 0:
            return self._pass(f"{len(unmarked)} unmarked, order reduces exposure")
        symbols = ", ".join(sorted(str(p.instrument_id) for p in unmarked)[:5])
        return self._fail(
            DenyReason.UNMARKED_EXPOSURE,
            f"{len(unmarked)} open position(s) have no mark ({symbols}); "
            f"{ctx.portfolio.unmarked_exposure:.2f} of exposure is valued at entry price",
            observed=float(ctx.portfolio.unmarked_exposure),
            limit=0.0,
        )


class LeverageCheck(RiskCheck):
    name = "leverage"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        equity = ctx.portfolio.equity
        if equity <= 0:
            return self._fail(DenyReason.LEVERAGE_LIMIT, "non-positive equity")
        # Same reasoning as ExposureCheck: a reducing order lowers leverage.
        gross_delta, _ = ExposureCheck._exposure_delta(ctx)
        if gross_delta <= 0:
            return self._pass("order reduces leverage")
        projected = (ctx.portfolio.gross_exposure + gross_delta) / equity
        limit = ctx.config.max_account_leverage
        if projected > limit:
            return self._fail(
                DenyReason.LEVERAGE_LIMIT,
                f"projected leverage {projected:.2f}x exceeds {limit}x",
                observed=float(projected),
                limit=float(limit),
            )
        return self._pass("within leverage", float(projected), float(limit))


class CollateralCheck(RiskCheck):
    """Affordability after fees, honouring collateral already locked by this batch.

    The locking is what stops N individually-affordable orders being approved and
    collectively over-allocating (Hummingbot's ``BudgetChecker``).
    """

    name = "collateral"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        available = ctx.portfolio.cash - ctx.locked_collateral
        notional = ctx.notional
        fee = notional * ctx.instrument.taker_fee
        required = notional + fee

        if required <= available:
            return self._pass("affordable", float(required), float(available))
        if available <= 0:
            return self._fail(
                DenyReason.INSUFFICIENT_COLLATERAL,
                f"no free collateral (cash {ctx.portfolio.cash:.2f}, "
                f"locked {ctx.locked_collateral:.2f})",
                observed=float(required),
                limit=float(available),
            )

        # Scale to what is affordable, leaving room for the fee.
        fee_multiplier = Decimal(1) + ctx.instrument.taker_fee
        affordable_notional = available / fee_multiplier
        scaled = ctx.instrument.round_quantity_down(
            ctx.intent.quantity.value * affordable_notional / notional
        )
        if scaled.is_zero or scaled.value < ctx.instrument.min_size:
            return self._fail(
                DenyReason.INSUFFICIENT_COLLATERAL,
                f"required {required:.2f} exceeds available {available:.2f}",
                observed=float(required),
                limit=float(available),
            )
        return self._reduce(
            scaled, f"scaled to available collateral {available:.2f}",
            float(required), float(available),
        )


class ReduceOnlyCheck(RiskCheck):
    """A reduce-only order must actually reduce, given the real position."""

    name = "reduce_only"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        if not ctx.intent.constraints.reduce_only:
            return self._pass("not reduce-only")
        position = ctx.portfolio.position_for(ctx.instrument.instrument_id)
        if position is None:
            # A missing position is not permission.
            return self._fail(
                DenyReason.POSITION_NOT_FOUND, "reduce-only with no open position"
            )
        reduces = (
            position.side is PositionSide.LONG and ctx.intent.side is OrderSide.SELL
        ) or (position.side is PositionSide.SHORT and ctx.intent.side is OrderSide.BUY)
        if not reduces:
            return self._fail(
                DenyReason.REDUCE_ONLY_WOULD_INCREASE,
                f"{ctx.intent.side.value} would increase a {position.side.value} position",
            )
        if ctx.intent.quantity.value > position.quantity.value:
            return self._reduce(
                position.quantity,
                f"capped at position size {position.quantity}",
                float(ctx.intent.quantity.value),
                float(position.quantity.value),
            )
        return self._pass("reduces position")


class DrawdownCheck(RiskCheck):
    """Loss budgets. The trigger for graduated de-risking."""

    name = "loss_budget"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        drawdown = ctx.portfolio.drawdown
        if drawdown > ctx.config.max_drawdown_pct:
            return self._fail(
                DenyReason.DRAWDOWN_LIMIT,
                f"drawdown {drawdown:.2%} exceeds {ctx.config.max_drawdown_pct:.2%}",
                observed=float(drawdown),
                limit=float(ctx.config.max_drawdown_pct),
            )
        equity = ctx.portfolio.equity
        if equity > 0 and ctx.daily_realized_pnl < 0:
            daily_loss = abs(ctx.daily_realized_pnl) / equity
            if daily_loss > ctx.config.daily_loss_limit_pct:
                return self._fail(
                    DenyReason.DAILY_LOSS_BUDGET,
                    f"daily loss {daily_loss:.2%} exceeds "
                    f"{ctx.config.daily_loss_limit_pct:.2%}",
                    observed=float(daily_loss),
                    limit=float(ctx.config.daily_loss_limit_pct),
                )
        return self._pass(
            "within budget",
            observed=float(drawdown),
            limit=float(ctx.config.max_drawdown_pct),
        )


class RateLimitCheck(RiskCheck):
    """Submission rate. A strategy in a hot loop is a risk event, not a
    networking one — which is why the limit lives here."""

    name = "rate_limit"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        per_strategy = ctx.config.max_orders_per_minute_per_strategy
        if ctx.orders_last_minute >= per_strategy:
            return self._fail(
                DenyReason.RATE_LIMIT,
                f"strategy submitted {ctx.orders_last_minute} orders in the last minute",
                observed=float(ctx.orders_last_minute),
                limit=float(per_strategy),
            )
        if ctx.orders_last_minute_global >= ctx.config.max_orders_per_minute_global:
            return self._fail(
                DenyReason.RATE_LIMIT,
                f"global rate {ctx.orders_last_minute_global} orders/min",
                observed=float(ctx.orders_last_minute_global),
                limit=float(ctx.config.max_orders_per_minute_global),
            )
        return self._pass(
            "within rate", float(ctx.orders_last_minute), float(per_strategy)
        )


class SpreadCheck(RiskCheck):
    name = "spread"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        book = ctx.snapshot.book
        if book is None or book.spread_bps is None:
            return self._pass("no book available")
        spread = book.spread_bps
        limit = ctx.config.max_spread_bps
        if spread > limit:
            return self._fail(
                DenyReason.SPREAD_TOO_WIDE,
                f"spread {spread:.1f}bps exceeds {limit}bps",
                observed=float(spread),
                limit=float(limit),
            )
        return self._pass("acceptable", float(spread), float(limit))


class SanityCheck(RiskCheck):
    """The last line against a bug in everything above it.

    An order priced far from the market, or sized far beyond available liquidity,
    is refused regardless of what every prior check concluded. Cheap, and it has
    caught real incidents in every system that has one.
    """

    name = "sanity"

    def evaluate(self, ctx: CheckContext) -> tuple[CheckResult, Quantity | None]:
        book = ctx.snapshot.book
        limit_bps = ctx.config.max_price_deviation_bps

        if ctx.intent.limit_price is not None and ctx.reference_price > 0:
            deviation = (
                abs(ctx.intent.limit_price.value - ctx.reference_price)
                / ctx.reference_price
                * Decimal(10_000)
            )
            if deviation > limit_bps:
                return self._fail(
                    DenyReason.PRICE_FAR_FROM_MID,
                    f"limit price {deviation:.0f}bps from reference",
                    observed=float(deviation),
                    limit=float(limit_bps),
                )

        if book is not None:
            depth = book.depth(ctx.intent.side)
            if depth > 0:
                participation = ctx.intent.quantity.value / depth
                cap = ctx.config.max_size_vs_book_depth_pct
                if participation > cap:
                    scaled = ctx.instrument.round_quantity_down(depth * cap)
                    if scaled.is_zero or scaled.value < ctx.instrument.min_size:
                        return self._fail(
                            DenyReason.SIZE_VS_LIQUIDITY,
                            f"order is {participation:.1%} of visible depth",
                            observed=float(participation),
                            limit=float(cap),
                        )
                    return self._reduce(
                        scaled,
                        f"scaled to {cap:.0%} of visible depth",
                        float(participation),
                        float(cap),
                    )
        return self._pass("sane")
