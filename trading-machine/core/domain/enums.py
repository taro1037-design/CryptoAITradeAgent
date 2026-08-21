"""Bounded vocabularies for the domain.

Every enum here is a closed set. Where a venue reports something outside the set,
the adapter must map it explicitly or raise — silently widening a domain enum with
a free-form string is how venue quirks leak into strategy logic.
"""

from __future__ import annotations

from enum import StrEnum, unique

__all__ = [
    "AdvisoryView",
    "CloseType",
    "DataQuality",
    "DenyReason",
    "Environment",
    "InstrumentKind",
    "LiquiditySide",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "PositionSide",
    "RegimeState",
    "RiskDecisionType",
    "SignalDirection",
    "TimeInForce",
    "TradingState",
    "Urgency",
    "VenueErrorClass",
]


@unique
class Environment(StrEnum):
    """Execution context. One kernel serves all three (ADR-002)."""

    RESEARCH = "RESEARCH"  # historical data, simulated venue, TestClock
    PAPER = "PAPER"  # live data, simulated venue, LiveClock
    LIVE = "LIVE"  # live data, real venue, LiveClock

    @property
    def is_simulated(self) -> bool:
        return self is not Environment.LIVE


@unique
class InstrumentKind(StrEnum):
    SPOT = "SPOT"
    PERPETUAL = "PERPETUAL"
    FUTURE = "FUTURE"


@unique
class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def opposite(self) -> OrderSide:
        return OrderSide.SELL if self is OrderSide.BUY else OrderSide.BUY

    @property
    def sign(self) -> int:
        return 1 if self is OrderSide.BUY else -1


@unique
class PositionSide(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"

    @property
    def sign(self) -> int:
        if self is PositionSide.LONG:
            return 1
        if self is PositionSide.SHORT:
            return -1
        return 0


@unique
class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"

    @property
    def requires_price(self) -> bool:
        return self in (OrderType.LIMIT, OrderType.STOP_LIMIT)

    @property
    def requires_trigger(self) -> bool:
        return self in (OrderType.STOP, OrderType.STOP_LIMIT)


@unique
class TimeInForce(StrEnum):
    GTC = "GTC"
    IOC = "IOC"
    FOK = "FOK"
    GTD = "GTD"


@unique
class OrderStatus(StrEnum):
    """Order lifecycle states.

    Deliberately richer than CCXT's ``open|closed|canceled``: the coarse status
    cannot distinguish "submitted but unacknowledged" from "accepted", nor
    "rejected" from "canceled", and both distinctions decide whether a retry is
    safe. Adapters re-lift the coarse status into this machine
    (EXECUTION_ARCHITECTURE.md sec. 2).
    """

    INITIALIZED = "INITIALIZED"  # created locally, not yet risk-approved
    DENIED = "DENIED"  # refused by the risk engine; never reached a venue
    SUBMITTED = "SUBMITTED"  # sent, no venue acknowledgement yet (in-flight)
    ACCEPTED = "ACCEPTED"  # venue acknowledged, resting
    TRIGGERED = "TRIGGERED"  # stop condition met
    PENDING_UPDATE = "PENDING_UPDATE"
    PENDING_CANCEL = "PENDING_CANCEL"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"  # venue refused
    EXPIRED = "EXPIRED"

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL_STATUSES

    @property
    def is_open(self) -> bool:
        """Resting at the venue, or believed to be."""
        return self in _OPEN_STATUSES

    @property
    def is_in_flight(self) -> bool:
        """Awaiting a venue response: outcome unknown, reconciliation required."""
        return self in _IN_FLIGHT_STATUSES


_TERMINAL_STATUSES = frozenset(
    {
        OrderStatus.DENIED,
        OrderStatus.FILLED,
        OrderStatus.CANCELED,
        OrderStatus.REJECTED,
        OrderStatus.EXPIRED,
    }
)
_OPEN_STATUSES = frozenset(
    {
        OrderStatus.ACCEPTED,
        OrderStatus.TRIGGERED,
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.PENDING_UPDATE,
        OrderStatus.PENDING_CANCEL,
    }
)
_IN_FLIGHT_STATUSES = frozenset(
    {OrderStatus.SUBMITTED, OrderStatus.PENDING_UPDATE, OrderStatus.PENDING_CANCEL}
)


@unique
class LiquiditySide(StrEnum):
    MAKER = "MAKER"
    TAKER = "TAKER"


@unique
class TradingState(StrEnum):
    """Graduated system state (ADR-008).

    ``REDUCING`` is the reason this is not a boolean: a binary halt strands open
    positions with no way to close them, which is frequently more dangerous than
    whatever triggered the halt.
    """

    ACTIVE = "ACTIVE"
    REDUCING = "REDUCING"  # exposure-increasing orders denied
    FLATTENING = "FLATTENING"  # actively closing positions
    HALTED = "HALTED"  # new decisions denied; barriers still enforced locally

    @property
    def allows_increase(self) -> bool:
        return self is TradingState.ACTIVE

    @property
    def allows_reduce(self) -> bool:
        return self is not TradingState.HALTED


@unique
class RiskDecisionType(StrEnum):
    ALLOW = "ALLOW"
    ALLOW_REDUCED = "ALLOW_REDUCED"
    DENY = "DENY"


@unique
class DenyReason(StrEnum):
    """Typed refusal reasons. A denial is an event, never a silent return code."""

    MALFORMED_INTENT = "MALFORMED_INTENT"
    UNKNOWN_INSTRUMENT = "UNKNOWN_INSTRUMENT"
    UNKNOWN_STRATEGY = "UNKNOWN_STRATEGY"
    INSTRUMENT_NOT_TRADEABLE = "INSTRUMENT_NOT_TRADEABLE"
    TRADING_HALTED = "TRADING_HALTED"
    TRADING_STATE_REDUCING = "TRADING_STATE_REDUCING"
    PROTECTION_LOCK = "PROTECTION_LOCK"
    STALE_DATA = "STALE_DATA"
    UNMARKED_EXPOSURE = "UNMARKED_EXPOSURE"
    WARMUP_NOT_SATISFIED = "WARMUP_NOT_SATISFIED"
    PRICE_PRECISION = "PRICE_PRECISION"
    SIZE_PRECISION = "SIZE_PRECISION"
    BELOW_MIN_SIZE = "BELOW_MIN_SIZE"
    ABOVE_MAX_SIZE = "ABOVE_MAX_SIZE"
    BELOW_MIN_NOTIONAL = "BELOW_MIN_NOTIONAL"
    ABOVE_MAX_NOTIONAL = "ABOVE_MAX_NOTIONAL"
    POSITION_LIMIT = "POSITION_LIMIT"
    MAX_POSITIONS = "MAX_POSITIONS"
    GROSS_EXPOSURE_LIMIT = "GROSS_EXPOSURE_LIMIT"
    NET_EXPOSURE_LIMIT = "NET_EXPOSURE_LIMIT"
    VENUE_EXPOSURE_LIMIT = "VENUE_EXPOSURE_LIMIT"
    CORRELATION_EXPOSURE_LIMIT = "CORRELATION_EXPOSURE_LIMIT"
    LEVERAGE_LIMIT = "LEVERAGE_LIMIT"
    INSUFFICIENT_COLLATERAL = "INSUFFICIENT_COLLATERAL"
    REDUCE_ONLY_WOULD_INCREASE = "REDUCE_ONLY_WOULD_INCREASE"
    POSITION_NOT_FOUND = "POSITION_NOT_FOUND"
    DAILY_LOSS_BUDGET = "DAILY_LOSS_BUDGET"
    DRAWDOWN_LIMIT = "DRAWDOWN_LIMIT"
    RATE_LIMIT = "RATE_LIMIT"
    SPREAD_TOO_WIDE = "SPREAD_TOO_WIDE"
    PRICE_FAR_FROM_MID = "PRICE_FAR_FROM_MID"
    SIZE_VS_LIQUIDITY = "SIZE_VS_LIQUIDITY"
    VENUE_UNHEALTHY = "VENUE_UNHEALTHY"
    MODEL_UNHEALTHY = "MODEL_UNHEALTHY"
    KILL_SWITCH = "KILL_SWITCH"


@unique
class SignalDirection(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"

    @property
    def sign(self) -> int:
        if self is SignalDirection.LONG:
            return 1
        if self is SignalDirection.SHORT:
            return -1
        return 0


@unique
class AdvisoryView(StrEnum):
    """The AI plane's entire directional vocabulary.

    Deliberately coarse. An advisory expresses a view, not a trade — it carries no
    size, price, order type, or venue and therefore cannot express an order even in
    principle (ADR-010).
    """

    STRONG_LONG = "STRONG_LONG"
    LONG = "LONG"
    NEUTRAL = "NEUTRAL"
    SHORT = "SHORT"
    STRONG_SHORT = "STRONG_SHORT"

    @property
    def sign(self) -> int:
        if self in (AdvisoryView.STRONG_LONG, AdvisoryView.LONG):
            return 1
        if self in (AdvisoryView.STRONG_SHORT, AdvisoryView.SHORT):
            return -1
        return 0

    @property
    def magnitude(self) -> float:
        """Strength in [0, 1], independent of direction."""
        if self in (AdvisoryView.STRONG_LONG, AdvisoryView.STRONG_SHORT):
            return 1.0
        if self in (AdvisoryView.LONG, AdvisoryView.SHORT):
            return 0.5
        return 0.0


@unique
class Urgency(StrEnum):
    PASSIVE = "PASSIVE"
    NORMAL = "NORMAL"
    AGGRESSIVE = "AGGRESSIVE"
    IMMEDIATE = "IMMEDIATE"


@unique
class CloseType(StrEnum):
    """Why a position closed. Attribution is free when it is a closed set."""

    TAKE_PROFIT = "TAKE_PROFIT"
    STOP_LOSS = "STOP_LOSS"
    TRAILING_STOP = "TRAILING_STOP"
    TIME_LIMIT = "TIME_LIMIT"
    SIGNAL_EXIT = "SIGNAL_EXIT"
    EARLY_STOP = "EARLY_STOP"
    RISK_FLATTEN = "RISK_FLATTEN"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"
    POSITION_HOLD = "POSITION_HOLD"  # shutdown deadline: exposure handed to the store
    FAILED = "FAILED"


@unique
class DataQuality(StrEnum):
    """Epistemic status of a record. Never launder a repair into ``OK``."""

    OK = "OK"
    ESTIMATED = "ESTIMATED"  # timestamp or value inferred, not venue-supplied
    STALE = "STALE"
    GAP_FILLED = "GAP_FILLED"
    BACKFILLED = "BACKFILLED"
    SUSPECT = "SUSPECT"

    @property
    def is_trustworthy(self) -> bool:
        return self in (DataQuality.OK, DataQuality.BACKFILLED)


@unique
class VenueErrorClass(StrEnum):
    """The distinction that governs every retry decision (ADR-006).

    ``DETERMINISTIC_REFUSAL``: the venue understood the request and refused it.
    Retrying identically fails identically.

    ``UNKNOWN_OUTCOME``: we do not know what happened. The order may or may not
    exist at the venue. A blind retry is how one intended position becomes two.
    """

    DETERMINISTIC_REFUSAL = "DETERMINISTIC_REFUSAL"
    UNKNOWN_OUTCOME = "UNKNOWN_OUTCOME"


@unique
class RegimeState(StrEnum):
    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    EXTREME = "EXTREME"
