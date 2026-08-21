"""Value primitives with fail-fast construction.

Design principle 16: invalid domain values fail at construction, never downstream.
A single incorrect price, quantity, or timestamp propagates into position sizing,
order placement, and backtest results; the cheapest place to stop it is the
constructor (ARCHITECTURE.md sec. 1, adapted from NautilusTrader's fail-fast policy).

Money-like quantities use :class:`decimal.Decimal`, never float. Float arithmetic on
prices produces values that cannot be represented at venue precision and silently
accumulates error across fills.
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Any, Final, Self

__all__ = [
    "NANOS_PER_SECOND",
    "Price",
    "Quantity",
    "UnixNanos",
    "to_decimal",
]

NANOS_PER_SECOND: Final = 1_000_000_000
_MAX_PRECISION: Final = 18

# Sanity bounds. A timestamp outside this range is a unit error (seconds or millis
# passed where nanos were expected), which is the most common timestamp bug.
_MIN_PLAUSIBLE_NANOS: Final = 1_000_000_000_000_000_000  # 2001-09-09
_MAX_PLAUSIBLE_NANOS: Final = 4_102_444_800_000_000_000  # 2100-01-01


def to_decimal(value: Any) -> Decimal:
    """Coerce to ``Decimal`` without ever routing through binary float.

    ``Decimal(0.1)`` is 0.1000000000000000055511151231257827; ``Decimal("0.1")``
    is exactly 0.1. Floats are stringified via :func:`repr` first so that a float
    input yields the shortest decimal that round-trips.
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value: {value!r}")
        return Decimal(repr(value))
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        try:
            dec = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"not a decimal: {value!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"non-finite value: {value!r}")
        return dec
    raise TypeError(f"cannot convert {type(value).__name__} to Decimal")


class _DecimalValue:
    """Shared machinery for fixed-precision decimal value objects."""

    __slots__ = ("_precision", "_value")

    # Declared for the type checker. Assigned via object.__setattr__ in __init__
    # because __setattr__ is overridden to enforce immutability.
    _value: Decimal
    _precision: int

    _ALLOW_NEGATIVE: bool = True
    _ALLOW_ZERO: bool = True

    def __init__(self, value: Any, precision: int = 8) -> None:
        if not isinstance(precision, int) or isinstance(precision, bool):
            raise TypeError("precision must be an int")
        if not 0 <= precision <= _MAX_PRECISION:
            raise ValueError(f"precision must be in [0, {_MAX_PRECISION}], got {precision}")
        dec = to_decimal(value)
        if not self._ALLOW_NEGATIVE and dec < 0:
            raise ValueError(f"{type(self).__name__} must not be negative, got {dec}")
        if not self._ALLOW_ZERO and dec == 0:
            raise ValueError(f"{type(self).__name__} must not be zero")
        quantum = Decimal(1).scaleb(-precision)
        # Quantize rather than reject: venue metadata defines the precision, and a
        # value carrying more digits than the venue accepts is meaningless anyway.
        object.__setattr__(self, "_value", dec.quantize(quantum))
        object.__setattr__(self, "_precision", precision)

    @property
    def value(self) -> Decimal:
        return self._value

    @property
    def precision(self) -> int:
        return self._precision

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def as_double(self) -> float:
        """Lossy conversion for numeric/analytics paths only. Never for accounting."""
        return float(self._value)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._value}, precision={self._precision})"

    def __str__(self) -> str:
        return str(self._value)

    def __hash__(self) -> int:
        return hash((type(self).__name__, self._value))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _DecimalValue):
            return type(self) is type(other) and self._value == other._value
        if isinstance(other, int | float | str | Decimal):
            return self._value == to_decimal(other)
        return NotImplemented

    def __lt__(self, other: Any) -> bool:
        return self._value < self._coerce(other)

    def __le__(self, other: Any) -> bool:
        return self._value <= self._coerce(other)

    def __gt__(self, other: Any) -> bool:
        return self._value > self._coerce(other)

    def __ge__(self, other: Any) -> bool:
        return self._value >= self._coerce(other)

    @staticmethod
    def _coerce(other: Any) -> Decimal:
        if isinstance(other, _DecimalValue):
            return other.value
        return to_decimal(other)

    # --- pydantic v2 integration -------------------------------------------------
    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        from pydantic_core import core_schema

        def _validate(value: Any) -> Any:
            if isinstance(value, cls):
                return value
            if isinstance(value, dict):
                return cls(value["value"], int(value.get("precision", 8)))
            return cls(value)

        return core_schema.no_info_plain_validator_function(
            _validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda v: {"value": str(v.value), "precision": v.precision},
                when_used="json",
            ),
        )


class Price(_DecimalValue):
    """A price at a venue's tick precision.

    Negative prices are permitted: some instruments (settlement-style contracts,
    certain spreads) legitimately trade below zero, and rejecting them here would
    be a domain assumption rather than a correctness guarantee.
    """

    __slots__ = ()

    def __add__(self, other: Any) -> Price:
        return Price(self._value + self._coerce(other), self._precision)

    def __sub__(self, other: Any) -> Price:
        return Price(self._value - self._coerce(other), self._precision)

    def __mul__(self, other: Any) -> Decimal:
        return self._value * self._coerce(other)


class Quantity(_DecimalValue):
    """A non-negative instrument quantity at a venue's size precision.

    Direction is carried by :class:`~core.domain.enums.OrderSide` and by position
    sign, never by the quantity itself. A signed quantity invites sign errors that
    are invisible until they reach the venue.
    """

    __slots__ = ()
    _ALLOW_NEGATIVE = False

    def __add__(self, other: Any) -> Quantity:
        return Quantity(self._value + self._coerce(other), self._precision)

    def __sub__(self, other: Any) -> Quantity:
        result = self._value - self._coerce(other)
        if result < 0:
            raise ValueError(f"quantity subtraction would be negative: {self._value} - {other}")
        return Quantity(result, self._precision)

    def __mul__(self, other: Any) -> Decimal:
        return self._value * self._coerce(other)

    @property
    def is_zero(self) -> bool:
        return self._value == 0


class UnixNanos(int):
    """Nanoseconds since the Unix epoch.

    An ``int`` subclass so arithmetic and comparison are free, with a validating
    constructor that rejects the unit errors (seconds/millis passed as nanos) that
    are otherwise invisible until a backtest silently spans four centuries.
    """

    __slots__ = ()

    def __new__(cls, value: Any) -> Self:
        if isinstance(value, bool):
            raise TypeError("bool is not a valid timestamp")
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"non-finite timestamp: {value!r}")
            value = int(value)
        elif not isinstance(value, int):
            raise TypeError(f"cannot convert {type(value).__name__} to UnixNanos")
        if value < 0:
            raise ValueError(f"timestamp must not be negative, got {value}")
        if value != 0 and not _MIN_PLAUSIBLE_NANOS <= value <= _MAX_PLAUSIBLE_NANOS:
            raise ValueError(
                f"timestamp {value} outside plausible range "
                f"[{_MIN_PLAUSIBLE_NANOS}, {_MAX_PLAUSIBLE_NANOS}] — "
                "likely seconds or milliseconds passed where nanoseconds were expected"
            )
        return super().__new__(cls, value)

    @classmethod
    def from_seconds(cls, seconds: float) -> UnixNanos:
        return cls(int(seconds * NANOS_PER_SECOND))

    @classmethod
    def from_millis(cls, millis: int) -> UnixNanos:
        return cls(int(millis) * 1_000_000)

    @classmethod
    def from_iso(cls, text: str) -> UnixNanos:
        from datetime import datetime

        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            raise ValueError(f"naive datetime is ambiguous: {text!r} (supply a UTC offset)")
        return cls(int(dt.timestamp() * NANOS_PER_SECOND))

    @property
    def as_millis(self) -> int:
        return int(self) // 1_000_000

    @property
    def as_seconds(self) -> float:
        return int(self) / NANOS_PER_SECOND

    def to_iso(self) -> str:
        from datetime import UTC, datetime

        return datetime.fromtimestamp(int(self) / NANOS_PER_SECOND, tz=UTC).isoformat()

    def __repr__(self) -> str:
        return f"UnixNanos({int(self)})"

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        from pydantic_core import core_schema

        return core_schema.no_info_plain_validator_function(
            lambda v: v if isinstance(v, cls) else cls(v),
            serialization=core_schema.plain_serializer_function_ser_schema(int),
        )
