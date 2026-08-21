"""Typed identifiers and deterministic ID derivation.

Two rules from the audit drive this module:

1. **Deterministic client order IDs** make a repeated submission idempotent at the
   venue: either the venue accepted the first (and rejects the duplicate ID, which
   tells us the first succeeded) or it did not (and accepts this one). Combined
   with never blind-retrying an unknown-outcome write, the double-submit failure is
   closed from both directions (ADR-006).

2. **Content-derived synthetic IDs** make replay idempotent. A reconciliation run
   twice produces one set of events, not two, because identity is a pure function
   of the logical event (NautilusTrader's ID-determinism invariant).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Final, Self

__all__ = [
    "AdvisoryId",
    "ClientOrderId",
    "DecisionId",
    "EventId",
    "InstrumentId",
    "IntentId",
    "ModelId",
    "PositionId",
    "StrategyId",
    "TradeId",
    "VenueId",
    "VenueOrderId",
    "derive_id",
]

_HASH_LEN: Final = 16
_SAFE_CHARS: Final = re.compile(r"[^A-Za-z0-9._:/\-]")


def derive_id(namespace: str, *parts: Any, length: int = _HASH_LEN) -> str:
    """Deterministically derive a stable hex ID from a namespace and parts.

    Parts are joined with a delimiter that cannot appear in the stringified parts
    after escaping, so ``("ab", "c")`` and ``("a", "bc")`` never collide.
    """
    payload = "\x1f".join([namespace, *(str(p).replace("\x1f", "\x1f\x1f") for p in parts)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


class _Identifier(str):
    """A validated, immutable string identifier."""

    __slots__ = ()
    _MIN_LEN: int = 1
    _MAX_LEN: int = 128

    def __new__(cls, value: str) -> Self:
        if not isinstance(value, str):
            raise TypeError(f"{cls.__name__} must be a str, got {type(value).__name__}")
        value = value.strip()
        if not cls._MIN_LEN <= len(value) <= cls._MAX_LEN:
            raise ValueError(
                f"{cls.__name__} length must be in [{cls._MIN_LEN}, {cls._MAX_LEN}], "
                f"got {len(value)}"
            )
        return super().__new__(cls, value)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self)!r})"

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        from pydantic_core import core_schema

        return core_schema.no_info_plain_validator_function(
            lambda v: v if isinstance(v, cls) else cls(v),
            serialization=core_schema.plain_serializer_function_ser_schema(str),
        )


class VenueId(_Identifier):
    """An exchange, e.g. ``binance``. Lowercased for stable comparison."""

    __slots__ = ()
    _MAX_LEN = 32

    def __new__(cls, value: str) -> Self:
        return super().__new__(cls, str(value).strip().lower())


class InstrumentId(_Identifier):
    """Globally unique instrument handle: ``SYMBOL.VENUE`` (e.g. ``BTC/USDT.binance``).

    Venue-qualified because the same symbol on two venues is two instruments with
    different precision, fees, limits, and liquidity — treating them as one is a
    correctness error, not a convenience.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        text = str(value).strip()
        if "." not in text:
            raise ValueError(f"InstrumentId must be 'SYMBOL.VENUE', got {value!r}")
        symbol, _, venue = text.rpartition(".")
        if not symbol or not venue:
            raise ValueError(f"InstrumentId must be 'SYMBOL.VENUE', got {value!r}")
        return super().__new__(cls, f"{symbol}.{venue.lower()}")

    @classmethod
    def of(cls, symbol: str, venue: str | VenueId) -> InstrumentId:
        return cls(f"{symbol}.{venue}")

    @property
    def symbol(self) -> str:
        return self.rpartition(".")[0]

    @property
    def venue(self) -> VenueId:
        return VenueId(self.rpartition(".")[2])


class StrategyId(_Identifier):
    """Strategy handle: ``name-version`` (e.g. ``ema_cross-v1``).

    The version is part of the identity because a strategy's behaviour at version 2
    is not the strategy at version 1, and attributing their trades to one identity
    makes performance history meaningless.
    """

    __slots__ = ()
    _MAX_LEN = 64

    EXTERNAL: Final[str] = "EXTERNAL"  # venue-sourced, unclaimed by any strategy


class ModelId(_Identifier):
    __slots__ = ()
    _MAX_LEN = 64


class IntentId(_Identifier):
    __slots__ = ()


class DecisionId(_Identifier):
    __slots__ = ()


class AdvisoryId(_Identifier):
    __slots__ = ()


class EventId(_Identifier):
    __slots__ = ()


class PositionId(_Identifier):
    __slots__ = ()


class TradeId(_Identifier):
    """A venue fill identifier, or a deterministic synthetic one for reconciliation."""

    __slots__ = ()

    @classmethod
    def synthetic(cls, instrument_id: InstrumentId, ts_event: int, *parts: Any) -> TradeId:
        return cls(f"SYN-{derive_id('trade', instrument_id, ts_event, *parts)}")


class VenueOrderId(_Identifier):
    __slots__ = ()

    @classmethod
    def synthetic(cls, client_order_id: str, *parts: Any) -> VenueOrderId:
        return cls(f"SYN-{derive_id('venue_order', client_order_id, *parts)}")


class ClientOrderId(_Identifier):
    """Our own order identifier, sent to the venue.

    Derived deterministically from ``(strategy, intent, attempt)`` so that a repeat
    submission of the same logical order carries the same ID and is therefore
    idempotent at the venue.
    """

    __slots__ = ()
    _MAX_LEN = 64

    @classmethod
    def derive(
        cls,
        strategy_id: str,
        intent_id: str,
        attempt: int = 0,
        *,
        prefix: str = "TM",
        max_len: int = 36,
        charset_safe: bool = True,
    ) -> ClientOrderId:
        """Derive an ID that fits the venue's charset and length limits.

        ``max_len`` and ``charset_safe`` come from ``VenueCapabilities``; venues
        differ on both, and an ID the venue truncates is an ID that collides.
        """
        if attempt < 0:
            raise ValueError("attempt must not be negative")
        digest = derive_id("client_order", strategy_id, intent_id, attempt, length=24)
        candidate = f"{prefix}-{digest}"
        if charset_safe:
            candidate = _SAFE_CHARS.sub("", candidate)
        if len(candidate) > max_len:
            candidate = candidate[:max_len]
        if not candidate:
            raise ValueError("derived client order id is empty after applying venue constraints")
        return cls(candidate)
