"""Internal event types.

Every event carries the six mandatory fields from the build spec: ``event_id``,
``timestamp``, ``source``, ``correlation_id``, ``payload``, ``schema_version``.

``correlation_id`` is what makes a decision traceable end to end. It is set once at
the head of a causal chain (a market tick, a scheduled evaluation) and propagated
through every downstream event, so the full chain — data, signal, advisory,
decision, risk verdict, order, fill — is one query rather than a reconstruction
(design principle 6).

``event_id`` is derived from content, not from a counter or a random source, so
replaying the same logical event produces the same id and duplicates collapse
into idempotence rather than into two positions (NautilusTrader's ID-determinism
invariant).
"""

from __future__ import annotations

from enum import StrEnum, unique
from typing import Any, Self

from pydantic import Field, model_validator

from core.domain.identifiers import EventId, derive_id
from core.domain.market import DomainModel
from core.domain.primitives import UnixNanos

__all__ = ["Event", "EventType", "Severity"]

SCHEMA_VERSION = 1


@unique
class EventType(StrEnum):
    """The closed set of internal events."""

    MARKET_DATA = "MARKET_DATA"
    ORDERBOOK_UPDATE = "ORDERBOOK_UPDATE"
    SIGNAL_CREATED = "SIGNAL_CREATED"
    AI_ANALYSIS_COMPLETED = "AI_ANALYSIS_COMPLETED"
    RISK_CHECK_STARTED = "RISK_CHECK_STARTED"
    RISK_CHECK_FAILED = "RISK_CHECK_FAILED"
    ORDER_INTENT_CREATED = "ORDER_INTENT_CREATED"
    ORDER_SUBMITTED = "ORDER_SUBMITTED"
    ORDER_ACCEPTED = "ORDER_ACCEPTED"
    ORDER_REJECTED = "ORDER_REJECTED"
    PARTIAL_FILL = "PARTIAL_FILL"
    FULL_FILL = "FULL_FILL"
    POSITION_UPDATED = "POSITION_UPDATED"
    POSITION_CLOSED = "POSITION_CLOSED"
    MODEL_RETRAINED = "MODEL_RETRAINED"
    SYSTEM_WARNING = "SYSTEM_WARNING"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    KILL_SWITCH = "KILL_SWITCH"

    # --- lifecycle events the engines need beyond the spec's list ---
    ORDER_CANCELED = "ORDER_CANCELED"
    ORDER_EXPIRED = "ORDER_EXPIRED"
    RISK_CHECK_PASSED = "RISK_CHECK_PASSED"
    TRADING_STATE_CHANGED = "TRADING_STATE_CHANGED"
    RECONCILIATION_COMPLETED = "RECONCILIATION_COMPLETED"
    RECONCILIATION_MISMATCH = "RECONCILIATION_MISMATCH"
    DATA_STALE = "DATA_STALE"
    DATA_GAP = "DATA_GAP"
    ADVISORY_REJECTED = "ADVISORY_REJECTED"
    DECISION_RECORDED = "DECISION_RECORDED"

    @property
    def is_state_affecting(self) -> bool:
        """Whether this event changes durable state and must be captured.

        Market data is excluded: it lives in the data catalog, not the event store.
        Storing tick-rate data in an ordered log forces the log to be trimmed, and
        the log is exactly what you need after an incident
        (ARCHITECTURE.md sec. 8).
        """
        return self not in _NON_STATE_AFFECTING


_NON_STATE_AFFECTING = frozenset({EventType.MARKET_DATA, EventType.ORDERBOOK_UPDATE})


@unique
class Severity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class Event(DomainModel):
    """An immutable internal event."""

    event_id: EventId
    event_type: EventType
    timestamp: UnixNanos
    source: str = Field(min_length=1, description="Component that emitted this")
    correlation_id: str = Field(min_length=1, description="Ties one causal chain together")
    payload: dict[str, Any] = Field(default_factory=dict)
    schema_version: int = Field(default=SCHEMA_VERSION, ge=1)
    severity: Severity = Severity.INFO
    causation_id: EventId | None = Field(
        default=None, description="The event that directly caused this one"
    )

    @model_validator(mode="after")
    def _check_severity(self) -> Self:
        if self.event_type is EventType.SYSTEM_ERROR and self.severity is Severity.INFO:
            raise ValueError("SYSTEM_ERROR must not carry INFO severity")
        return self

    @classmethod
    def create(
        cls,
        event_type: EventType,
        *,
        timestamp: UnixNanos,
        source: str,
        correlation_id: str,
        payload: dict[str, Any] | None = None,
        severity: Severity = Severity.INFO,
        causation_id: EventId | None = None,
        dedup_key: str | None = None,
    ) -> Event:
        """Build an event with a content-derived id.

        ``dedup_key`` pins the identity when the payload is not itself a stable
        discriminator — e.g. a fill whose identity is the venue trade id. Two events
        with the same ``dedup_key`` are the same event and the store keeps one.
        """
        payload = payload or {}
        identity = dedup_key if dedup_key is not None else _stable_repr(payload)
        return cls(
            event_id=EventId(
                derive_id("event", event_type.value, int(timestamp), correlation_id, identity)
            ),
            event_type=event_type,
            timestamp=timestamp,
            source=source,
            correlation_id=correlation_id,
            payload=payload,
            severity=severity,
            causation_id=causation_id,
        )

    @property
    def is_state_affecting(self) -> bool:
        return self.event_type.is_state_affecting

    def caused(
        self,
        event_type: EventType,
        *,
        timestamp: UnixNanos,
        source: str,
        payload: dict[str, Any] | None = None,
        severity: Severity = Severity.INFO,
        dedup_key: str | None = None,
    ) -> Event:
        """Derive a downstream event, carrying the correlation chain forward."""
        return Event.create(
            event_type,
            timestamp=timestamp,
            source=source,
            correlation_id=self.correlation_id,
            payload=payload,
            severity=severity,
            causation_id=self.event_id,
            dedup_key=dedup_key,
        )


def _stable_repr(value: Any) -> str:
    """A canonical, order-independent repr for content hashing.

    ``json.dumps(sort_keys=True)`` would be the obvious choice but fails on the
    Decimal, enum, and value-object types that fill our payloads.
    """
    if isinstance(value, dict):
        items = ",".join(f"{k!s}={_stable_repr(value[k])}" for k in sorted(value, key=str))
        return "{" + items + "}"
    if isinstance(value, list | tuple):
        return "[" + ",".join(_stable_repr(v) for v in value) + "]"
    if isinstance(value, set | frozenset):
        return "{" + ",".join(sorted(_stable_repr(v) for v in value)) + "}"
    return str(value)
