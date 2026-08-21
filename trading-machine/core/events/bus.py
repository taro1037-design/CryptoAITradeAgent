"""The message bus and the event store.

Two mechanisms live here, and both are load-bearing.

**Registered publishers (ADR-001).** An endpoint may declare a single authorised
publisher. Publishing to it from anywhere else raises. This is what makes "the risk
engine is a mandatory hop" a structural fact rather than a review checklist item:
the execution engine subscribes to a command endpoint that only the risk engine may
write to, so there is no reference a strategy could hold that would let it skip the
gate.

**Capture at the dispatch boundary (ADR-004).** The store taps ``publish`` itself,
so every state-affecting message is captured by construction. Nothing has to
remember to log, and a component that forgets cannot create a gap.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from core.events.types import Event, EventType

__all__ = ["EventStore", "InMemoryEventStore", "MessageBus", "PublisherNotAuthorised"]

logger = logging.getLogger(__name__)

Handler = Callable[[Event], None]


class PublisherNotAuthorised(RuntimeError):
    """Raised when a component publishes to an endpoint it does not own.

    This is a containment breach, not a routing mistake. It means something tried
    to reach the execution layer without passing the risk gate.
    """


class EventStore:
    """Durable authority for state-affecting history (ADR-004)."""

    def append(self, event: Event) -> bool:
        """Append an event. Returns False if it was a duplicate (idempotent)."""
        raise NotImplementedError

    def replay(
        self,
        *,
        event_types: frozenset[EventType] | None = None,
        correlation_id: str | None = None,
        since_ns: int | None = None,
    ) -> Iterator[Event]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


@dataclass
class InMemoryEventStore(EventStore):
    """Ordered, deduplicating in-memory store.

    Deduplication is by ``event_id``, which is content-derived — so a reconciliation
    run twice, or a websocket redelivery, collapses to one entry rather than two.
    """

    _events: list[Event] = field(default_factory=list)
    _seen: set[str] = field(default_factory=set)
    duplicate_count: int = 0

    def append(self, event: Event) -> bool:
        if event.event_id in self._seen:
            self.duplicate_count += 1
            return False
        self._seen.add(event.event_id)
        self._events.append(event)
        return True

    def replay(
        self,
        *,
        event_types: frozenset[EventType] | None = None,
        correlation_id: str | None = None,
        since_ns: int | None = None,
    ) -> Iterator[Event]:
        for event in self._events:
            if event_types is not None and event.event_type not in event_types:
                continue
            if correlation_id is not None and event.correlation_id != correlation_id:
                continue
            if since_ns is not None and int(event.timestamp) < since_ns:
                continue
            yield event

    def __len__(self) -> int:
        return len(self._events)

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def clear(self) -> None:
        self._events.clear()
        self._seen.clear()
        self.duplicate_count = 0


class MessageBus:
    """Typed pub/sub with publisher authorisation and dispatch-boundary capture."""

    def __init__(self, store: EventStore | None = None) -> None:
        self._handlers: dict[EventType, list[tuple[str, Handler]]] = defaultdict(list)
        self._wildcard: list[tuple[str, Handler]] = []
        self._owners: dict[EventType, str] = {}
        self._store = store
        self._published = 0
        self._dispatch_errors = 0

    # --- authorisation ----------------------------------------------------------
    def register_publisher(self, event_type: EventType, owner: str) -> None:
        """Declare ``owner`` the sole component permitted to publish ``event_type``.

        Registration is idempotent for the same owner and refuses a different one:
        two components claiming the same endpoint is a wiring bug that must fail at
        startup, not a race to be resolved at runtime.
        """
        existing = self._owners.get(event_type)
        if existing is not None and existing != owner:
            raise PublisherNotAuthorised(
                f"{event_type} is already owned by {existing!r}; {owner!r} cannot claim it"
            )
        self._owners[event_type] = owner

    def owner_of(self, event_type: EventType) -> str | None:
        return self._owners.get(event_type)

    # --- subscription -----------------------------------------------------------
    def subscribe(self, event_type: EventType, handler: Handler, *, name: str = "") -> None:
        self._handlers[event_type].append((name or getattr(handler, "__qualname__", "?"), handler))

    def subscribe_all(self, handler: Handler, *, name: str = "") -> None:
        self._wildcard.append((name or getattr(handler, "__qualname__", "?"), handler))

    def unsubscribe(self, event_type: EventType, handler: Handler) -> None:
        self._handlers[event_type] = [
            entry for entry in self._handlers[event_type] if entry[1] is not handler
        ]

    def subscriber_count(self, event_type: EventType) -> int:
        return len(self._handlers[event_type]) + len(self._wildcard)

    # --- publication ------------------------------------------------------------
    def publish(self, event: Event, *, publisher: str | None = None) -> None:
        """Capture, then dispatch.

        Capture happens **before** dispatch so that an event is durably recorded
        even if a handler raises. A handler failure must never erase the record of
        what happened.
        """
        owner = self._owners.get(event.event_type)
        if owner is not None and publisher != owner:
            raise PublisherNotAuthorised(
                f"{event.event_type} may only be published by {owner!r}, "
                f"but {publisher!r} attempted to. This endpoint is a containment "
                f"boundary; publishing to it out of band would bypass a gate."
            )

        if self._store is not None and event.is_state_affecting:
            self._store.append(event)
        self._published += 1

        for name, handler in (*self._handlers[event.event_type], *self._wildcard):
            try:
                handler(event)
            except Exception:
                # A subscriber must not be able to take down the bus: one broken
                # analytics handler cannot be allowed to stop order processing.
                self._dispatch_errors += 1
                logger.exception(
                    "handler %s failed on %s (event_id=%s)", name, event.event_type, event.event_id
                )

    @property
    def published_count(self) -> int:
        return self._published

    @property
    def dispatch_error_count(self) -> int:
        return self._dispatch_errors

    @property
    def store(self) -> EventStore | None:
        return self._store

    def stats(self) -> dict[str, Any]:
        return {
            "published": self._published,
            "dispatch_errors": self._dispatch_errors,
            "stored": len(self._store) if self._store is not None else 0,
            "duplicates": getattr(self._store, "duplicate_count", 0),
            "owned_endpoints": {k.value: v for k, v in sorted(self._owners.items())},
        }
