"""The clock port (ADR-003).

Domain code obtains time **only** from an injected clock. ``datetime.now()``,
``time.time()``, and friends are lint-banned outside this module and checked by
``tests/adversarial/test_determinism.py``.

Three properties depend on this:

* **Determinism** — a research run is reproducible from
  ``(data, config, code, seed)`` only if nothing reads ambient time.
* **Backtest/live parity** — the same strategy object runs in all three
  environments because it never knows which clock it holds.
* **Lookahead prevention** — ``TestClock`` is advanced by the data stream, so a
  strategy cannot observe a time its data has not reached.

It is also the single hardest thing to retrofit: one ``datetime.now()`` buried in
a feature computation is invisible until a backtest is irreproducible.
"""

from __future__ import annotations

import heapq
import itertools
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from core.domain.primitives import UnixNanos

__all__ = ["Clock", "LiveClock", "TestClock", "TimerEvent"]


@dataclass(frozen=True, slots=True)
class TimerEvent:
    name: str
    ts: UnixNanos
    payload: Any = None


@dataclass(order=True, slots=True)
class _ScheduledTimer:
    """Heap entry. ``seq`` breaks ties so firing order is total and deterministic."""

    ts: int
    seq: int
    name: str = field(compare=False)
    callback: Callable[[TimerEvent], None] | None = field(compare=False, default=None)
    interval_ns: int | None = field(compare=False, default=None)
    payload: Any = field(compare=False, default=None)
    cancelled: bool = field(compare=False, default=False)


class Clock(ABC):
    """Time source and timer scheduler."""

    def __init__(self) -> None:
        self._timers: list[_ScheduledTimer] = []
        self._by_name: dict[str, _ScheduledTimer] = {}
        self._seq = itertools.count()

    @abstractmethod
    def timestamp_ns(self) -> UnixNanos:
        """Current time. The only legitimate source of "now" in the system."""

    def now_iso(self) -> str:
        return self.timestamp_ns().to_iso()

    def set_timer(
        self,
        name: str,
        interval_ns: int,
        callback: Callable[[TimerEvent], None] | None = None,
        *,
        payload: Any = None,
        start_ns: int | None = None,
    ) -> None:
        """Schedule a repeating timer. Re-registering a name replaces it."""
        if interval_ns <= 0:
            raise ValueError("interval_ns must be positive")
        self.cancel_timer(name)
        first = start_ns if start_ns is not None else int(self.timestamp_ns()) + interval_ns
        timer = _ScheduledTimer(
            ts=first,
            seq=next(self._seq),
            name=name,
            callback=callback,
            interval_ns=interval_ns,
            payload=payload,
        )
        heapq.heappush(self._timers, timer)
        self._by_name[name] = timer

    def set_alert(
        self,
        name: str,
        at_ns: int,
        callback: Callable[[TimerEvent], None] | None = None,
        *,
        payload: Any = None,
    ) -> None:
        """Schedule a one-shot alert."""
        self.cancel_timer(name)
        timer = _ScheduledTimer(
            ts=int(at_ns), seq=next(self._seq), name=name, callback=callback, payload=payload
        )
        heapq.heappush(self._timers, timer)
        self._by_name[name] = timer

    def cancel_timer(self, name: str) -> None:
        # Tombstone rather than heap removal: O(log n) amortised, and the entry is
        # skipped when it surfaces.
        existing = self._by_name.pop(name, None)
        if existing is not None:
            existing.cancelled = True

    def cancel_all_timers(self) -> None:
        for timer in self._timers:
            timer.cancelled = True
        self._timers.clear()
        self._by_name.clear()

    @property
    def timer_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_name))

    def _drain_due(self, up_to_ns: int) -> list[TimerEvent]:
        """Pop and re-arm every timer due at or before ``up_to_ns``, in order."""
        fired: list[TimerEvent] = []
        while self._timers and self._timers[0].ts <= up_to_ns:
            timer = heapq.heappop(self._timers)
            if timer.cancelled:
                continue
            if self._by_name.get(timer.name) is not timer:
                continue  # superseded by a re-registration
            event = TimerEvent(name=timer.name, ts=UnixNanos(timer.ts), payload=timer.payload)
            fired.append(event)
            if timer.interval_ns is not None:
                rearmed = _ScheduledTimer(
                    ts=timer.ts + timer.interval_ns,
                    seq=next(self._seq),
                    name=timer.name,
                    callback=timer.callback,
                    interval_ns=timer.interval_ns,
                    payload=timer.payload,
                )
                heapq.heappush(self._timers, rearmed)
                self._by_name[timer.name] = rearmed
            else:
                self._by_name.pop(timer.name, None)
            if timer.callback is not None:
                timer.callback(event)
        return fired


class TestClock(Clock):
    """A clock advanced explicitly, for research and deterministic tests.

    Time never moves on its own. ``advance_to`` fires every timer due in the
    interval, in ``(ts, seq)`` order, so two runs over the same data fire the same
    timers in the same order.
    """

    __test__ = False  # a production class, not a pytest collection target

    def __init__(self, initial_ns: int | UnixNanos = 0) -> None:
        super().__init__()
        self._now = int(initial_ns)

    def timestamp_ns(self) -> UnixNanos:
        return UnixNanos(self._now)

    def set_time(self, ts_ns: int | UnixNanos) -> None:
        """Jump to a time without firing timers. For fixture setup only."""
        self._now = int(ts_ns)

    def advance_to(self, ts_ns: int | UnixNanos) -> list[TimerEvent]:
        """Advance to ``ts_ns``, firing due timers in deterministic order."""
        target = int(ts_ns)
        if target < self._now:
            raise ValueError(
                f"cannot rewind TestClock from {self._now} to {target}; "
                "time is monotonic within a run"
            )
        fired = self._drain_due(target)
        self._now = target
        return fired

    def advance_by(self, delta_ns: int) -> list[TimerEvent]:
        if delta_ns < 0:
            raise ValueError("delta_ns must not be negative")
        return self.advance_to(self._now + delta_ns)


class LiveClock(Clock):
    """Wall-clock time for paper and live trading.

    ``time.time_ns()`` is used deliberately rather than ``datetime.now()``: it is
    the system's only sanctioned wall-clock read, and confining it to one line
    makes the lint rule that enforces ADR-003 trivially checkable.
    """

    def __init__(self, offset_ns: int = 0) -> None:
        super().__init__()
        self._offset_ns = offset_ns

    def timestamp_ns(self) -> UnixNanos:
        return UnixNanos(time.time_ns() + self._offset_ns)

    @property
    def offset_ns(self) -> int:
        """Measured offset against venue server time, applied to every read."""
        return self._offset_ns

    def set_offset_ns(self, offset_ns: int) -> None:
        """Apply a measured venue-clock offset.

        Correcting the offset does not make drift harmless: sustained drift beyond
        the configured threshold still halts trading, because a system that does not
        know what time it is cannot honour a time-boxed order
        (DATA_ARCHITECTURE.md sec. 2.5).
        """
        self._offset_ns = int(offset_ns)

    def poll_timers(self) -> list[TimerEvent]:
        """Fire any timers now due. Called by the runtime loop."""
        return self._drain_due(int(self.timestamp_ns()))
