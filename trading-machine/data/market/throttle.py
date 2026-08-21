"""Client-side rate limiting.

Waiting for a token is cheap; getting rate-limited is expensive and on many venues
escalates to a temporary ban, which is an outage. The rate limiter is a risk control
that happens to live in the networking layer (ADR-005, EXECUTION_ARCHITECTURE.md
sec. 6).

Weighted per-request cost matters: venues price endpoints differently, and an order
book fetch is not a ticker fetch.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

from core.clock import Clock

__all__ = ["RateLimiter"]

_NANOS_PER_MINUTE = 60_000_000_000


@dataclass
class RateLimiter:
    """Rolling-window limiter with weighted costs.

    A rolling window (rather than a leaky bucket) is chosen because venues publish
    their limits as "N weight per minute", and modelling the published shape
    directly avoids a translation that would have to be re-derived per venue.
    """

    limit_per_minute: int
    clock: Clock
    window_ns: int = _NANOS_PER_MINUTE
    _entries: deque[tuple[int, int]] = field(default_factory=deque, repr=False)
    _consumed: int = 0
    throttle_count: int = 0

    def __post_init__(self) -> None:
        if self.limit_per_minute <= 0:
            raise ValueError("limit_per_minute must be positive")

    def _expire(self, now: int) -> None:
        cutoff = now - self.window_ns
        while self._entries and self._entries[0][0] <= cutoff:
            _, cost = self._entries.popleft()
            self._consumed -= cost

    @property
    def consumed(self) -> int:
        self._expire(int(self.clock.timestamp_ns()))
        return self._consumed

    @property
    def available(self) -> int:
        return max(0, self.limit_per_minute - self.consumed)

    def try_acquire(self, cost: int = 1) -> bool:
        """Take ``cost`` weight if available. Non-blocking."""
        if cost <= 0:
            raise ValueError("cost must be positive")
        now = int(self.clock.timestamp_ns())
        self._expire(now)
        if self._consumed + cost > self.limit_per_minute:
            return False
        self._entries.append((now, cost))
        self._consumed += cost
        return True

    def wait_ns(self, cost: int = 1) -> int:
        """Nanoseconds until ``cost`` weight would be available. Zero if now."""
        now = int(self.clock.timestamp_ns())
        self._expire(now)
        if self._consumed + cost <= self.limit_per_minute:
            return 0
        # Wait precisely until enough of the oldest entries expire, rather than
        # backing off blindly and wasting budget.
        freed = 0
        needed = self._consumed + cost - self.limit_per_minute
        for ts, entry_cost in self._entries:
            freed += entry_cost
            if freed >= needed:
                return max(0, ts + self.window_ns - now)
        return self.window_ns

    async def acquire(self, cost: int = 1) -> None:
        """Wait until ``cost`` weight is available, then take it."""
        while not self.try_acquire(cost):
            self.throttle_count += 1
            delay = self.wait_ns(cost)
            await asyncio.sleep(max(delay, 1_000_000) / 1e9)

    def reset(self) -> None:
        self._entries.clear()
        self._consumed = 0
