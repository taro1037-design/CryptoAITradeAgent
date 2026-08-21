"""The ingestion pipeline.

Six stages (DATA_ARCHITECTURE.md sec. 2.2):

    decode -> normalize -> validate -> deduplicate -> sequence-check -> timestamp

Rejections are **quarantined, not discarded**: a malformed frame is evidence about
a venue change, and throwing it away destroys the only clue. Every stage emits
counters, and the counters go into the run manifest so a research result carries
the quality of the data that produced it.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.clock import Clock
from core.domain.enums import DataQuality
from core.domain.identifiers import InstrumentId
from core.domain.market import Candle, Tick
from core.events import Event, EventType, MessageBus, Severity
from core.state import Cache

__all__ = ["IngestionService", "IngestionStats"]

logger = logging.getLogger(__name__)


@dataclass
class IngestionStats:
    """Per-stage counters. Reported, not merely logged."""

    accepted: int = 0
    rejected_invalid: int = 0
    rejected_duplicate: int = 0
    rejected_future: int = 0
    gaps_detected: int = 0
    partial_bars_dropped: int = 0
    clock_drift_ns: int = 0
    quarantine: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "rejected_invalid": self.rejected_invalid,
            "rejected_duplicate": self.rejected_duplicate,
            "rejected_future": self.rejected_future,
            "gaps_detected": self.gaps_detected,
            "partial_bars_dropped": self.partial_bars_dropped,
            "clock_drift_ns": self.clock_drift_ns,
            "quarantined": len(self.quarantine),
        }


class IngestionService:
    """Validates, deduplicates, and sequence-checks incoming market data."""

    MAX_QUARANTINE = 100

    def __init__(
        self,
        cache: Cache,
        clock: Clock,
        bus: MessageBus | None = None,
        *,
        expected_intervals_ns: dict[str, int] | None = None,
        source: str = "ingestion",
    ) -> None:
        self._cache = cache
        self._clock = clock
        self._bus = bus
        self._source = source
        self._intervals = expected_intervals_ns or {}
        self._last_bar_ts: dict[tuple[InstrumentId, str], int] = {}
        self._seen_ticks: set[str] = set()
        self.stats = IngestionStats()
        self.per_instrument: dict[InstrumentId, IngestionStats] = defaultdict(IngestionStats)

    def _quarantine(self, reason: str, record: Any) -> None:
        """Retain a rejected record for forensics, bounded so it cannot grow unbounded."""
        if len(self.stats.quarantine) < self.MAX_QUARANTINE:
            self.stats.quarantine.append({"reason": reason, "record": repr(record)[:500]})

    def _emit(
        self,
        event_type: EventType,
        payload: dict[str, Any],
        *,
        severity: Severity = Severity.INFO,
        dedup_key: str | None = None,
    ) -> None:
        if self._bus is None:
            return
        self._bus.publish(
            Event.create(
                event_type,
                timestamp=self._clock.timestamp_ns(),
                source=self._source,
                correlation_id=payload.get("correlation_id", "ingestion"),
                payload=payload,
                severity=severity,
                dedup_key=dedup_key,
            )
        )

    # --- candles ------------------------------------------------------------------
    def ingest_candles(self, candles: Iterable[Candle]) -> int:
        """Ingest bars. Returns the count accepted into the cache."""
        accepted = 0
        for candle in candles:
            if self._ingest_candle(candle):
                accepted += 1
        return accepted

    def _ingest_candle(self, candle: Candle) -> bool:
        stats = self.per_instrument[candle.instrument_id]
        now = int(self._clock.timestamp_ns())

        # A bar that closes in the future has not happened yet. Accepting it would
        # be lookahead, and it is the single most common ingestion bug.
        if int(candle.ts_close) > now:
            self.stats.rejected_future += 1
            stats.rejected_future += 1
            self._quarantine("bar closes in the future", candle)
            return False

        if not candle.is_closed:
            self.stats.partial_bars_dropped += 1
            stats.partial_bars_dropped += 1
            return False

        key = (candle.instrument_id, candle.timeframe)
        last = self._last_bar_ts.get(key)
        ts = int(candle.ts_event)

        if last is not None:
            if ts == last:
                self.stats.rejected_duplicate += 1
                stats.rejected_duplicate += 1
                return False
            if ts < last:
                # Out-of-order arrival. The catalog handles backfill; the live cache
                # must not rewind, because rewinding market state is invisible and
                # corrupts every downstream computation.
                self.stats.rejected_duplicate += 1
                stats.rejected_duplicate += 1
                self._quarantine("out-of-order bar", candle)
                return False
            interval = self._intervals.get(candle.timeframe)
            if interval and ts - last > interval:
                missing = (ts - last) // interval - 1
                self.stats.gaps_detected += 1
                stats.gaps_detected += 1
                self._emit(
                    EventType.DATA_GAP,
                    {
                        "instrument": str(candle.instrument_id),
                        "timeframe": candle.timeframe,
                        "missing_bars": missing,
                        "from_ns": last,
                        "to_ns": ts,
                    },
                    severity=Severity.WARNING,
                    dedup_key=f"gap:{candle.instrument_id}:{candle.timeframe}:{last}:{ts}",
                )

        self._last_bar_ts[key] = ts
        self._cache.update_bar(candle)
        self.stats.accepted += 1
        stats.accepted += 1
        self._emit(
            EventType.MARKET_DATA,
            {
                "instrument": str(candle.instrument_id),
                "timeframe": candle.timeframe,
                "ts_event": ts,
                "close": str(candle.close),
            },
        )
        return True

    # --- ticks --------------------------------------------------------------------
    def ingest_ticks(self, ticks: Iterable[Tick]) -> int:
        accepted = 0
        for tick in ticks:
            if self._ingest_tick(tick):
                accepted += 1
        return accepted

    def _ingest_tick(self, tick: Tick) -> bool:
        now = int(self._clock.timestamp_ns())
        if int(tick.ts_event) > now:
            self.stats.rejected_future += 1
            self._quarantine("tick from the future", tick)
            return False
        if tick.trade_id is not None:
            key = f"{tick.instrument_id}:{tick.trade_id}"
            if key in self._seen_ticks:
                self.stats.rejected_duplicate += 1
                return False
            self._seen_ticks.add(key)
        self._cache.update_tick(tick)
        self.stats.accepted += 1
        return True

    # --- staleness and drift --------------------------------------------------------
    def check_staleness(
        self, instrument_ids: Sequence[InstrumentId], timeframe: str, deadline_ns: int
    ) -> list[InstrumentId]:
        """Report instruments whose data has gone stale, emitting DATA_STALE.

        Staleness is a risk event, not a data event: acting on stale data is the
        failure, so the finding is published for the risk engine to act on.
        """
        now = self._clock.timestamp_ns()
        stale: list[InstrumentId] = []
        for instrument_id in instrument_ids:
            snapshot = self._cache.snapshot(instrument_id, now, timeframe)
            if snapshot.quality in (DataQuality.STALE, DataQuality.SUSPECT):
                stale.append(instrument_id)
                self._emit(
                    EventType.DATA_STALE,
                    {
                        "instrument": str(instrument_id),
                        "staleness_ns": snapshot.staleness_ns,
                        "deadline_ns": deadline_ns,
                        "quality": snapshot.quality.value,
                    },
                    severity=Severity.WARNING,
                    dedup_key=f"stale:{instrument_id}:{snapshot.staleness_ns // deadline_ns}",
                )
        return stale

    def record_clock_drift(self, venue_time_ns: int) -> int:
        """Measure and record drift against venue server time.

        Correcting an offset does not make drift harmless: a system that does not
        know what time it is cannot honour a time-boxed order, so sustained drift
        halts trading (the risk engine enforces the threshold).
        """
        drift = int(self._clock.timestamp_ns()) - int(venue_time_ns)
        self.stats.clock_drift_ns = drift
        return drift

    def report(self) -> dict[str, Any]:
        return {
            "totals": self.stats.to_dict(),
            "per_instrument": {
                str(k): v.to_dict()
                for k, v in sorted(self.per_instrument.items(), key=lambda kv: str(kv[0]))
            },
        }
