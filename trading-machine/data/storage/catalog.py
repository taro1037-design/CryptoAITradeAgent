"""The bitemporal data catalog.

Every row is keyed by both ``ts_event`` (when it happened) and ``ts_init`` (when we
learned it). This supports the query that matters for honest research:

    "Reconstruct the market state as we knew it at wall-clock time T"
      -> ts_event <= T AND ts_init <= T

Not merely ``ts_event <= T``. The difference is the whole class of bugs where a
backtest uses a correction, a late-arriving trade, or a revised value that did not
exist yet at the decision moment. A revision that arrived on Tuesday is not
available to a decision made on Monday, even though it describes Monday
(DATA_ARCHITECTURE.md sec. 3.2).
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from core.domain.enums import DataQuality
from core.domain.identifiers import InstrumentId
from core.domain.market import Candle, Instrument
from core.domain.primitives import Price, Quantity, UnixNanos
from data.market.interfaces import HistoricalDataProvider

__all__ = ["DataCatalog", "DataQualityReport"]


class DataQualityReport:
    """Measured quality of a loaded series.

    Attached to every research run: a backtest whose data had a 3% gap rate is a
    different claim from one with 0.01%, and the report must say which one it is.
    """

    __slots__ = (
        "bars_expected", "bars_present", "duplicate_count", "gap_count",
        "instrument_id", "largest_gap_ns", "non_ok_quality", "timeframe",
    )

    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        timeframe: str,
        bars_present: int,
        bars_expected: int,
        gap_count: int,
        largest_gap_ns: int,
        duplicate_count: int,
        non_ok_quality: dict[str, int],
    ) -> None:
        self.instrument_id = instrument_id
        self.timeframe = timeframe
        self.bars_present = bars_present
        self.bars_expected = bars_expected
        self.gap_count = gap_count
        self.largest_gap_ns = largest_gap_ns
        self.duplicate_count = duplicate_count
        self.non_ok_quality = non_ok_quality

    @property
    def completeness(self) -> float:
        return self.bars_present / self.bars_expected if self.bars_expected else 1.0

    @property
    def gap_rate(self) -> float:
        return 1.0 - self.completeness

    @property
    def is_clean(self) -> bool:
        return self.gap_count == 0 and self.duplicate_count == 0 and not self.non_ok_quality

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": str(self.instrument_id),
            "timeframe": self.timeframe,
            "bars_present": self.bars_present,
            "bars_expected": self.bars_expected,
            "completeness": round(self.completeness, 6),
            "gap_count": self.gap_count,
            "largest_gap_ns": self.largest_gap_ns,
            "duplicate_count": self.duplicate_count,
            "non_ok_quality": self.non_ok_quality,
            "is_clean": self.is_clean,
        }

    def __repr__(self) -> str:
        return (
            f"DataQualityReport({self.instrument_id}, {self.timeframe}, "
            f"completeness={self.completeness:.4f}, gaps={self.gap_count})"
        )


class DataCatalog(HistoricalDataProvider):
    """Append-only bitemporal store of bars, with quality measurement.

    Backed by newline-delimited JSON. Not the fastest possible layout — Parquet
    would be — but the storage engine is a deferred decision (it depends on volume
    and query shape, neither of which is known yet), and the *interface* is what the
    rest of the system depends on.
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self._root = Path(root) if root is not None else None
        self._bars: dict[tuple[InstrumentId, str], list[Candle]] = defaultdict(list)
        self._instruments: dict[InstrumentId, Instrument] = {}
        self._seen: set[tuple[InstrumentId, str, int]] = set()
        self._duplicates = 0
        if self._root is not None:
            self._root.mkdir(parents=True, exist_ok=True)

    # --- ingestion ---------------------------------------------------------------
    def add_instrument(self, instrument: Instrument) -> None:
        self._instruments[instrument.instrument_id] = instrument

    def write_candles(self, candles: Iterable[Candle]) -> int:
        """Append bars. Returns the number newly stored (duplicates are skipped).

        A forming bar is never stored: the catalog holds facts, and a bar that has
        not closed is not one yet.
        """
        written = 0
        for candle in candles:
            if not candle.is_closed:
                continue
            key = (candle.instrument_id, candle.timeframe)
            dedup = (candle.instrument_id, candle.timeframe, int(candle.ts_event))
            if dedup in self._seen:
                self._duplicates += 1
                continue
            self._seen.add(dedup)
            self._bars[key].append(candle)
            written += 1
        for key in self._bars:
            self._bars[key].sort(key=lambda c: int(c.ts_event))
        return written

    @property
    def duplicate_count(self) -> int:
        return self._duplicates

    # --- retrieval ---------------------------------------------------------------
    def load_candles(
        self,
        instrument_id: InstrumentId,
        timeframe: str,
        *,
        start: UnixNanos | None = None,
        end: UnixNanos | None = None,
        known_at: UnixNanos | None = None,
    ) -> Sequence[Candle]:
        """Load bars in ``[start, end)``.

        ``known_at`` is the bitemporal filter: with it set, only bars we had
        *ingested* by that time are returned. Without it, only event time is
        filtered — correct for a clean historical load, wrong for simulating what a
        live system would have seen.

        A bar is admitted on its **close**, so a bar still forming at ``end`` is
        excluded rather than silently truncating the future into the present.
        """
        bars = self._bars.get((instrument_id, timeframe), [])
        out: list[Candle] = []
        for bar in bars:
            if start is not None and int(bar.ts_event) < int(start):
                continue
            if end is not None and int(bar.ts_close) > int(end):
                continue
            if known_at is not None and int(bar.ts_init) > int(known_at):
                continue
            out.append(bar)
        return out

    def available_range(
        self, instrument_id: InstrumentId, timeframe: str
    ) -> tuple[UnixNanos, UnixNanos] | None:
        bars = self._bars.get((instrument_id, timeframe), [])
        if not bars:
            return None
        return bars[0].ts_event, bars[-1].ts_close

    def load_instruments(self) -> Sequence[Instrument]:
        return tuple(self._instruments.values())

    def instrument(self, instrument_id: InstrumentId) -> Instrument | None:
        return self._instruments.get(instrument_id)

    def universe_at(self, ts: UnixNanos) -> tuple[Instrument, ...]:
        """Point-in-time universe including instruments later delisted (ADR-017)."""
        return tuple(i for i in self._instruments.values() if i.was_live_at(ts))

    @property
    def vintage_hash(self) -> str:
        """Content hash over every stored bar.

        Two runs against the same hash are comparable; a differing hash attributes
        a changed result to data revision rather than to code.
        """
        digest = hashlib.sha256()
        for key in sorted(self._bars, key=lambda k: (str(k[0]), k[1])):
            digest.update(f"{key[0]}|{key[1]}".encode())
            for bar in self._bars[key]:
                digest.update(
                    f"{int(bar.ts_event)}|{bar.open}|{bar.high}|{bar.low}|"
                    f"{bar.close}|{bar.volume}".encode()
                )
        return digest.hexdigest()[:16]

    # --- quality -----------------------------------------------------------------
    def quality_report(
        self, instrument_id: InstrumentId, timeframe: str, *, expected_interval_ns: int
    ) -> DataQualityReport:
        """Measure gaps and quality flags in a stored series."""
        bars = self._bars.get((instrument_id, timeframe), [])
        if not bars:
            return DataQualityReport(
                instrument_id=instrument_id,
                timeframe=timeframe,
                bars_present=0,
                bars_expected=0,
                gap_count=0,
                largest_gap_ns=0,
                duplicate_count=0,
                non_ok_quality={},
            )

        gap_count = 0
        largest_gap = 0
        for prev, cur in itertools.pairwise(bars):
            delta = int(cur.ts_event) - int(prev.ts_event)
            if delta > expected_interval_ns:
                gap_count += 1
                largest_gap = max(largest_gap, delta - expected_interval_ns)

        span = int(bars[-1].ts_event) - int(bars[0].ts_event)
        expected = span // expected_interval_ns + 1 if expected_interval_ns else len(bars)

        non_ok: dict[str, int] = defaultdict(int)
        for bar in bars:
            if bar.quality is not DataQuality.OK:
                non_ok[bar.quality.value] += 1

        return DataQualityReport(
            instrument_id=instrument_id,
            timeframe=timeframe,
            bars_present=len(bars),
            bars_expected=expected,
            gap_count=gap_count,
            largest_gap_ns=largest_gap,
            duplicate_count=self._duplicates,
            non_ok_quality=dict(non_ok),
        )

    # --- persistence -------------------------------------------------------------
    def _path_for(self, instrument_id: InstrumentId, timeframe: str) -> Path:
        assert self._root is not None
        safe = str(instrument_id).replace("/", "_")
        directory = self._root / safe
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{timeframe}.ndjson"

    def persist(self) -> int:
        """Write every series to disk. Returns the number of bars written."""
        if self._root is None:
            raise ValueError("catalog has no root path; construct with one to persist")
        total = 0
        for (instrument_id, timeframe), bars in self._bars.items():
            path = self._path_for(instrument_id, timeframe)
            with path.open("w", encoding="utf-8") as handle:
                for bar in bars:
                    handle.write(bar.model_dump_json() + "\n")
                    total += 1
        instruments_path = self._root / "instruments.ndjson"
        with instruments_path.open("w", encoding="utf-8") as handle:
            for instrument in self._instruments.values():
                handle.write(instrument.model_dump_json() + "\n")
        return total

    def load_from_disk(self) -> int:
        """Rehydrate from disk. Returns the number of bars loaded."""
        if self._root is None or not self._root.exists():
            return 0
        instruments_path = self._root / "instruments.ndjson"
        if instruments_path.exists():
            for line in instruments_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.add_instrument(Instrument.model_validate(json.loads(line)))
        total = 0
        for path in sorted(self._root.glob("*/*.ndjson")):
            candles = [
                Candle.model_validate(json.loads(line))
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            total += self.write_candles(candles)
        return total

    def stats(self) -> dict[str, Any]:
        return {
            "series": len(self._bars),
            "bars": sum(len(v) for v in self._bars.values()),
            "instruments": len(self._instruments),
            "duplicates": self._duplicates,
            "vintage_hash": self.vintage_hash,
        }


def synthesize_candles(
    instrument_id: InstrumentId,
    *,
    start: UnixNanos,
    count: int,
    interval_ns: int,
    seed: int = 42,
    start_price: float = 50_000.0,
    volatility: float = 0.01,
    drift: float = 0.0,
    timeframe: str = "1h",
    price_precision: int = 2,
    size_precision: int = 4,
) -> list[Candle]:
    """Generate a deterministic synthetic price series for tests and demos.

    Seeded so a given seed always produces the same series — the whole test suite
    depends on that. This is a geometric random walk with no predictable structure;
    it is scaffolding for exercising the machinery, never evidence about a strategy.
    """
    import random

    rng = random.Random(seed)
    out: list[Candle] = []
    price = start_price
    for i in range(count):
        ts_open = UnixNanos(int(start) + i * interval_ns)
        ts_close = UnixNanos(int(ts_open) + interval_ns)
        open_price = price
        shock = rng.gauss(drift, volatility)
        close_price = max(open_price * (1.0 + shock), 0.01)
        high = max(open_price, close_price) * (1.0 + abs(rng.gauss(0, volatility / 2)))
        low = min(open_price, close_price) * (1.0 - abs(rng.gauss(0, volatility / 2)))
        volume = abs(rng.gauss(100, 30)) + 1.0
        out.append(
            Candle(
                instrument_id=instrument_id,
                timeframe=timeframe,
                ts_event=ts_open,
                ts_init=ts_close,
                ts_close=ts_close,
                open=Price(open_price, price_precision),
                high=Price(high, price_precision),
                low=Price(low, price_precision),
                close=Price(close_price, price_precision),
                volume=Quantity(volume, size_precision),
                is_closed=True,
                source="synthetic",
            )
        )
        price = close_price
    return out
