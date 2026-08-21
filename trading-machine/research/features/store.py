"""Point-in-time feature computation.

The mechanical rule (DATA_ARCHITECTURE.md sec. 5.2):

    A strategy evaluating at decision time T may read a feature vector only if
    ``ts_available <= T``, where ``ts_available = ts_event + publication_lag``.

For a bar-derived feature the availability time is the bar's **close**, never its
open. That single rule prevents the largest family of lookahead bugs, and it is
enforced here rather than left to each strategy.

``warmup_satisfied`` is carried on every vector. A strategy must not consume a
vector whose warm-up is unmet, and the risk engine denies intents derived from one.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from core.domain.identifiers import InstrumentId
from core.domain.market import Candle
from core.domain.primitives import UnixNanos
from research.indicators.base import Indicator

__all__ = ["FeatureDefinition", "FeatureSet", "FeatureVector"]


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """Features for one instrument at one point in time."""

    instrument_id: InstrumentId
    ts_event: UnixNanos
    ts_available: UnixNanos
    feature_set_id: str
    feature_set_version: str
    values: dict[str, float]
    warmup_satisfied: bool

    def __post_init__(self) -> None:
        if int(self.ts_available) < int(self.ts_event):
            raise ValueError("ts_available precedes ts_event")

    def is_available_at(self, ts: UnixNanos) -> bool:
        return int(self.ts_available) <= int(ts)

    def get(self, name: str, default: float = float("nan")) -> float:
        return self.values.get(name, default)

    @property
    def input_hash(self) -> str:
        """Content hash of the feature values.

        Recorded on every prediction so a model output is re-derivable: given the
        hash you can retrieve the exact inputs and re-run the model, which turns
        debugging a bad prediction into a lookup (AI_ARCHITECTURE.md sec. 3).
        """
        payload = "|".join(f"{k}={self.values[k]:.10g}" for k in sorted(self.values))
        return hashlib.sha256(
            f"{self.feature_set_id}:{self.feature_set_version}:{payload}".encode()
        ).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class FeatureDefinition:
    """A named feature: an indicator plus the input series it reads."""

    name: str
    indicator: Indicator
    source: str = "close"  # close | open | high | low | volume

    @property
    def warmup_bars(self) -> int:
        return self.indicator.warmup_bars


@dataclass
class FeatureSet:
    """A versioned collection of features computed over a bar series."""

    feature_set_id: str
    definitions: Sequence[FeatureDefinition]
    version: str = "1"
    publication_lag_ns: int = 0
    _schema_hash: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        names = [d.name for d in self.definitions]
        if len(names) != len(set(names)):
            duplicates = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate feature names: {duplicates}")

    @property
    def warmup_bars(self) -> int:
        """Bars required before *every* feature in the set is valid."""
        return max((d.warmup_bars for d in self.definitions), default=0)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(d.name for d in self.definitions)

    @property
    def schema_hash(self) -> str:
        """Hash of the feature schema.

        A model artifact records this and refuses to load against a mismatched
        schema. Without the guard, a feature refactor silently produces a model
        consuming misaligned inputs — a failure that yields plausible numbers and
        no error (FreqAI's ``check_if_feature_list_matches_strategy``).
        """
        if not self._schema_hash:
            payload = "|".join(
                f"{d.name}:{d.source}:{type(d.indicator).__name__}:{d.warmup_bars}"
                for d in self.definitions
            )
            object.__setattr__(
                self,
                "_schema_hash",
                hashlib.sha256(f"{self.feature_set_id}:{self.version}:{payload}".encode())
                .hexdigest()[:16],
            )
        return self._schema_hash

    @staticmethod
    def _series(candles: Sequence[Candle], source: str) -> np.ndarray:
        accessor = {
            "close": lambda c: c.close.as_double(),
            "open": lambda c: c.open.as_double(),
            "high": lambda c: c.high.as_double(),
            "low": lambda c: c.low.as_double(),
            "volume": lambda c: c.volume.as_double(),
        }.get(source)
        if accessor is None:
            raise ValueError(f"unknown feature source: {source!r}")
        return np.array([accessor(c) for c in candles], dtype=np.float64)

    def compute(self, candles: Sequence[Candle]) -> list[FeatureVector]:
        """Compute one vector per bar.

        Each vector's ``ts_available`` is the bar's **close** plus the declared
        publication lag — so a vector for the bar opening at 10:00 on a 1h timeframe
        is not readable until 11:00, which is when the bar actually became a fact.
        """
        if not candles:
            return []
        # Guard against a caller passing unsorted bars; every availability guarantee
        # below assumes chronological order.
        for prev, cur in itertools.pairwise(candles):
            if int(cur.ts_event) < int(prev.ts_event):
                raise ValueError("candles must be sorted by ts_event")

        computed: dict[str, np.ndarray] = {}
        for definition in self.definitions:
            series = self._series(candles, definition.source)
            computed[definition.name] = definition.indicator.compute(series).values

        warmup = self.warmup_bars
        out: list[FeatureVector] = []
        for i, candle in enumerate(candles):
            values = {
                name: float(arr[i]) if not np.isnan(arr[i]) else float("nan")
                for name, arr in computed.items()
            }
            out.append(
                FeatureVector(
                    instrument_id=candle.instrument_id,
                    ts_event=candle.ts_event,
                    ts_available=UnixNanos(int(candle.ts_close) + self.publication_lag_ns),
                    feature_set_id=self.feature_set_id,
                    feature_set_version=self.version,
                    values=values,
                    warmup_satisfied=(
                        i >= warmup and not any(np.isnan(v) for v in values.values())
                    ),
                )
            )
        return out

    def compute_latest(self, candles: Sequence[Candle]) -> FeatureVector | None:
        """Compute only the most recent vector. The online path.

        Deliberately routes through the same code as the offline path: computing
        features two different ways is how training-time and serving-time features
        drift apart, which produces a model that is subtly wrong in a way no offline
        metric reveals.
        """
        vectors = self.compute(candles)
        return vectors[-1] if vectors else None

    def available_at(
        self, vectors: Sequence[FeatureVector], as_of: UnixNanos
    ) -> FeatureVector | None:
        """The most recent vector readable at ``as_of``. The point-in-time gate."""
        for vector in reversed(vectors):
            if vector.is_available_at(as_of):
                return vector
        return None
