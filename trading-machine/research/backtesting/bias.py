"""Empirical bias auditors.

Two checks that catch the bug classes unit tests structurally cannot, both adapted
from Freqtrade's ``optimize/analysis`` (TESTING_STRATEGY.md sec. 3):

**Lookahead audit.** Recompute each indicator over data truncated just after bar
``i`` and compare the value at ``i`` against the value from the full series. If they
differ, the indicator read the future. This is empirical and strategy-agnostic: it
catches ``shift(-1)``, centred rolling windows, whole-series normalisation,
mis-aligned merges, and resampling that includes the closing bar — including in code
nobody on the team wrote. No amount of review reliably catches all of these.

**Recursive audit.** Compute with increasing warm-up lengths and compare the *final*
value. If an indicator's current value depends on how much history preceded it, live
(bounded history) and backtest (full history) disagree silently and permanently.
Everything with an IIR component does this to some degree; the audit quantifies how
much and at what length it converges.

Both are CI gates, not optional tools. A non-zero lookahead count blocks promotion
out of RESEARCH, with no override.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.domain.market import Candle
from research.features.store import FeatureSet
from research.indicators.base import Indicator

__all__ = [
    "BiasAuditReport",
    "LookaheadFinding",
    "RecursiveFinding",
    "audit_feature_set",
    "audit_lookahead",
    "audit_recursive",
]


@dataclass(frozen=True, slots=True)
class LookaheadFinding:
    """An indicator whose past values changed when future data was added."""

    feature: str
    index: int
    full_series_value: float
    truncated_value: float

    @property
    def absolute_difference(self) -> float:
        if np.isnan(self.full_series_value) and np.isnan(self.truncated_value):
            return 0.0
        return abs(self.full_series_value - self.truncated_value)

    def __repr__(self) -> str:
        return (
            f"LookaheadFinding({self.feature!r}@{self.index}: "
            f"full={self.full_series_value:.8g} truncated={self.truncated_value:.8g})"
        )


@dataclass(frozen=True, slots=True)
class RecursiveFinding:
    """An indicator whose latest value depends on how much history preceded it."""

    feature: str
    warmup_tested: int
    declared_warmup: int
    relative_difference: float
    converged: bool

    def __repr__(self) -> str:
        return (
            f"RecursiveFinding({self.feature!r}: warmup={self.warmup_tested} "
            f"rel_diff={self.relative_difference:.3e} converged={self.converged})"
        )


@dataclass
class BiasAuditReport:
    """The verdict. ``passed`` is what CI gates on."""

    lookahead_findings: list[LookaheadFinding] = field(default_factory=list)
    recursive_findings: list[RecursiveFinding] = field(default_factory=list)
    signals_checked: int = 0
    features_checked: int = 0
    tolerance: float = 1e-9

    @property
    def has_lookahead(self) -> bool:
        return bool(self.lookahead_findings)

    @property
    def has_recursive_instability(self) -> bool:
        return any(not f.converged for f in self.recursive_findings)

    @property
    def passed(self) -> bool:
        return not self.has_lookahead and not self.has_recursive_instability

    @property
    def affected_features(self) -> tuple[str, ...]:
        names = {f.feature for f in self.lookahead_findings}
        names |= {f.feature for f in self.recursive_findings if not f.converged}
        return tuple(sorted(names))

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "has_lookahead": self.has_lookahead,
            "has_recursive_instability": self.has_recursive_instability,
            "lookahead_count": len(self.lookahead_findings),
            "recursive_unconverged_count": sum(
                1 for f in self.recursive_findings if not f.converged
            ),
            "affected_features": list(self.affected_features),
            "signals_checked": self.signals_checked,
            "features_checked": self.features_checked,
            "examples": [repr(f) for f in self.lookahead_findings[:5]],
        }

    def raise_if_failed(self) -> None:
        """Fail loudly. Called by the promotion gate."""
        if self.passed:
            return
        raise AssertionError(
            f"bias audit failed: lookahead={len(self.lookahead_findings)} "
            f"recursive_unconverged="
            f"{sum(1 for f in self.recursive_findings if not f.converged)} "
            f"affected={list(self.affected_features)}"
        )


def audit_lookahead(
    indicator: Indicator,
    series: Sequence[float],
    *,
    sample_points: int = 25,
    tolerance: float = 1e-9,
) -> list[LookaheadFinding]:
    """Detect future leakage by comparing full-series and truncated computations.

    For sampled indices ``i``, recompute over ``series[:i+1]`` and compare the value
    at ``i`` to the full-series value at ``i``. A causal indicator gives identical
    results; one that reads ahead does not.

    Sampling rather than checking every index keeps this affordable enough to run in
    CI on every feature — an audit too slow to run is an audit that does not run.
    """
    values = np.asarray(series, dtype=np.float64)
    n = len(values)
    if n == 0:
        return []

    full = indicator.compute(values)
    start = min(indicator.warmup_bars, n - 1)
    if start >= n - 1:
        return []

    indices = np.unique(np.linspace(start, n - 1, min(sample_points, n - start), dtype=int))
    findings: list[LookaheadFinding] = []
    for i in indices:
        truncated = indicator.compute(values[: i + 1])
        full_value = float(full.values[i])
        trunc_value = float(truncated.values[i])
        if np.isnan(full_value) and np.isnan(trunc_value):
            continue
        if np.isnan(full_value) != np.isnan(trunc_value):
            findings.append(LookaheadFinding(indicator.name, int(i), full_value, trunc_value))
            continue
        scale = max(1.0, abs(full_value))
        if abs(full_value - trunc_value) / scale > tolerance:
            findings.append(LookaheadFinding(indicator.name, int(i), full_value, trunc_value))
    return findings


def audit_recursive(
    indicator: Indicator,
    series: Sequence[float],
    *,
    multipliers: Sequence[int] = (1, 2, 5, 10),
    tolerance: float = 1e-6,
) -> list[RecursiveFinding]:
    """Detect warm-up sensitivity by varying how much history precedes the tail.

    The final value is computed from progressively longer histories. If it keeps
    moving past the declared ``warmup_bars``, the declaration is optimistic and live
    will differ from backtest.
    """
    values = np.asarray(series, dtype=np.float64)
    declared = max(indicator.warmup_bars, 1)
    if len(values) < declared * max(multipliers) + 1:
        return []  # not enough data to test honestly; silence beats a false pass

    # Longest available history is the reference: it is the closest thing we have to
    # the converged value.
    reference = float(indicator.compute(values).values[-1])
    if np.isnan(reference):
        return []

    findings: list[RecursiveFinding] = []
    for multiplier in multipliers:
        warmup = declared * multiplier
        if warmup >= len(values):
            continue
        truncated = indicator.compute(values[-(warmup + 1) :])
        value = float(truncated.values[-1])
        if np.isnan(value):
            findings.append(
                RecursiveFinding(indicator.name, warmup, declared, float("inf"), converged=False)
            )
            continue
        scale = max(abs(reference), 1e-12)
        relative = abs(value - reference) / scale
        findings.append(
            RecursiveFinding(
                feature=indicator.name,
                warmup_tested=warmup,
                declared_warmup=declared,
                relative_difference=relative,
                # Only the declared warm-up must converge. Testing shorter windows
                # is informative but not a failure: the declaration is the contract.
                converged=(relative <= tolerance) or (warmup < declared),
            )
        )
    return findings


def audit_feature_set(
    feature_set: FeatureSet,
    candles: Sequence[Candle],
    *,
    sample_points: int = 25,
    lookahead_tolerance: float = 1e-9,
    recursive_tolerance: float = 1e-6,
) -> BiasAuditReport:
    """Run both audits across every feature in a set."""
    report = BiasAuditReport(tolerance=lookahead_tolerance)
    if not candles:
        return report

    for definition in feature_set.definitions:
        series: list[float] = [
            float(v) for v in FeatureSet._series(candles, definition.source)
        ]
        report.features_checked += 1
        report.lookahead_findings.extend(
            audit_lookahead(
                definition.indicator,
                series,
                sample_points=sample_points,
                tolerance=lookahead_tolerance,
            )
        )
        report.recursive_findings.extend(
            audit_recursive(definition.indicator, series, tolerance=recursive_tolerance)
        )
        report.signals_checked += sample_points
    return report
