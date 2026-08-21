"""Parameter search.

The engine is a *candidate generator*, never an authority. Every survivor must be
re-confirmed on the event-driven backtest and must pass the bias audit and the
robustness suite before it can be promoted (ADR-009).

The objective is deliberately not raw return. It is composed from a downside-aware
ratio, a drawdown penalty, and a **low-trade-count penalty** — because an optimiser
handed enough freedom finds a configuration with four trades and a spectacular
Sharpe, and it does so reliably.

Every configuration tried is recorded. A team that runs a thousand configurations
and reports the best one has learned very little; the registry makes that visible
rather than preventing it (TESTING_STRATEGY.md sec. 10).
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["SearchResult", "SearchTrial", "grid_search", "random_search"]


@dataclass(frozen=True, slots=True)
class SearchTrial:
    params: dict[str, Any]
    score: float
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"params": self.params, "score": round(self.score, 6), "metrics": self.metrics}


@dataclass
class SearchResult:
    """Every trial, not just the winner."""

    trials: list[SearchTrial] = field(default_factory=list)
    objective: str = "composite"

    @property
    def best(self) -> SearchTrial | None:
        return max(self.trials, key=lambda t: t.score) if self.trials else None

    @property
    def configurations_tried(self) -> int:
        """Reported alongside any result.

        Searching 1,000 configurations and reporting the best is a multiple-comparisons
        problem, and the count is the only thing that makes it visible.
        """
        return len(self.trials)

    def top(self, n: int = 5) -> list[SearchTrial]:
        return sorted(self.trials, key=lambda t: t.score, reverse=True)[:n]

    def score_distribution(self) -> dict[str, float]:
        if not self.trials:
            return {}
        scores = np.array([t.score for t in self.trials], dtype=np.float64)
        return {
            "median": float(np.median(scores)),
            "p95": float(np.percentile(scores, 95)),
            "max": float(np.max(scores)),
            "min": float(np.min(scores)),
            "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        }

    def summary(self) -> dict[str, Any]:
        best = self.best
        return {
            "objective": self.objective,
            "configurations_tried": self.configurations_tried,
            "best_params": best.params if best else None,
            "best_score": round(best.score, 6) if best else None,
            "score_distribution": self.score_distribution(),
            # A best score barely above the median means the search found noise.
            "best_vs_median": (
                round(best.score - self.score_distribution().get("median", 0.0), 6)
                if best
                else None
            ),
        }


def _expand_grid(space: dict[str, Sequence[Any]]) -> Iterator[dict[str, Any]]:
    if not space:
        return
    keys = sorted(space)  # sorted for determinism across runs
    for combo in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, combo, strict=True))


def grid_search(
    space: dict[str, Sequence[Any]],
    evaluate: Callable[[dict[str, Any]], tuple[float, dict[str, Any]]],
    *,
    max_trials: int | None = None,
) -> SearchResult:
    """Exhaustive search over a parameter grid."""
    result = SearchResult()
    for i, params in enumerate(_expand_grid(space)):
        if max_trials is not None and i >= max_trials:
            break
        score, metrics = evaluate(params)
        result.trials.append(SearchTrial(params=params, score=score, metrics=metrics))
    return result


def random_search(
    space: dict[str, Sequence[Any]],
    evaluate: Callable[[dict[str, Any]], tuple[float, dict[str, Any]]],
    *,
    n_trials: int = 50,
    seed: int = 42,
) -> SearchResult:
    """Random sampling over the grid.

    Preferred over exhaustive search in higher dimensions: random search finds good
    regions with far fewer evaluations when only a few parameters matter, which is
    the usual case.
    """
    rng = random.Random(seed)
    result = SearchResult()
    keys = sorted(space)
    seen: set[tuple[Any, ...]] = set()
    for _ in range(n_trials):
        combo = tuple(rng.choice(list(space[k])) for k in keys)
        if combo in seen:
            continue
        seen.add(combo)
        params = dict(zip(keys, combo, strict=True))
        score, metrics = evaluate(params)
        result.trials.append(SearchTrial(params=params, score=score, metrics=metrics))
    return result
