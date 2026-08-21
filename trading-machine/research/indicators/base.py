"""Indicators with declared warm-up.

Every indicator declares ``warmup_bars``: how much history it needs before its
output is valid. This is a **correctness** parameter, not a performance one.

If an indicator's current value depends on how much history preceded it, then live
(bounded history) and backtest (full history) disagree — silently, permanently.
Everything with an IIR component does this to some degree: EMA, RSI, MACD, ATR.
The recursive audit (``research.backtesting.bias``) measures how much and at what
length it converges, and the declared ``warmup_bars`` is what it checks against.

This is the most common cause of backtest/live divergence in the problem domain and
is essentially undetectable without the tooling (TESTING_STRATEGY.md sec. 3.2).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["Indicator", "IndicatorResult"]

FloatArray = NDArray[np.float64]


class IndicatorResult:
    """An indicator's output, with the leading warm-up region marked invalid.

    Values inside the warm-up region are ``NaN``, never a plausible-looking number.
    A strategy that reads them gets an unmistakable signal rather than a subtly
    wrong one.
    """

    __slots__ = ("name", "values", "warmup_bars")

    def __init__(self, name: str, values: FloatArray, warmup_bars: int) -> None:
        self.name = name
        self.values = values
        self.warmup_bars = warmup_bars

    def __len__(self) -> int:
        return len(self.values)

    @property
    def valid_mask(self) -> NDArray[np.bool_]:
        mask = ~np.isnan(self.values)
        if self.warmup_bars > 0:
            mask[: min(self.warmup_bars, len(mask))] = False
        return mask

    def at(self, index: int) -> float:
        """Value at ``index``, or NaN if inside warm-up or otherwise invalid."""
        if index < 0 or index >= len(self.values):
            return float("nan")
        if index < self.warmup_bars:
            return float("nan")
        return float(self.values[index])

    def latest(self) -> float:
        return self.at(len(self.values) - 1)

    def is_valid_at(self, index: int) -> bool:
        return index >= self.warmup_bars and not np.isnan(self.values[index])

    def __repr__(self) -> str:
        return f"IndicatorResult({self.name!r}, n={len(self.values)}, warmup={self.warmup_bars})"


class Indicator(ABC):
    """Base class for a causal, vectorised indicator.

    **Causality contract.** ``compute(x)[i]`` may depend only on ``x[:i+1]``. This
    is verified empirically by the lookahead auditor rather than trusted: an
    indicator that reads ahead is exactly the bug no code review reliably catches.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    @property
    @abstractmethod
    def warmup_bars(self) -> int:
        """Bars of history required before output is valid."""

    @abstractmethod
    def _compute(self, values: FloatArray) -> FloatArray: ...

    def compute(self, values: Sequence[float] | FloatArray) -> IndicatorResult:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"{self.name} expects a 1-D series, got shape {array.shape}")
        if len(array) == 0:
            return IndicatorResult(self.name, np.array([], dtype=np.float64), self.warmup_bars)
        out = self._compute(array)
        if len(out) != len(array):
            raise ValueError(
                f"{self.name} returned {len(out)} values for {len(array)} inputs; "
                "indicators must be length-preserving so index i means bar i"
            )
        return IndicatorResult(self.name, out, self.warmup_bars)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, warmup={self.warmup_bars})"
