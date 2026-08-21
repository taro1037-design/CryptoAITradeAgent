"""Technical indicators.

All are causal and length-preserving. Warm-up declarations for the recursive (IIR)
indicators are deliberately generous: an EMA's declared warm-up is several times its
span because the value keeps moving long after the span has elapsed, and the
recursive audit fails the build if a declaration is optimistic.
"""

from __future__ import annotations

import numpy as np

from research.indicators.base import FloatArray, Indicator

__all__ = [
    "ATR",
    "EMA",
    "MACD",
    "RSI",
    "SMA",
    "BollingerBands",
    "Momentum",
    "RealizedVolatility",
    "ZScore",
    "atr",
    "bollinger",
    "ema",
    "macd",
    "rsi",
    "sma",
]


def _rolling_sum(values: FloatArray, window: int) -> FloatArray:
    """Rolling sum with NaN before the window fills. Causal by construction."""
    out = np.full(len(values), np.nan, dtype=np.float64)
    if window <= 0 or len(values) < window:
        return out
    cumulative = np.cumsum(np.nan_to_num(values, nan=0.0))
    out[window - 1] = cumulative[window - 1]
    out[window:] = cumulative[window:] - cumulative[:-window]
    return out


def sma(values: FloatArray, window: int) -> FloatArray:
    return _rolling_sum(values, window) / window


def _rolling_std(values: FloatArray, window: int) -> FloatArray:
    """Numerically stable rolling standard deviation (population).

    The obvious ``sqrt(E[x^2] - E[x]^2)`` shortcut suffers catastrophic
    cancellation when the series magnitude dwarfs its variance — which is the
    normal case for prices (BTC around 50,000 with a variance near 1). The error
    does not shrink with more history, so it presents as permanent warm-up
    instability; the recursive audit flagged exactly this.

    A two-pass computation over a sliding window view is exact and, for the window
    sizes indicators actually use, fast enough not to matter.
    """
    out = np.full(len(values), np.nan, dtype=np.float64)
    if window <= 0 or len(values) < window:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    out[window - 1 :] = windows.std(axis=1)
    return out


def ema(values: FloatArray, span: int) -> FloatArray:
    """Exponential moving average, seeded with the first SMA.

    Seeding with an SMA rather than the first observation makes the series converge
    faster and reduces (but does not eliminate) warm-up sensitivity — which is
    exactly why the declared warm-up is still a multiple of the span.
    """
    out = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) < span or span <= 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[span - 1] = np.mean(values[:span])
    for i in range(span, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _wilder_smooth(values: FloatArray, period: int) -> FloatArray:
    """Wilder's smoothing, as used by RSI and ATR."""
    out = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) < period or period <= 0:
        return out
    out[period - 1] = np.mean(values[:period])
    for i in range(period, len(values)):
        out[i] = (out[i - 1] * (period - 1) + values[i]) / period
    return out


def rsi(values: FloatArray, period: int = 14) -> FloatArray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return out
    delta = np.diff(values, prepend=values[0])
    delta[0] = 0.0
    gains = _wilder_smooth(np.maximum(delta, 0.0)[1:], period)
    losses = _wilder_smooth(np.maximum(-delta, 0.0)[1:], period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(losses > 0, gains / losses, np.inf)
        computed = 100.0 - 100.0 / (1.0 + rs)
    computed = np.where(np.isnan(gains) | np.isnan(losses), np.nan, computed)
    out[1:] = computed
    return out


def macd(
    values: FloatArray, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Returns ``(macd_line, signal_line, histogram)``."""
    line = ema(values, fast) - ema(values, slow)
    valid = ~np.isnan(line)
    signal_line = np.full(len(values), np.nan, dtype=np.float64)
    if valid.any():
        start = int(np.argmax(valid))
        signal_line[start:] = ema(line[start:], signal)
    return line, signal_line, line - signal_line


def bollinger(
    values: FloatArray, window: int = 20, num_std: float = 2.0
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Returns ``(upper, middle, lower)``."""
    middle = sma(values, window)
    std = _rolling_std(values, window)
    return middle + num_std * std, middle, middle - num_std * std


def atr(high: FloatArray, low: FloatArray, close: FloatArray, period: int = 14) -> FloatArray:
    """Average true range, Wilder-smoothed."""
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    true_range = np.maximum(
        high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close))
    )
    out = np.full(len(close), np.nan, dtype=np.float64)
    smoothed = _wilder_smooth(true_range[1:], period)
    out[1:] = smoothed
    return out


class SMA(Indicator):
    def __init__(self, window: int, name: str | None = None) -> None:
        super().__init__(name or f"sma_{window}")
        self.window = window

    @property
    def warmup_bars(self) -> int:
        # An SMA is a finite-window (FIR) filter: it is exactly correct as soon as
        # the window fills, with no residual dependence on earlier history.
        return self.window

    def _compute(self, values: FloatArray) -> FloatArray:
        return sma(values, self.window)


class EMA(Indicator):
    def __init__(self, span: int, name: str | None = None) -> None:
        super().__init__(name or f"ema_{span}")
        self.span = span

    # Multiplier measured by the recursive audit, not guessed. Worst observed
    # convergence across random-walk, trending, and volatile series was 6 spans;
    # 10 leaves margin. An optimistic declaration here is exactly the silent
    # backtest/live divergence the audit exists to catch.
    WARMUP_SPANS = 10

    @property
    def warmup_bars(self) -> int:
        return self.span * self.WARMUP_SPANS

    def _compute(self, values: FloatArray) -> FloatArray:
        return ema(values, self.span)


class RSI(Indicator):
    def __init__(self, period: int = 14, name: str | None = None) -> None:
        super().__init__(name or f"rsi_{period}")
        self.period = period

    # Wilder smoothing uses alpha = 1/period, decaying far more slowly than an
    # EMA's 2/(period+1). The audit measured convergence at 13 periods; 18 leaves
    # margin.
    WARMUP_PERIODS = 18

    @property
    def warmup_bars(self) -> int:
        return self.period * self.WARMUP_PERIODS

    def _compute(self, values: FloatArray) -> FloatArray:
        return rsi(values, self.period)


class MACD(Indicator):
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9) -> None:
        super().__init__(f"macd_{fast}_{slow}_{signal}")
        self.fast, self.slow, self.signal = fast, slow, signal

    @property
    def warmup_bars(self) -> int:
        # Both the constituent EMAs and the signal EMA must converge.
        return self.slow * EMA.WARMUP_SPANS + self.signal * EMA.WARMUP_SPANS

    def _compute(self, values: FloatArray) -> FloatArray:
        return macd(values, self.fast, self.slow, self.signal)[2]


class BollingerBands(Indicator):
    """Emits the %B position within the bands, in roughly [0, 1]."""

    def __init__(self, window: int = 20, num_std: float = 2.0) -> None:
        super().__init__(f"bb_{window}_{num_std:g}")
        self.window, self.num_std = window, num_std

    @property
    def warmup_bars(self) -> int:
        return self.window

    def _compute(self, values: FloatArray) -> FloatArray:
        upper, _, lower = bollinger(values, self.window, self.num_std)
        width = upper - lower
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(width > 0, (values - lower) / width, 0.5)


class ATR(Indicator):
    """ATR over close only. Use :func:`atr` directly where OHLC is available."""

    WARMUP_PERIODS = 18  # Wilder smoothing, same decay profile as RSI

    def __init__(self, period: int = 14) -> None:
        super().__init__(f"atr_{period}")
        self.period = period

    @property
    def warmup_bars(self) -> int:
        return self.period * self.WARMUP_PERIODS

    def _compute(self, values: FloatArray) -> FloatArray:
        return atr(values, values, values, self.period)


class Momentum(Indicator):
    """Fractional return over ``window`` bars."""

    def __init__(self, window: int = 10) -> None:
        super().__init__(f"mom_{window}")
        self.window = window

    @property
    def warmup_bars(self) -> int:
        return self.window

    def _compute(self, values: FloatArray) -> FloatArray:
        out = np.full(len(values), np.nan, dtype=np.float64)
        if len(values) > self.window:
            past = values[: -self.window]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[self.window :] = np.where(past != 0, values[self.window :] / past - 1.0, 0.0)
        return out


class ZScore(Indicator):
    def __init__(self, window: int = 20) -> None:
        super().__init__(f"zscore_{window}")
        self.window = window

    @property
    def warmup_bars(self) -> int:
        return self.window

    def _compute(self, values: FloatArray) -> FloatArray:
        mean = sma(values, self.window)
        std = _rolling_std(values, self.window)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(std > 0, (values - mean) / std, 0.0)


class RealizedVolatility(Indicator):
    """Annualised realised volatility of log returns."""

    def __init__(self, window: int = 20, periods_per_year: float = 8760.0) -> None:
        super().__init__(f"rvol_{window}")
        self.window = window
        self.periods_per_year = periods_per_year

    @property
    def warmup_bars(self) -> int:
        return self.window + 1

    def _compute(self, values: FloatArray) -> FloatArray:
        out = np.full(len(values), np.nan, dtype=np.float64)
        if len(values) < self.window + 1:
            return out
        with np.errstate(divide="ignore", invalid="ignore"):
            log_returns = np.diff(np.log(np.maximum(values, 1e-12)))
        std = _rolling_std(log_returns, self.window)
        out[1:] = std * np.sqrt(self.periods_per_year)
        return out
