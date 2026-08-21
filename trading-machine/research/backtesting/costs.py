"""Execution cost models: fees, slippage, latency, partial fills, rejections.

Every parameter here is a modelling assumption, and a backtest result is meaningless
without them attached. The suite sweeps across configurations and reports a
distribution rather than a point estimate (ADR-013).

``liquidity_consumption`` defaults **on**. With it off, the same displayed size can
fill an unlimited number of simulated orders — a simulator that lets you buy the
same 100 BTC ten times is not a simulator (NautilusTrader documents exactly this
hazard).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum, unique

from core.domain.enums import LiquiditySide, OrderSide
from core.domain.market import Candle, OrderBook

__all__ = ["ExecutionOutcome", "FillModel", "FillModelConfig", "RejectReason"]


@unique
class RejectReason(StrEnum):
    NONE = "NONE"
    STOCHASTIC = "STOCHASTIC"
    NO_LIQUIDITY = "NO_LIQUIDITY"
    BELOW_MIN_SIZE = "BELOW_MIN_SIZE"
    LIMIT_NOT_CROSSED = "LIMIT_NOT_CROSSED"


@dataclass(frozen=True, slots=True)
class ExecutionOutcome:
    """What a simulated order actually did.

    ``requested`` vs ``filled`` is the honest part: a model that always fills what
    was asked is hiding the constraint that matters most.
    """

    requested: Decimal
    filled: Decimal
    avg_price: Decimal
    fee: Decimal
    liquidity_side: LiquiditySide
    latency_ns: int
    reject_reason: RejectReason = RejectReason.NONE
    slippage_bps: Decimal = Decimal(0)

    @property
    def is_rejected(self) -> bool:
        return self.reject_reason is not RejectReason.NONE

    @property
    def is_partial(self) -> bool:
        return not self.is_rejected and 0 < self.filled < self.requested

    @property
    def notional(self) -> Decimal:
        return self.filled * self.avg_price


@dataclass(frozen=True, slots=True)
class FillModelConfig:
    """Simulation assumptions. Every field is swept by the robustness suite."""

    maker_fee: Decimal = Decimal("0.001")
    taker_fee: Decimal = Decimal("0.001")
    # Applied when no book is available (bar-only data). Book-walk supersedes it.
    fixed_slippage_bps: Decimal = Decimal(5)
    # Cap on the fraction of a bar's volume one order may consume. You cannot buy
    # the whole bar; most bar backtests assume you can (Backtrader's fillers).
    max_bar_volume_participation: Decimal = Decimal("0.10")
    # Cap on the fraction of visible book depth one order may consume.
    max_book_participation: Decimal = Decimal("0.25")
    liquidity_consumption: bool = True
    reject_probability: float = 0.0
    partial_fill_probability: float = 0.0
    latency_submit_ns: int = 50_000_000
    latency_fill_ns: int = 50_000_000
    latency_jitter_ns: int = 0

    def __post_init__(self) -> None:
        for name in ("reject_probability", "partial_fill_probability"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")


class FillModel:
    """Simulates order execution against a book or a bar.

    Seeded: the same seed produces the same fills, so a backtest is reproducible and
    a failing case is replayable.
    """

    def __init__(self, config: FillModelConfig | None = None, *, seed: int = 42) -> None:
        self.config = config or FillModelConfig()
        self._rng = random.Random(seed)
        self._seed = seed
        # Depth consumed per (book identity, price level) since the last book update.
        self._consumed: dict[tuple[int, str], Decimal] = {}
        self._current_book_key: int | None = None

    def reset(self) -> None:
        self._rng = random.Random(self._seed)
        self._consumed.clear()
        self._current_book_key = None

    def _latency(self) -> int:
        base = self.config.latency_submit_ns + self.config.latency_fill_ns
        if self.config.latency_jitter_ns <= 0:
            return base
        return base + self._rng.randint(0, self.config.latency_jitter_ns)

    def _note_book(self, book: OrderBook) -> int:
        """Reset consumed depth when a fresh book arrives.

        Depth is consumed within one book snapshot and replenished when new data
        arrives — which is what ``liquidity_consumption`` means.
        """
        key = id(book) if book.sequence is None else hash((str(book.instrument_id), book.sequence))
        if key != self._current_book_key:
            self._current_book_key = key
            self._consumed.clear()
        return key

    def fill_against_book(
        self,
        book: OrderBook,
        side: OrderSide,
        quantity: Decimal,
        *,
        limit_price: Decimal | None = None,
        maker_fee: Decimal | None = None,
        taker_fee: Decimal | None = None,
    ) -> ExecutionOutcome:
        """Walk the book, consuming depth level by level."""
        latency = self._latency()
        fee_rate = taker_fee if taker_fee is not None else self.config.taker_fee

        if (
            self.config.reject_probability > 0
            and self._rng.random() < self.config.reject_probability
        ):
            return ExecutionOutcome(
                quantity, Decimal(0), Decimal(0), Decimal(0), LiquiditySide.TAKER,
                latency, RejectReason.STOCHASTIC,
            )

        book_key = self._note_book(book)
        levels = book.asks if side is OrderSide.BUY else book.bids
        if not levels:
            return ExecutionOutcome(
                quantity, Decimal(0), Decimal(0), Decimal(0), LiquiditySide.TAKER,
                latency, RejectReason.NO_LIQUIDITY,
            )

        reference = levels[0].price.value
        target = quantity
        if (
            self.config.partial_fill_probability > 0
            and self._rng.random() < self.config.partial_fill_probability
        ):
            target = quantity * Decimal(str(round(self._rng.uniform(0.2, 0.8), 4)))

        # A single order may not consume more than a declared share of visible depth.
        visible = sum((level.size.value for level in levels), Decimal(0))
        target = min(target, visible * self.config.max_book_participation)

        remaining = target
        notional = Decimal(0)
        filled = Decimal(0)
        for level in levels:
            if remaining <= 0:
                break
            available = level.size.value
            if self.config.liquidity_consumption:
                already = self._consumed.get((book_key, str(level.price)), Decimal(0))
                available = max(Decimal(0), available - already)
            if available <= 0:
                continue
            take = min(remaining, available)
            notional += take * level.price.value
            filled += take
            remaining -= take
            if self.config.liquidity_consumption:
                key = (book_key, str(level.price))
                self._consumed[key] = self._consumed.get(key, Decimal(0)) + take

        if filled <= 0:
            return ExecutionOutcome(
                quantity, Decimal(0), Decimal(0), Decimal(0), LiquiditySide.TAKER,
                latency, RejectReason.NO_LIQUIDITY,
            )

        avg = notional / filled
        if limit_price is not None:
            crossed = avg <= limit_price if side is OrderSide.BUY else avg >= limit_price
            if not crossed:
                return ExecutionOutcome(
                    quantity, Decimal(0), Decimal(0), Decimal(0), LiquiditySide.MAKER,
                    latency, RejectReason.LIMIT_NOT_CROSSED,
                )
            fee_rate = maker_fee if maker_fee is not None else self.config.maker_fee

        slippage_bps = (
            (avg - reference) / reference * Decimal(10_000) * Decimal(side.sign)
            if reference
            else Decimal(0)
        )
        return ExecutionOutcome(
            requested=quantity,
            filled=filled,
            avg_price=avg,
            fee=notional * fee_rate,
            liquidity_side=LiquiditySide.MAKER if limit_price is not None else LiquiditySide.TAKER,
            latency_ns=latency,
            slippage_bps=slippage_bps,
        )

    def fill_against_bar(
        self,
        candle: Candle,
        side: OrderSide,
        quantity: Decimal,
        *,
        reference_price: Decimal | None = None,
        fee_rate: Decimal | None = None,
    ) -> ExecutionOutcome:
        """Fill against a bar when no book is available.

        Two constraints make this less dishonest than the usual "fill everything at
        the close":

        * **Volume participation cap.** You cannot buy the whole bar.
        * **Fixed slippage.** Applied against the direction of the order, because a
          real market order pays the spread and then some.
        """
        latency = self._latency()
        rate = fee_rate if fee_rate is not None else self.config.taker_fee

        if (
            self.config.reject_probability > 0
            and self._rng.random() < self.config.reject_probability
        ):
            return ExecutionOutcome(
                quantity, Decimal(0), Decimal(0), Decimal(0), LiquiditySide.TAKER,
                latency, RejectReason.STOCHASTIC,
            )

        reference = reference_price if reference_price is not None else candle.close.value
        cap = candle.volume.value * self.config.max_bar_volume_participation
        target = quantity
        if (
            self.config.partial_fill_probability > 0
            and self._rng.random() < self.config.partial_fill_probability
        ):
            target = quantity * Decimal(str(round(self._rng.uniform(0.2, 0.8), 4)))
        filled = min(target, cap)

        if filled <= 0:
            return ExecutionOutcome(
                quantity, Decimal(0), Decimal(0), Decimal(0), LiquiditySide.TAKER,
                latency, RejectReason.NO_LIQUIDITY,
            )

        slip = self.config.fixed_slippage_bps / Decimal(10_000)
        avg = reference * (Decimal(1) + slip * Decimal(side.sign))
        # A fill cannot occur outside the bar's own range; clamping keeps the
        # simulation inside observed reality rather than inventing a price.
        avg = max(candle.low.value, min(candle.high.value, avg))
        return ExecutionOutcome(
            requested=quantity,
            filled=filled,
            avg_price=avg,
            fee=filled * avg * rate,
            liquidity_side=LiquiditySide.TAKER,
            latency_ns=latency,
            slippage_bps=self.config.fixed_slippage_bps,
        )
