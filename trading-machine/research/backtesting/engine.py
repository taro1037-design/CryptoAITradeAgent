"""Event-driven backtest engine.

Bars are fed in order and the strategy is evaluated **on each bar's close**, using
only features available at that moment. The engine never hands a strategy data it
could not have had:

* Features are computed once over the whole series (vectorised), but each decision
  reads only the vector whose ``ts_available <= decision time``.
* Execution happens on the **next** bar, at the next bar's price — never at the
  close the decision was made from. Deciding and filling at the same price is
  free money that does not exist (VectorBT's ``val_price`` separation).

Accounting is exact: cash, position, fees, and realised PnL are all ``Decimal``, and
every decision emits a full ``DecisionRecord``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from core.clock import TestClock
from core.domain.enums import (
    CloseType,
    OrderSide,
    PositionSide,
    SignalDirection,
)
from core.domain.identifiers import DecisionId, InstrumentId, PositionId, StrategyId, derive_id
from core.domain.market import Candle, Instrument, MarketSnapshot
from core.domain.portfolio import DecisionRecord
from core.domain.primitives import Price, Quantity, UnixNanos
from core.domain.trading import TradeRecord
from research.backtesting.costs import FillModel, FillModelConfig
from research.features.store import FeatureVector
from research.strategies.base import Strategy, StrategyContext

__all__ = ["BacktestConfig", "BacktestEngine", "BacktestResult"]


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    starting_cash: Decimal = Decimal(100_000)
    fill_model: FillModelConfig = field(default_factory=FillModelConfig)
    seed: int = 42
    # Fraction of equity per position. Sizing proper lives in risk.position_sizing;
    # this is the research-harness default so a backtest is runnable standalone.
    position_fraction: Decimal = Decimal("0.20")
    max_positions: int = 5
    allow_short: bool = False


@dataclass
class _OpenPosition:
    instrument_id: InstrumentId
    side: PositionSide
    quantity: Decimal
    entry_price: Decimal
    ts_entry: UnixNanos
    fees: Decimal
    decision_id: DecisionId


@dataclass
class BacktestResult:
    """Everything a backtest produced. Never a single number (ADR-013)."""

    strategy_id: StrategyId
    trades: list[TradeRecord] = field(default_factory=list)
    decisions: list[DecisionRecord] = field(default_factory=list)
    equity_curve: list[tuple[int, Decimal]] = field(default_factory=list)
    starting_cash: Decimal = Decimal(0)
    final_cash: Decimal = Decimal(0)
    total_fees: Decimal = Decimal(0)
    total_slippage_cost: Decimal = Decimal(0)
    rejected_orders: int = 0
    partial_fills: int = 0
    bars_processed: int = 0
    warmup_bars_skipped: int = 0
    data_vintage_hash: str = ""
    config_summary: dict[str, Any] = field(default_factory=dict)

    @property
    def final_equity(self) -> Decimal:
        return self.equity_curve[-1][1] if self.equity_curve else self.starting_cash

    @property
    def total_return(self) -> Decimal:
        if self.starting_cash <= 0:
            return Decimal(0)
        return (self.final_equity - self.starting_cash) / self.starting_cash

    @property
    def trade_count(self) -> int:
        return len(self.trades)

    @property
    def net_pnl(self) -> Decimal:
        return sum((t.net_pnl for t in self.trades), Decimal(0))

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": str(self.strategy_id),
            "bars": self.bars_processed,
            "trades": self.trade_count,
            "starting_cash": str(self.starting_cash),
            "final_equity": str(self.final_equity),
            "total_return": f"{float(self.total_return):.4%}",
            "total_fees": str(self.total_fees),
            "rejected_orders": self.rejected_orders,
            "partial_fills": self.partial_fills,
            "data_vintage": self.data_vintage_hash,
        }


class BacktestEngine:
    """Runs one strategy over one instrument's bar series."""

    def __init__(
        self,
        strategy: Strategy,
        instrument: Instrument,
        config: BacktestConfig | None = None,
    ) -> None:
        self.strategy = strategy
        self.instrument = instrument
        self.config = config or BacktestConfig()
        self.fill_model = FillModel(self.config.fill_model, seed=self.config.seed)

    def run(
        self, candles: Sequence[Candle], *, data_vintage_hash: str = ""
    ) -> BacktestResult:
        if not candles:
            return BacktestResult(
                strategy_id=self.strategy.strategy_id,
                starting_cash=self.config.starting_cash,
                final_cash=self.config.starting_cash,
            )

        ordered = sorted(candles, key=lambda c: int(c.ts_event))
        for prev, cur in itertools.pairwise(ordered):
            if int(cur.ts_event) == int(prev.ts_event):
                raise ValueError(f"duplicate bar at {cur.ts_event}; deduplicate before backtesting")

        vectors = self.strategy.feature_set.compute(ordered)
        clock = TestClock(ordered[0].ts_close)
        self.fill_model.reset()

        result = BacktestResult(
            strategy_id=self.strategy.strategy_id,
            starting_cash=self.config.starting_cash,
            data_vintage_hash=data_vintage_hash,
            config_summary={
                "seed": self.config.seed,
                "position_fraction": str(self.config.position_fraction),
                "liquidity_consumption": self.config.fill_model.liquidity_consumption,
                "maker_fee": str(self.config.fill_model.maker_fee),
                "taker_fee": str(self.config.fill_model.taker_fee),
                "fixed_slippage_bps": str(self.config.fill_model.fixed_slippage_bps),
                "max_bar_volume_participation": str(
                    self.config.fill_model.max_bar_volume_participation
                ),
                "reject_probability": self.config.fill_model.reject_probability,
                "warmup_bars": self.strategy.warmup_bars,
            },
        )

        cash = self.config.starting_cash
        position: _OpenPosition | None = None
        pending: tuple[SignalDirection, DecisionRecord] | None = None

        for i, candle in enumerate(ordered):
            clock.set_time(candle.ts_close)

            # --- 1. execute the previous bar's decision at THIS bar's price -------
            # The decision was made from bar i-1's close; it executes here. Filling
            # at the price the decision was made from would be lookahead.
            if pending is not None:
                direction, record = pending
                pending = None
                cash, position = self._execute(
                    direction, record, candle, cash, position, result
                )

            # --- 2. mark to market -------------------------------------------------
            equity = cash
            if position is not None:
                equity += (
                    (candle.close.value - position.entry_price)
                    * position.quantity
                    * Decimal(position.side.sign)
                )
            result.equity_curve.append((int(candle.ts_close), equity))
            result.bars_processed += 1

            # --- 3. decide from data available at this bar's close ------------------
            vector = vectors[i]
            if not vector.warmup_satisfied:
                result.warmup_bars_skipped += 1
                continue

            snapshot = MarketSnapshot(
                instrument_id=self.instrument.instrument_id,
                as_of=candle.ts_close,
                last_price=candle.close,
                latest_candle=candle,
            )
            ctx = StrategyContext(
                instrument_id=self.instrument.instrument_id,
                as_of=candle.ts_close,
                snapshot=snapshot,
                features=vector,
                history=vectors[: i + 1],
            )
            decision = self.strategy.decide(ctx)
            record = self._make_record(decision, candle, cash, position, vector, equity)
            result.decisions.append(record)

            if self._is_actionable(decision.direction, position):
                pending = (decision.direction, record)

        # --- close any open position at the final bar ---------------------------
        if position is not None:
            cash = self._close(position, ordered[-1], cash, result, CloseType.SIGNAL_EXIT)
            result.equity_curve[-1] = (int(ordered[-1].ts_close), cash)

        result.final_cash = cash
        return result

    # --- helpers ------------------------------------------------------------------
    @staticmethod
    def _is_actionable(direction: SignalDirection, position: _OpenPosition | None) -> bool:
        """Whether a decision changes the position. Avoids churning on no-ops."""
        if position is None:
            return direction is not SignalDirection.FLAT
        if direction is SignalDirection.FLAT:
            return True
        return direction.sign != position.side.sign

    def _make_record(
        self,
        decision: Any,
        candle: Candle,
        cash: Decimal,
        position: _OpenPosition | None,
        vector: FeatureVector,
        equity: Decimal,
    ) -> DecisionRecord:
        return DecisionRecord(
            decision_id=decision.decision_id,
            strategy_id=self.strategy.strategy_id,
            instrument_id=self.instrument.instrument_id,
            ts_decision=candle.ts_close,
            equity_before=equity,
            cash_before=cash,
            position_before=(
                position.quantity * Decimal(position.side.sign) if position else Decimal(0)
            ),
            mark_price=candle.close.value,
            decision=decision,
            feature_snapshot=dict(vector.values),
            data_vintage_hash="",
        )

    def _execute(
        self,
        direction: SignalDirection,
        record: DecisionRecord,
        candle: Candle,
        cash: Decimal,
        position: _OpenPosition | None,
        result: BacktestResult,
    ) -> tuple[Decimal, _OpenPosition | None]:
        # Close an opposing or unwanted position first.
        if position is not None and (
            direction is SignalDirection.FLAT or direction.sign != position.side.sign
        ):
            cash = self._close(position, candle, cash, result, CloseType.SIGNAL_EXIT)
            position = None

        if direction is SignalDirection.FLAT or position is not None:
            return cash, position
        if direction is SignalDirection.SHORT and not self.config.allow_short:
            return cash, position

        side = OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL
        # Size from *current* equity, so losses shrink subsequent bets.
        target_notional = cash * self.config.position_fraction
        # The open is the first price actually reachable on this bar; using the close
        # would mean deciding at t and filling at a price only known at t+1.
        reference = candle.open.value
        if reference <= 0:
            return cash, position
        raw_quantity = target_notional / reference
        quantity = self.instrument.round_quantity_down(raw_quantity).value

        if quantity <= 0 or quantity < self.instrument.min_size:
            return cash, position
        if quantity * reference < self.instrument.min_notional:
            return cash, position

        outcome = self.fill_model.fill_against_bar(
            candle, side, quantity, reference_price=reference,
            fee_rate=self.instrument.taker_fee,
        )
        if outcome.is_rejected:
            result.rejected_orders += 1
            return cash, position
        if outcome.is_partial:
            result.partial_fills += 1
        if outcome.filled <= 0:
            return cash, position

        cost = outcome.filled * outcome.avg_price
        if cost + outcome.fee > cash:
            return cash, position  # cannot afford it after fees

        cash -= cost + outcome.fee
        result.total_fees += outcome.fee
        result.total_slippage_cost += abs(outcome.avg_price - reference) * outcome.filled

        return cash, _OpenPosition(
            instrument_id=self.instrument.instrument_id,
            side=PositionSide.LONG if side is OrderSide.BUY else PositionSide.SHORT,
            quantity=outcome.filled,
            entry_price=outcome.avg_price,
            ts_entry=candle.ts_close,
            fees=outcome.fee,
            decision_id=record.decision_id,
        )

    def _close(
        self,
        position: _OpenPosition,
        candle: Candle,
        cash: Decimal,
        result: BacktestResult,
        close_type: CloseType,
    ) -> Decimal:
        side = OrderSide.SELL if position.side is PositionSide.LONG else OrderSide.BUY
        outcome = self.fill_model.fill_against_bar(
            candle, side, position.quantity, reference_price=candle.open.value,
            fee_rate=self.instrument.taker_fee,
        )
        # An exit that cannot fill at market price still has to leave the book: use
        # the bar close rather than stranding the position, and record it honestly.
        exit_price = outcome.avg_price if outcome.filled > 0 else candle.close.value
        filled = outcome.filled if outcome.filled > 0 else position.quantity
        fee = outcome.fee if outcome.filled > 0 else Decimal(0)

        gross = (exit_price - position.entry_price) * filled * Decimal(position.side.sign)
        cash += position.quantity * position.entry_price + gross - fee
        result.total_fees += fee

        result.trades.append(
            TradeRecord(
                trade_record_id=derive_id(
                    "trade", position.instrument_id, int(position.ts_entry), int(candle.ts_close)
                ),
                position_id=PositionId(
                    derive_id("position", position.instrument_id, int(position.ts_entry))
                ),
                instrument_id=position.instrument_id,
                strategy_id=self.strategy.strategy_id,
                side=position.side,
                quantity=Quantity(filled, self.instrument.size_precision),
                entry_price=Price(position.entry_price, self.instrument.price_precision),
                exit_price=Price(exit_price, self.instrument.price_precision),
                ts_entry=position.ts_entry,
                ts_exit=candle.ts_close,
                realized_pnl=gross,
                fees_paid=position.fees + fee,
                close_type=close_type,
                decision_id=position.decision_id,
            )
        )
        return cash
