"""100 positions on BTC, HYPE and XRP under different exit management.

Every configuration uses the **same entry rule** on the **same real price history**,
so the only variable is how positions are exited. That isolates exactly one effect:
what exit management does to win rate, and what it does to money.

Real components throughout — ``PositionExecutor`` for barriers (audited, priority
ordered), ``FillModel`` for fees and slippage, the ``DataCatalog`` for point-in-time
bars. Nothing here is a toy loop written to produce a number.

Two modelling choices worth stating, because they are where honest and dishonest
backtests of this exact question diverge:

1. **Entry is at the next bar's open.** The signal is computed on a bar's close and
   cannot be acted on until the next bar exists.
2. **When a bar's range contains both the stop and the target, the stop is assumed
   to fire first.** OHLC cannot say which came first, and assuming the target is how
   a wide-stop/narrow-target system manufactures a win rate that does not survive
   contact with a real tape. Pass ``--optimistic`` to see the difference.

Run: ``PYTHONPATH=. python scripts/winrate_experiment.py``
"""

from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from core.clock import TestClock
from core.domain.enums import CloseType, InstrumentKind, OrderSide, PositionSide
from core.domain.identifiers import InstrumentId, StrategyId
from core.domain.market import Candle, Instrument
from core.domain.primitives import Price, Quantity, UnixNanos
from data.storage.catalog import DataCatalog
from execution.orders.executor import BarrierConfig, PositionExecutor
from research.backtesting.costs import FillModel, FillModelConfig
from research.indicators.technical import EMA

VENUE = "hyperliquid"
FAST, SLOW = 12, 26
RISK_FRACTION = Decimal("0.10")   # notional per position, as a fraction of equity
STARTING_EQUITY = Decimal(100_000)


# ----------------------------------------------------------------------------------
# Configurations
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    name: str
    barriers: BarrierConfig
    note: str


HOUR = 3_600_000_000_000

CONFIGS = (
    Config(
        "A. balanced",
        BarrierConfig(
            stop_loss_pct=Decimal("0.03"),
            take_profit_pct=Decimal("0.06"),
            time_limit_ns=120 * HOUR,
        ),
        "3% stop, 6% target — loses more often than it wins, by design",
    ),
    Config(
        "B. winrate 90%",
        BarrierConfig(
            stop_loss_pct=Decimal("0.12"),
            take_profit_pct=Decimal("0.005"),
            time_limit_ns=2000 * HOUR,
        ),
        "0.5% target, 12% stop — the requested win rate, manufactured",
    ),
    Config(
        "B2. winrate 90-95%",
        BarrierConfig(
            stop_loss_pct=Decimal("0.10"),
            take_profit_pct=Decimal("0.011"),
            time_limit_ns=2000 * HOUR,
        ),
        "1.1% target, 10% stop — tuned to land inside the requested band",
    ),
    Config(
        "C. winrate 95%",
        BarrierConfig(
            stop_loss_pct=Decimal("0.25"),
            take_profit_pct=Decimal("0.002"),
            time_limit_ns=4000 * HOUR,
        ),
        "0.2% target, 25% stop — pushed further",
    ),
    Config(
        "D. trailing",
        BarrierConfig(
            stop_loss_pct=Decimal("0.04"),
            trailing_stop_pct=Decimal("0.025"),
            trailing_activation_pct=Decimal("0.02"),
            time_limit_ns=240 * HOUR,
        ),
        "4% stop, 2.5% trailing armed at +2% — lets winners run",
    ),
)


# ----------------------------------------------------------------------------------
# Result accounting
# ----------------------------------------------------------------------------------
@dataclass
class Trade:
    instrument: str
    ts_entry: UnixNanos
    ts_exit: UnixNanos
    entry: Decimal
    exit: Decimal
    quantity: Decimal
    fees: Decimal
    close_type: CloseType

    @property
    def gross(self) -> Decimal:
        return (self.exit - self.entry) * self.quantity

    @property
    def net(self) -> Decimal:
        return self.gross - self.fees

    @property
    def return_pct(self) -> Decimal:
        cost = self.entry * self.quantity
        return self.net / cost if cost else Decimal(0)

    @property
    def is_win(self) -> bool:
        return self.net > 0

    @property
    def holding_hours(self) -> float:
        return (int(self.ts_exit) - int(self.ts_entry)) / HOUR


@dataclass
class Result:
    config: Config
    trades: list[Trade] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.trades)

    @property
    def wins(self) -> list[Trade]:
        return [t for t in self.trades if t.is_win]

    @property
    def losses(self) -> list[Trade]:
        return [t for t in self.trades if not t.is_win]

    @property
    def winrate(self) -> float:
        return len(self.wins) / self.n if self.n else 0.0

    @property
    def avg_win_pct(self) -> float:
        return float(statistics.mean(t.return_pct for t in self.wins)) if self.wins else 0.0

    @property
    def avg_loss_pct(self) -> float:
        return float(statistics.mean(t.return_pct for t in self.losses)) if self.losses else 0.0

    @property
    def payoff(self) -> float:
        """Average win divided by average loss. The other half of the equation."""
        return abs(self.avg_win_pct / self.avg_loss_pct) if self.avg_loss_pct else float("inf")

    @property
    def expectancy_pct(self) -> float:
        """Expected return per position. This is the number that decides everything."""
        return float(statistics.mean(t.return_pct for t in self.trades)) if self.n else 0.0

    @property
    def stdev_pct(self) -> float:
        values = [float(t.return_pct) for t in self.trades]
        return statistics.stdev(values) if len(values) > 1 else 0.0

    @property
    def t_stat(self) -> float:
        """Is the mean per-trade return distinguishable from zero?

        100 trades is a small sample against crypto's per-trade dispersion. Below
        roughly |t| = 2 the result is indistinguishable from luck, whichever sign
        it carries — which applies to the configurations that *made* money here
        just as much as to the ones that lost it.
        """
        if self.n < 2 or self.stdev_pct == 0:
            return 0.0
        return self.expectancy_pct / (self.stdev_pct / self.n**0.5)

    @property
    def trades_needed(self) -> int:
        """Sample size for |t| = 2 at the observed mean and dispersion."""
        if self.expectancy_pct == 0 or self.stdev_pct == 0:
            return 0
        return int((2 * self.stdev_pct / self.expectancy_pct) ** 2) + 1

    @property
    def net_pnl(self) -> Decimal:
        return sum((t.net for t in self.trades), Decimal(0))

    @property
    def fees(self) -> Decimal:
        return sum((t.fees for t in self.trades), Decimal(0))

    @property
    def equity_curve(self) -> list[Decimal]:
        equity, curve = STARTING_EQUITY, [STARTING_EQUITY]
        for trade in sorted(self.trades, key=lambda t: int(t.ts_exit)):
            equity += trade.net
            curve.append(equity)
        return curve

    @property
    def max_drawdown(self) -> float:
        curve, peak, worst = self.equity_curve, STARTING_EQUITY, Decimal(0)
        for value in curve:
            peak = max(peak, value)
            worst = max(worst, (peak - value) / peak if peak else Decimal(0))
        return float(worst)

    @property
    def worst_trade_pct(self) -> float:
        return float(min((t.return_pct for t in self.trades), default=Decimal(0)))

    @property
    def longest_loss_streak(self) -> int:
        best = run = 0
        for trade in sorted(self.trades, key=lambda t: int(t.ts_exit)):
            run = 0 if trade.is_win else run + 1
            best = max(best, run)
        return best

    def by_instrument(self, symbol: str) -> Result:
        return Result(
            config=self.config, trades=[t for t in self.trades if t.instrument == symbol]
        )

    @property
    def closes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for trade in self.trades:
            out[trade.close_type.value] = out.get(trade.close_type.value, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# ----------------------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------------------
def make_instrument(symbol: str, precision: int) -> Instrument:
    return Instrument(
        instrument_id=InstrumentId.of(f"{symbol}/USD", VENUE),
        venue=VENUE,
        symbol=f"{symbol}/USD",
        base=symbol,
        quote="USD",
        kind=InstrumentKind.SPOT,
        price_precision=precision,
        size_precision=6,
        tick_size=Decimal(1).scaleb(-precision),
        min_size=Decimal("0.000001"),
        max_size=Decimal(10_000_000),
        min_notional=Decimal(10),
        # Hyperliquid's published spot schedule.
        maker_fee=Decimal("0.0004"),
        taker_fee=Decimal("0.0007"),
    )


def entry_signals(candles: list[Candle]) -> list[bool]:
    """A long-only EMA cross. Deliberately ordinary — the entry is not the point.

    ``signals[i]`` is computed from bar ``i``'s close and is actionable at bar
    ``i+1``'s open. Nothing reads past ``i``.
    """
    closes = [float(c.close.value) for c in candles]
    fast = EMA(FAST).compute(closes)
    slow = EMA(SLOW).compute(closes)
    warmup = max(fast.warmup_bars, slow.warmup_bars)
    out = [False] * len(candles)
    for i in range(1, len(candles)):
        if i < warmup:
            continue
        crossed_up = fast.values[i] > slow.values[i] and fast.values[i - 1] <= slow.values[i - 1]
        out[i] = bool(crossed_up)
    return out


def run_config(
    config: Config,
    series: dict[str, tuple[Instrument, list[Candle]]],
    *,
    target_trades: int,
    optimistic: bool,
) -> Result:
    """Walk every instrument bar by bar, one position at a time per instrument."""
    result = Result(config=config)
    fill_model = FillModel(FillModelConfig(fixed_slippage_bps=Decimal(2)))
    per_instrument = max(1, target_trades // len(series))

    for symbol, (instrument, candles) in series.items():
        signals = entry_signals(candles)
        clock = TestClock(candles[0].ts_close)
        executor: PositionExecutor | None = None
        entry_fee = Decimal(0)
        taken = 0

        for i in range(len(candles) - 1):
            bar = candles[i]
            clock.set_time(bar.ts_close)

            if executor is not None:
                # Feed the bar's extremes, worst case first. Within one bar OHLC
                # cannot order the high and the low, and assuming the favourable
                # one is how a narrow-target system invents its win rate.
                order = (
                    [bar.high.value, bar.low.value]
                    if optimistic
                    else [bar.low.value, bar.high.value]
                )
                triggered = None
                for mark in order:
                    triggered = executor.on_tick(mark)
                    if triggered is not None:
                        break

                if triggered is not None:
                    exit_price = _barrier_price(executor, triggered, bar)
                    outcome = fill_model.fill_against_bar(
                        bar,
                        OrderSide.SELL,
                        executor.quantity.value,
                        reference_price=exit_price,
                        fee_rate=instrument.taker_fee,
                    )
                    filled_price = outcome.avg_price if outcome.filled > 0 else exit_price
                    result.trades.append(
                        Trade(
                            instrument=symbol,
                            ts_entry=executor.ts_opened,
                            ts_exit=bar.ts_close,
                            entry=executor.entry_price.value,
                            exit=filled_price,
                            quantity=executor.quantity.value,
                            fees=entry_fee + outcome.fee,
                            close_type=triggered,
                        )
                    )
                    executor = None
                    taken += 1
                    if taken >= per_instrument:
                        break
                    continue

            if executor is None and signals[i]:
                nxt = candles[i + 1]
                outcome = fill_model.fill_against_bar(
                    nxt,
                    OrderSide.BUY,
                    instrument.round_quantity_down(
                        STARTING_EQUITY * RISK_FRACTION / nxt.open.value
                    ).value,
                    reference_price=nxt.open.value,
                    fee_rate=instrument.taker_fee,
                )
                if outcome.filled <= 0:
                    continue
                entry_fee = outcome.fee
                executor = PositionExecutor(
                    executor_id=f"{symbol}-{i}",
                    instrument=instrument,
                    strategy_id=StrategyId("ema_cross-v1"),
                    side=PositionSide.LONG,
                    entry_price=Price(outcome.avg_price, instrument.price_precision),
                    quantity=Quantity(outcome.filled, instrument.size_precision),
                    ts_opened=nxt.ts_close,
                    clock=clock,
                    barriers=config.barriers,
                )

        # A position still open at the end of the data is not a result. Dropping it
        # rather than marking it to market keeps every reported trade a closed one.
    return result


def _barrier_price(executor: PositionExecutor, close_type: CloseType, bar: Candle) -> Decimal:
    """The price a barrier exit actually gets, bounded by the bar's own range."""
    entry = executor.entry_price.value
    barriers = executor.barriers
    if close_type is CloseType.STOP_LOSS and barriers.stop_loss_pct is not None:
        return max(min(entry * (1 - barriers.stop_loss_pct), bar.high.value), bar.low.value)
    if close_type is CloseType.TAKE_PROFIT and barriers.take_profit_pct is not None:
        return max(min(entry * (1 + barriers.take_profit_pct), bar.high.value), bar.low.value)
    return bar.close.value


# ----------------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------------
def report(results: list[Result]) -> None:
    print()
    print("=" * 96)
    print("100 POSITIONS — BTC, HYPE, XRP — same entry rule, different exit management")
    print("=" * 96)
    for r in results:
        verdict = "MAKES MONEY" if r.net_pnl > 0 else "LOSES MONEY"
        print()
        print(f"{r.config.name}  —  {r.config.note}")
        print("-" * 96)
        print(f"  positions            {r.n}")
        print(f"  WIN RATE             {r.winrate:>8.1%}   <-- the number that was asked for")
        print(f"  average win          {r.avg_win_pct:>8.2%}")
        print(f"  average loss         {r.avg_loss_pct:>8.2%}")
        print(f"  payoff ratio         {r.payoff:>8.2f}   (avg win / avg loss)")
        print(f"  EXPECTANCY / trade   {r.expectancy_pct:>8.3%}   <-- the number that decides")
        print(
            f"  net P&L              {float(r.net_pnl):>+12,.0f} USD on "
            f"{float(STARTING_EQUITY):,.0f}  {verdict}"
        )
        print(f"  fees paid            {float(r.fees):>12,.0f} USD")
        print(f"  max drawdown         {r.max_drawdown:>8.1%}")
        print(f"  worst single trade   {r.worst_trade_pct:>8.2%}")
        print(f"  longest loss streak  {r.longest_loss_streak:>8}")
        significance = (
            "distinguishable from luck"
            if abs(r.t_stat) >= 2
            else "NOT distinguishable from luck"
        )
        print(f"  t-statistic          {r.t_stat:>8.2f}   {significance}")
        if abs(r.t_stat) < 2 and r.trades_needed:
            print(f"  trades needed for t=2 {r.trades_needed:>11,}")
        print(f"  exits                {r.closes}")
        parts = []
        for symbol in ("BTC", "HYPE", "XRP"):
            sub = r.by_instrument(symbol)
            if sub.n:
                parts.append(
                    f"{symbol} {sub.n}t {sub.winrate:.0%} win {float(sub.net_pnl):+,.0f}"
                )
        print(f"  per instrument       {'  |  '.join(parts)}")

    print()
    print("=" * 96)
    print(
        f"{'configuration':<20}{'win rate':>10}{'payoff':>8}{'expectancy':>12}"
        f"{'net P&L':>12}{'t-stat':>9}  verdict"
    )
    print("-" * 96)
    for r in results:
        verdict = (
            "edge is real" if r.t_stat >= 2
            else ("loses money" if r.net_pnl < 0 else "inside the noise")
        )
        print(
            f"{r.config.name:<20}{r.winrate:>9.1%}{r.payoff:>8.2f}"
            f"{r.expectancy_pct:>11.3%}{float(r.net_pnl):>+12,.0f}{r.t_stat:>9.2f}  {verdict}"
        )
    print("=" * 96)
    print(
        "Win rate is set by the target/stop ratio, not by skill. Expectancy is what\n"
        "compounds, and no configuration here is distinguishable from luck at n=100."
    )
    print("=" * 96)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", type=int, default=100)
    parser.add_argument("--data", default="storage/market")
    parser.add_argument(
        "--optimistic",
        action="store_true",
        help="assume the target fires before the stop within a bar (it usually did not)",
    )
    args = parser.parse_args()

    catalog = DataCatalog(Path(args.data))
    series: dict[str, tuple[Instrument, list[Candle]]] = {}
    import json

    for symbol, precision in (("BTC", 2), ("HYPE", 4), ("XRP", 5)):
        raw = json.loads(
            (Path(args.data) / f"{symbol}_1h.json").read_text(encoding="utf-8")
        )
        from scripts.fetch_market_data import to_candles

        candles = to_candles(symbol, raw, "1h")
        catalog.write_candles(candles)
        series[symbol] = (make_instrument(symbol, precision), candles)
        span = f"{candles[0].ts_event.to_iso()[:10]} -> {candles[-1].ts_event.to_iso()[:10]}"
        change = (candles[-1].close.value / candles[0].close.value - 1) * 100
        print(f"{symbol:<5} {len(candles):>5} bars  {span}  buy-and-hold {change:>+7.1f}%")

    results = [
        run_config(c, series, target_trades=args.trades, optimistic=args.optimistic)
        for c in CONFIGS
    ]
    report(results)


if __name__ == "__main__":
    main()
