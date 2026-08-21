"""Command-line interface.

Operability is a first-class deliverable, not an afterthought (Freqtrade's lesson).
Every command that touches money states its environment, and live trading requires
an explicit flag plus a confirmation.
"""

from __future__ import annotations

import asyncio
import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from core.clock import LiveClock
from core.configuration import AppConfig, load_config
from core.domain.enums import Environment, InstrumentKind
from core.domain.identifiers import InstrumentId, VenueId
from core.domain.market import BookLevel, Instrument, OrderBook
from core.domain.primitives import Price, Quantity, UnixNanos

app = typer.Typer(
    add_completion=False,
    help="Trading machine — research, paper trading, and (gated) live trading.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_CONFIG = Path("configs/default.yaml")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )


def _load(config_path: Path | None) -> AppConfig:
    path = config_path or (DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else None)
    config = load_config(path)
    _setup_logging(config.log_level)
    return config


def _demo_instrument(symbol: str, venue: str) -> Instrument:
    """A well-formed instrument for demo and smoke runs."""
    return Instrument(
        instrument_id=InstrumentId.of(symbol, venue),
        venue=VenueId(venue),
        symbol=symbol,
        base=symbol.split("/")[0],
        quote=symbol.split("/")[-1],
        kind=InstrumentKind.SPOT,
        price_precision=2,
        size_precision=6,
        min_size=Decimal("0.0001"),
        min_notional=Decimal(10),
        maker_fee=Decimal("0.0005"),
        taker_fee=Decimal("0.001"),
    )


@app.command()
def config(
    config_path: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Show the effective configuration and its hash."""
    cfg = _load(config_path)
    table = Table(title="Configuration", show_header=True, header_style="bold")
    table.add_column("Key")
    table.add_column("Value", justify="right")
    for key, value in cfg.summary().items():
        table.add_row(key, str(value))
    table.add_row("staleness deadline", f"{cfg.risk.max_data_staleness_ns / 1e9:.0f}s")
    table.add_row("max drawdown", f"{float(cfg.risk.max_drawdown_pct):.1%}")
    table.add_row("daily loss limit", f"{float(cfg.risk.daily_loss_limit_pct):.1%}")
    table.add_row("live notional cap", str(cfg.risk.live_notional_cap))
    console.print(table)
    if not cfg.live_trading_enabled:
        console.print("[green]Live trading is disabled. Default mode is PAPER.[/green]")


@app.command()
def health(config_path: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """Check that the system can start and reconcile."""
    from apps.kernel import Kernel
    from execution.exchange.simulated import SimulatedVenue
    from monitoring import render_health

    cfg = _load(config_path)
    clock = LiveClock()
    venue = SimulatedVenue(cfg.data.venue, clock)
    kernel = Kernel(config=cfg, venue=venue, clock=clock)
    for symbol in cfg.data.symbols:
        kernel.add_instrument(_demo_instrument(symbol, cfg.data.venue))

    started = asyncio.run(kernel.start())
    console.print(render_health(kernel.health()))
    if not started:
        console.print("[red]Reconciliation did not complete cleanly; trading is halted.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Healthy.[/green]")


@app.command()
def backtest(
    symbol: str = typer.Option("BTC/USDT", "--symbol", "-s"),
    bars: int = typer.Option(3000, "--bars", "-n", help="Synthetic bars to generate"),
    seed: int = typer.Option(42, "--seed"),
    strategy: str = typer.Option("ema_cross", "--strategy"),
    audit: bool = typer.Option(True, "--audit/--no-audit", help="Run the bias audit"),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run a backtest on synthetic data, with the bias audit as a gate.

    Synthetic data exercises the machinery; it says nothing about any strategy's
    merit. No result printed here is evidence of profitability.
    """
    from data.storage.catalog import DataCatalog, synthesize_candles
    from research.backtesting import (
        BacktestConfig,
        BacktestEngine,
        audit_feature_set,
        compute_metrics,
    )
    from research.backtesting.costs import FillModelConfig
    from research.strategies import BuyAndHold, EMACrossStrategy, RSIMeanReversionStrategy

    cfg = _load(config_path)
    strategies = {
        "ema_cross": EMACrossStrategy,
        "rsi_reversion": RSIMeanReversionStrategy,
        "buy_and_hold": BuyAndHold,
    }
    if strategy not in strategies:
        console.print(
            f"[red]Unknown strategy {strategy!r}. Choose from {sorted(strategies)}.[/red]"
        )
        raise typer.Exit(code=2)

    instrument = _demo_instrument(symbol, cfg.data.venue)
    hour_ns = 3_600_000_000_000
    start = UnixNanos.from_iso("2022-01-01T00:00:00+00:00")
    candles = synthesize_candles(
        instrument.instrument_id, start=start, count=bars, interval_ns=hour_ns, seed=seed
    )
    catalog = DataCatalog()
    catalog.write_candles(candles)

    engine_strategy = strategies[strategy]()

    if audit:
        report = audit_feature_set(engine_strategy.feature_set, candles)
        verdict = "[green]PASS[/green]" if report.passed else "[red]FAIL[/red]"
        console.print(f"Bias audit: {verdict}")
        if not report.passed:
            console.print(json.dumps(report.to_dict(), indent=2))
            console.print(
                "[red]Refusing to report results from a strategy that fails the audit.[/red]"
            )
            raise typer.Exit(code=1)

    result = BacktestEngine(
        engine_strategy,
        instrument,
        BacktestConfig(
            starting_cash=cfg.starting_cash,
            seed=seed,
            # Same derivation the paper runtime uses, so the two are comparable.
            fill_model=FillModelConfig.from_settings(cfg.execution, instrument),
        ),
    ).run(candles, data_vintage_hash=catalog.vintage_hash)

    metrics = compute_metrics(
        result.equity_curve,
        result.trades,
        starting_cash=result.starting_cash,
        total_fees=result.total_fees,
    )

    table = Table(title=f"Backtest — {strategy}", show_header=True, header_style="bold")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for key, value in result.summary().items():
        table.add_row(key, str(value))
    console.print(table)

    if metrics.is_reportable:
        ratios = Table(title="Risk-adjusted", show_header=True, header_style="bold")
        ratios.add_column("Metric")
        ratios.add_column("Value", justify="right")
        for key in ("sharpe", "sortino", "calmar", "max_drawdown", "win_rate", "profit_factor"):
            ratios.add_row(key, str(metrics.to_dict()[key]))
        console.print(ratios)
    else:
        console.print(
            f"[yellow]Ratios withheld: {metrics.trade_count} trades is too small a "
            "sample to report.[/yellow]"
        )
    console.print(
        "[dim]Synthetic data. This exercises the engine and is not evidence about "
        "any strategy.[/dim]"
    )


@app.command()
def paper(
    symbol: str = typer.Option("BTC/USDT", "--symbol", "-s"),
    cycles: int = typer.Option(5, "--cycles", "-n"),
    seed: int = typer.Option(7, "--seed"),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run paper trading — the default mode.

    Uses a simulated venue behind the same port a live adapter implements, so the
    only difference from live is the venue itself.
    """
    from apps.kernel import Kernel
    from apps.paper import PaperTrader
    from data.storage.catalog import synthesize_candles
    from execution.exchange.simulated import SimulatedVenue, SimulatedVenueConfig
    from monitoring import render_dashboard
    from research.backtesting.costs import FillModelConfig
    from research.strategies import EMACrossStrategy
    from risk.position_sizing import FixedFractional

    cfg = _load(config_path)
    if cfg.environment is Environment.LIVE:
        console.print("[red]Use `tm live` for live trading.[/red]")
        raise typer.Exit(code=2)

    clock = LiveClock()
    instrument = _demo_instrument(symbol, cfg.data.venue)
    venue = SimulatedVenue(
        cfg.data.venue,
        clock,
        config=SimulatedVenueConfig(
            starting_balance=cfg.starting_cash,
            seed=cfg.seed,
            fill_model=FillModelConfig.from_settings(cfg.execution, instrument),
        ),
        instruments={instrument.instrument_id: instrument},
    )
    kernel = Kernel(config=cfg, venue=venue, clock=clock)
    kernel.add_instrument(instrument)

    if not asyncio.run(kernel.start()):
        console.print("[red]Startup reconciliation failed; refusing to trade.[/red]")
        raise typer.Exit(code=1)

    trader = PaperTrader(
        kernel=kernel, strategy=EMACrossStrategy(), sizer=FixedFractional(Decimal("0.1"))
    )

    hour_ns = 3_600_000_000_000
    now = int(clock.timestamp_ns())
    warmup = trader.strategy.warmup_bars + 120
    candles = synthesize_candles(
        instrument.instrument_id,
        start=UnixNanos(now - warmup * hour_ns),
        count=warmup - 1,
        interval_ns=hour_ns,
        seed=seed,
        volatility=0.01,
        drift=0.002,
    )
    trader.ingest(candles)

    async def run() -> list[Any]:
        results = []
        for i in range(cycles):
            last = candles[-1].close.value * (Decimal(1) + Decimal(i) / Decimal(1000))
            ts = clock.timestamp_ns()
            trader.ingest_book(
                OrderBook(
                    instrument_id=instrument.instrument_id,
                    ts_event=ts,
                    ts_init=ts,
                    sequence=i + 1,
                    bids=(BookLevel(price=Price(last, 2), size=Quantity(500, 6)),),
                    asks=(
                        BookLevel(
                            price=Price(last * Decimal("1.0002"), 2), size=Quantity(500, 6)
                        ),
                    ),
                )
            )
            results.append(await trader.run_cycle(instrument.instrument_id))
        return results

    results = asyncio.run(run())

    table = Table(title="Cycles", show_header=True, header_style="bold")
    for column in ("ts", "direction", "conviction", "risk", "filled", "note"):
        table.add_column(column)
    for result in results:
        table.add_row(
            result.ts.to_iso()[11:19],
            result.direction,
            f"{result.conviction:.2f}",
            result.risk_decision,
            result.filled,
            result.skipped_reason or result.deny_reason or "",
        )
    console.print(table)

    render_dashboard(
        performance=kernel.performance(),
        health=kernel.health(),
        risk_stats=kernel.risk_engine.stats(),
        execution_stats=kernel.execution_engine.stats.to_dict(),
        console=console,
    )
    asyncio.run(kernel.stop())


@app.command()
def dashboard(config_path: Path | None = typer.Option(None, "--config", "-c")) -> None:
    """Show a point-in-time dashboard for a freshly started kernel."""
    from apps.kernel import Kernel
    from execution.exchange.simulated import SimulatedVenue
    from monitoring import render_dashboard

    cfg = _load(config_path)
    clock = LiveClock()
    venue = SimulatedVenue(cfg.data.venue, clock)
    kernel = Kernel(config=cfg, venue=venue, clock=clock)
    for symbol in cfg.data.symbols:
        kernel.add_instrument(_demo_instrument(symbol, cfg.data.venue))
    asyncio.run(kernel.start())
    render_dashboard(
        performance=kernel.performance(),
        health=kernel.health(),
        risk_stats=kernel.risk_engine.stats(),
        execution_stats=kernel.execution_engine.stats.to_dict(),
        console=console,
    )


@app.command()
def audit(
    symbol: str = typer.Option("BTC/USDT", "--symbol", "-s"),
    bars: int = typer.Option(4000, "--bars", "-n"),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Run the lookahead and recursive bias audits over the shipped feature set."""
    from data.storage.catalog import synthesize_candles
    from research.backtesting import audit_feature_set
    from research.strategies import build_default_features

    cfg = _load(config_path)
    instrument = _demo_instrument(symbol, cfg.data.venue)
    candles = synthesize_candles(
        instrument.instrument_id,
        start=UnixNanos.from_iso("2022-01-01T00:00:00+00:00"),
        count=bars,
        interval_ns=3_600_000_000_000,
        seed=5,
    )
    report = audit_feature_set(build_default_features(), candles)
    console.print(json.dumps(report.to_dict(), indent=2))
    if not report.passed:
        console.print("[red]Bias audit FAILED.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Bias audit passed.[/green]")


@app.command()
def live(
    confirm: bool = typer.Option(
        False, "--i-understand-the-risk", help="Required acknowledgement"
    ),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Live trading. Refuses unless every safety precondition holds."""
    cfg = _load(config_path)

    problems: list[str] = []
    if cfg.environment is not Environment.LIVE:
        problems.append(f"environment is {cfg.environment.value}, not LIVE")
    if not cfg.live_trading_enabled:
        problems.append("live_trading_enabled is false (set LIVE_TRADING_ENABLED=true)")
    if not confirm:
        problems.append("--i-understand-the-risk was not passed")

    if problems:
        console.print("[red]Live trading refused:[/red]")
        for problem in problems:
            console.print(f"  • {problem}")
        console.print(
            "\n[yellow]Live trading is never enabled implicitly. It requires an "
            "explicit environment, an explicit flag, an explicit acknowledgement, "
            "and a live venue adapter.[/yellow]"
        )
        raise typer.Exit(code=2)

    console.print(
        "[yellow]No live venue adapter is configured in this build. Implement a "
        "VenuePort against your exchange and pass venue conformance before "
        "enabling live trading.[/yellow]"
    )
    raise typer.Exit(code=3)


if __name__ == "__main__":
    app()
