"""CLI dashboard rendering."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from monitoring.metrics import HealthReport, HealthStatus, PerformanceSnapshot

__all__ = ["render_dashboard", "render_health", "render_performance"]

_STATUS_STYLE = {
    HealthStatus.OK: "green",
    HealthStatus.DEGRADED: "yellow",
    HealthStatus.UNHEALTHY: "red",
}


def render_performance(snapshot: PerformanceSnapshot, *, title: str = "Performance") -> Table:
    table = Table(title=title, show_header=True, header_style="bold")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    for label, value in (
        ("Equity", str(snapshot.equity)),
        ("Cash", str(snapshot.cash)),
        ("Unrealized PnL", str(snapshot.unrealized_pnl)),
        ("Realized PnL", str(snapshot.realized_pnl)),
        ("Fees paid", str(snapshot.fees_paid)),
        ("Funding paid", str(snapshot.funding_paid)),
        ("Peak equity", str(snapshot.peak_equity)),
        ("Drawdown", f"{float(snapshot.drawdown):.2%}"),
        ("Gross exposure", str(snapshot.gross_exposure)),
        ("Net exposure", str(snapshot.net_exposure)),
        ("Leverage", f"{float(snapshot.leverage):.2f}x"),
        ("Open positions", str(snapshot.open_positions)),
        ("Trades", str(snapshot.trade_count)),
    ):
        table.add_row(label, value)

    if snapshot.is_reportable:
        for label, value in (
            ("Win rate", f"{snapshot.win_rate:.1%}"),
            ("Profit factor", f"{snapshot.profit_factor:.2f}"),
            ("Expectancy", f"{snapshot.expectancy:.4f}"),
            ("Sharpe", f"{snapshot.sharpe:.2f}"),
            ("Sortino", f"{snapshot.sortino:.2f}"),
        ):
            table.add_row(label, value)
    else:
        # Below ~30 trades these ratios are noise. Printing them anyway is how a
        # four-trade sample gets mistaken for a result.
        table.add_row(
            "Ratios",
            f"[dim]withheld: {snapshot.trade_count} trades is too small a sample[/dim]",
        )
    return table


def render_health(report: HealthReport) -> Table:
    table = Table(title="Health", show_header=True, header_style="bold")
    table.add_column("Component")
    table.add_column("Status")
    table.add_column("Detail")
    for component, status in sorted(report.components.items()):
        table.add_row(
            component,
            f"[{_STATUS_STYLE[status]}]{status.value}[/{_STATUS_STYLE[status]}]",
            report.details.get(component, ""),
        )
    return table


def render_dashboard(
    *,
    performance: PerformanceSnapshot,
    health: HealthReport,
    risk_stats: dict[str, Any] | None = None,
    execution_stats: dict[str, Any] | None = None,
    console: Console | None = None,
) -> None:
    console = console or Console()
    status = health.status
    console.print(
        Panel(
            f"[{_STATUS_STYLE[status]}]{status.value}[/{_STATUS_STYLE[status]}]",
            title="System",
            expand=False,
        )
    )
    console.print(render_performance(performance))
    console.print(render_health(health))

    if risk_stats:
        table = Table(title="Risk", show_header=True, header_style="bold")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Evaluated", str(risk_stats.get("evaluated", 0)))
        table.add_row("Denied", str(risk_stats.get("denied", 0)))
        table.add_row("Reduced", str(risk_stats.get("reduced", 0)))
        table.add_row("Approval rate", str(risk_stats.get("approval_rate", 0.0)))
        table.add_row("Trading state", str(risk_stats.get("trading_state", "?")))
        for reason, count in (risk_stats.get("denials_by_reason") or {}).items():
            table.add_row(f"  denied: {reason}", str(count))
        # Near-miss telemetry: how close we came to each limit.
        for check, utilisation in list((risk_stats.get("peak_utilisation") or {}).items())[:5]:
            table.add_row(f"  peak use: {check}", f"{utilisation:.1%}")
        console.print(table)

    if execution_stats:
        table = Table(title="Execution", show_header=True, header_style="bold")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        for key, value in execution_stats.items():
            table.add_row(key.replace("_", " "), str(value))
        console.print(table)
