"""Versioned, hashed, immutable-at-runtime configuration.

Every limit is declarative and the whole config carries a content hash. A change is
a version bump recorded in the event store, so "why did this order pass?" is
answered by looking up the config active at that moment — not by asking what the
file says today (RISK_ARCHITECTURE.md sec. 9).

Live trading is off unless explicitly enabled *and* every safety precondition holds.
The default is paper; there is no code path that enables live implicitly.
"""

from __future__ import annotations

import hashlib
import os
from decimal import Decimal
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.domain.enums import Environment

__all__ = [
    "AIConfig",
    "AppConfig",
    "DataConfig",
    "ExecutionConfig",
    "RiskConfig",
    "load_config",
]

SECOND_NS = 1_000_000_000


class _Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", validate_assignment=True)


class RiskConfig(_Config):
    """Hard limits. Every field is a refusal the risk engine can point to."""

    # exposure
    max_gross_exposure: Decimal = Field(default=Decimal(100_000), gt=0)
    max_net_exposure: Decimal = Field(default=Decimal(50_000), gt=0)
    max_exposure_per_instrument: Decimal = Field(default=Decimal(25_000), gt=0)
    max_exposure_per_venue: Decimal = Field(default=Decimal(100_000), gt=0)
    max_exposure_per_cluster: Decimal = Field(default=Decimal(50_000), gt=0)
    max_concurrent_positions: int = Field(default=10, ge=1)

    # per order
    max_notional_per_order: Decimal = Field(default=Decimal(10_000), gt=0)
    min_notional_per_order: Decimal = Field(default=Decimal(10), ge=0)
    max_size_vs_book_depth_pct: Decimal = Field(default=Decimal("0.20"), gt=0, le=1)
    max_price_deviation_bps: Decimal = Field(default=Decimal(100), gt=0)
    max_spread_bps: Decimal = Field(default=Decimal(50), gt=0)
    max_slippage_bps: Decimal = Field(default=Decimal(50), gt=0)

    # leverage
    max_account_leverage: Decimal = Field(default=Decimal(1), ge=1)

    # loss budgets (fractions of equity)
    daily_loss_limit_pct: Decimal = Field(default=Decimal("0.02"), gt=0, le=1)
    max_drawdown_pct: Decimal = Field(default=Decimal("0.10"), gt=0, le=1)
    per_strategy_daily_loss_pct: Decimal = Field(default=Decimal("0.01"), gt=0, le=1)

    # rate
    max_orders_per_minute_per_strategy: int = Field(default=10, ge=1)
    max_orders_per_minute_global: int = Field(default=60, ge=1)

    # data health
    # Sized for the default 1h timeframe: bars are routinely an interval old, so
    # the deadline must exceed the interval or every order is denied as stale.
    max_data_staleness_ns: int = Field(default=2 * 3600 * SECOND_NS, gt=0)
    max_clock_drift_warn_ns: int = Field(default=2 * SECOND_NS, gt=0)
    max_clock_drift_halt_ns: int = Field(default=10 * SECOND_NS, gt=0)

    # regime thresholds — calibrated on in-sample data only (FinRL's rule).
    # Calibrating a risk threshold on the evaluation window is leakage that looks
    # like prudence.
    regime_elevated_percentile: float = Field(default=0.90, gt=0, lt=1)
    regime_extreme_percentile: float = Field(default=0.98, gt=0, lt=1)
    regime_elevated_size_multiplier: Decimal = Field(default=Decimal("0.5"), ge=0, le=1)

    # An open position with no mark is valued at its entry price so that it still
    # counts against the exposure limits (V-01). That price is stale by
    # construction, so by default the engine also declines to add new risk until
    # the book is fully priced again. Set False only with a deliberate reason.
    block_new_risk_when_unmarked: bool = True

    # How long REDUCING must hold with its triggering condition clear before the
    # system returns to ACTIVE on its own. A cooldown, not a delay: without one the
    # system oscillates across the threshold. HALTED is never auto-cleared.
    auto_recover_cooldown_ns: int = Field(default=15 * 60 * SECOND_NS, gt=0)

    # protections
    stoploss_guard_count: int = Field(default=3, ge=1)
    stoploss_guard_window_ns: int = Field(default=3600 * SECOND_NS, gt=0)
    stoploss_guard_lock_ns: int = Field(default=3600 * SECOND_NS, gt=0)
    rejection_guard_count: int = Field(default=5, ge=1)
    rejection_guard_window_ns: int = Field(default=600 * SECOND_NS, gt=0)
    cooldown_after_exit_ns: int = Field(default=0, ge=0)

    # a hard ceiling, deliberately redundant with every other limit (ADR-022)
    live_notional_cap: Decimal = Field(default=Decimal(1_000), gt=0)

    @model_validator(mode="after")
    def _check_coherence(self) -> Self:
        if self.max_clock_drift_halt_ns <= self.max_clock_drift_warn_ns:
            raise ValueError("halt drift threshold must exceed the warn threshold")
        if self.max_net_exposure > self.max_gross_exposure:
            raise ValueError("net exposure limit cannot exceed gross")
        if self.min_notional_per_order >= self.max_notional_per_order:
            raise ValueError("min notional must be below max notional")
        if self.regime_extreme_percentile <= self.regime_elevated_percentile:
            raise ValueError("extreme regime percentile must exceed elevated")
        return self


class DataConfig(_Config):
    venue: str = "binance"
    symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT")
    timeframe: str = "1h"
    catalog_path: Path = Path("./storage/catalog")
    max_book_depth: int = Field(default=20, ge=1)
    staleness_deadline_ns: int = Field(default=2 * 3600 * SECOND_NS, gt=0)
    rate_limit_per_minute: int = Field(default=1200, ge=1)


class ExecutionConfig(_Config):
    # simulation realism — all on by default. A simulator that fills unlimited size
    # against the same displayed depth is not a simulator.
    liquidity_consumption: bool = True
    max_book_participation: Decimal = Field(default=Decimal("0.25"), gt=0, le=1)
    latency_submit_ns: int = Field(default=50_000_000, ge=0)
    latency_fill_ns: int = Field(default=50_000_000, ge=0)
    reject_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    partial_fill_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    slippage_model: str = "book_walk"
    default_maker_fee: Decimal = Field(default=Decimal("0.001"), ge=0)
    default_taker_fee: Decimal = Field(default=Decimal("0.001"), ge=0)

    max_submit_retries: int = Field(default=3, ge=0)
    inflight_timeout_ns: int = Field(default=30 * SECOND_NS, gt=0)
    reconcile_interval_ns: int = Field(default=30 * SECOND_NS, gt=0)
    reconcile_startup_delay_ns: int = Field(default=5 * SECOND_NS, ge=0)
    position_mismatch_tolerance: Decimal = Field(default=Decimal("0.00000001"), ge=0)


class AIConfig(_Config):
    enabled: bool = Field(
        default=False,
        description="Off by default. Every strategy must work without it (ADR-010).",
    )
    provider: str = "null"
    model: str = ""
    advisory_ttl_ns: int = Field(default=3600 * SECOND_NS, gt=0)
    min_conviction: float = Field(default=0.3, ge=0.0, le=1.0)
    max_advisory_size_multiplier: Decimal = Field(
        default=Decimal("1.0"),
        ge=0,
        description=(
            "Ceiling on advisory influence over size. Deliberately asymmetric: an "
            "advisory may express caution freely and enthusiasm only within a fence."
        ),
    )
    min_advisory_size_multiplier: Decimal = Field(default=Decimal("0.5"), ge=0, le=1)
    max_debate_rounds: int = Field(default=1, ge=1, le=5)
    require_citations: bool = True
    max_cost_per_period: Decimal = Field(default=Decimal(10), ge=0)
    request_timeout_ns: int = Field(default=30 * SECOND_NS, gt=0)

    @model_validator(mode="after")
    def _check_band(self) -> Self:
        if self.min_advisory_size_multiplier > self.max_advisory_size_multiplier:
            raise ValueError("advisory size band is inverted")
        return self


class AppConfig(_Config):
    """Root configuration. Hashed so a decision can name the config that permitted it."""

    environment: Environment = Environment.PAPER
    live_trading_enabled: bool = False
    config_version: str = "1"
    seed: int = 42
    starting_cash: Decimal = Field(default=Decimal(100_000), gt=0)
    quote_currency: str = "USDT"

    risk: RiskConfig = Field(default_factory=RiskConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    ai: AIConfig = Field(default_factory=AIConfig)

    log_level: str = "INFO"
    state_path: Path = Path("./storage/state")
    journal_path: Path = Path("./storage/journal")

    @model_validator(mode="after")
    def _check_staleness_matches_timeframe(self) -> Self:
        """A staleness deadline shorter than the bar interval denies every order.

        Bars are only as fresh as their interval: on a 1h timeframe, data is
        routinely 59 minutes old and that is normal, not stale. Pairing it with a
        60-second deadline produces a system where every intent is refused for
        STALE_DATA and nothing ever trades — a misconfiguration that looks like a
        working system with no signals. Fail at construction instead.
        """
        from data.market.ccxt_adapter import timeframe_to_ns

        try:
            interval_ns = timeframe_to_ns(self.data.timeframe)
        except ValueError as exc:
            raise ValueError(f"invalid data.timeframe: {exc}") from exc

        minimum = int(interval_ns * 1.5)
        if self.risk.max_data_staleness_ns < minimum:
            raise ValueError(
                f"risk.max_data_staleness_ns ({self.risk.max_data_staleness_ns / 1e9:.0f}s) "
                f"is shorter than 1.5x the {self.data.timeframe} bar interval "
                f"({minimum / 1e9:.0f}s). Every order would be denied for stale data. "
                "Raise the deadline or shorten the timeframe."
            )
        if self.data.staleness_deadline_ns < minimum:
            raise ValueError(
                f"data.staleness_deadline_ns is shorter than 1.5x the "
                f"{self.data.timeframe} bar interval; the cache would mark every "
                "snapshot stale"
            )
        return self

    @model_validator(mode="after")
    def _check_live_gate(self) -> Self:
        """Live requires an explicit flag. There is no implicit path to real money."""
        if self.environment is Environment.LIVE and not self.live_trading_enabled:
            raise ValueError(
                "environment=LIVE requires live_trading_enabled=true. "
                "Live trading is never enabled implicitly (ADR-022)."
            )
        if self.live_trading_enabled and self.environment is not Environment.LIVE:
            raise ValueError(
                f"live_trading_enabled=true is meaningless with environment="
                f"{self.environment}; set environment=LIVE or clear the flag"
            )
        return self

    @property
    def config_hash(self) -> str:
        """Content hash. Recorded on every decision so the config is recoverable."""
        payload = self.model_dump_json(exclude={"state_path", "journal_path", "log_level"})
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @property
    def is_simulated(self) -> bool:
        return self.environment.is_simulated

    def summary(self) -> dict[str, Any]:
        return {
            "environment": self.environment.value,
            "live_trading_enabled": self.live_trading_enabled,
            "config_hash": self.config_hash,
            "config_version": self.config_version,
            "seed": self.seed,
            "ai_enabled": self.ai.enabled,
            "venue": self.data.venue,
            "symbols": list(self.data.symbols),
        }


def _coerce_env_value(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in {"true", "yes", "1", "on"}:
        return True
    if lowered in {"false", "no", "0", "off"}:
        return False
    return raw


def load_config(
    path: str | Path | None = None,
    *,
    env: dict[str, str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load config from YAML, then environment, then explicit overrides.

    Environment variables use ``TM_`` with ``__`` for nesting, e.g.
    ``TM_RISK__MAX_DRAWDOWN_PCT=0.05``. ``LIVE_TRADING_ENABLED`` is honoured as a
    bare name because the build spec names it, and because a safety flag should be
    hard to set by accident but easy to find.
    """
    data: dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if p.exists():
            loaded = yaml.safe_load(p.read_text()) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"config at {p} must be a mapping, got {type(loaded).__name__}")
            data = loaded

    source = os.environ if env is None else env
    for key, raw in source.items():
        if key == "LIVE_TRADING_ENABLED":
            data["live_trading_enabled"] = _coerce_env_value(raw)
            continue
        if not key.startswith("TM_"):
            continue
        parts = key[3:].lower().split("__")
        cursor = data
        for part in parts[:-1]:
            existing = cursor.get(part)
            if not isinstance(existing, dict):
                existing = {}
                cursor[part] = existing
            cursor = existing
        cursor[parts[-1]] = _coerce_env_value(raw)

    if overrides:
        for key, value in overrides.items():
            data[key] = value

    return AppConfig(**data)
