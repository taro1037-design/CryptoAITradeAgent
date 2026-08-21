"""Portfolio and the decision audit record."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, ClassVar

from pydantic import Field

from core.domain.enums import DataQuality, TradingState
from core.domain.identifiers import (
    ClientOrderId,
    DecisionId,
    InstrumentId,
    IntentId,
    StrategyId,
)
from core.domain.market import DomainModel
from core.domain.primitives import UnixNanos
from core.domain.trading import (
    AccountState,
    Fill,
    Order,
    OrderIntent,
    Position,
    RiskDecision,
    StrategyDecision,
)

__all__ = ["DecisionRecord", "Portfolio"]


class Portfolio(DomainModel):
    """A point-in-time portfolio snapshot. Derived state, never written directly."""

    ts: UnixNanos
    cash: Decimal
    quote_currency: str = "USDT"
    positions: tuple[Position, ...] = ()
    marks: dict[InstrumentId, Decimal] = Field(default_factory=dict)
    peak_equity: Decimal = Decimal(0)
    realized_pnl: Decimal = Decimal(0)
    fees_paid: Decimal = Decimal(0)
    funding_paid: Decimal = Decimal(0)
    account: AccountState | None = None

    @property
    def open_positions(self) -> tuple[Position, ...]:
        return tuple(p for p in self.positions if p.is_open)

    @property
    def position_count(self) -> int:
        return len(self.open_positions)

    def position_for(self, instrument_id: InstrumentId) -> Position | None:
        for p in self.open_positions:
            if p.instrument_id == instrument_id:
                return p
        return None

    def valuation_price(self, position: Position) -> Decimal:
        """The price used to value a position, and never zero.

        A missing mark used to mean the position vanished from every exposure
        total: ``gross_exposure`` skipped it, so ten unmarked positions reported
        zero exposure and the gross limit silently stopped existing. That is
        fail-open, and it is reachable — a position adopted by reconciliation in
        an instrument the data plane never subscribed to has no mark at all.

        Falling back to the entry price is stale, but stale-and-nonzero is a
        limit that still binds. The staleness is not swallowed: the position also
        lands in ``unmarked_positions``, and ``MarkIntegrityCheck`` refuses new
        risk while any exist (V-01).
        """
        mark = self.marks.get(position.instrument_id)
        return mark if mark is not None else position.avg_entry_price.value

    @property
    def unmarked_positions(self) -> tuple[Position, ...]:
        """Open positions with no current mark. Valued at entry, trusted for nothing."""
        return tuple(p for p in self.open_positions if p.instrument_id not in self.marks)

    @property
    def unmarked_exposure(self) -> Decimal:
        """Exposure carried at fallback prices. Non-zero means the book is not fully priced."""
        return sum(
            (p.quantity.value * p.avg_entry_price.value for p in self.unmarked_positions),
            Decimal(0),
        )

    @property
    def unproven_positions(self) -> tuple[Position, ...]:
        """Open positions whose cost basis reconciliation could not prove."""
        return tuple(p for p in self.open_positions if not p.economics_proven)

    @property
    def is_fully_priced(self) -> bool:
        return not self.unmarked_positions

    @property
    def unrealized_pnl(self) -> Decimal:
        """Mark-to-market PnL. Requires both a real mark and a proven cost basis.

        Unlike market value, PnL is *not* recoverable without the entry price, and
        the entry-price fallback would make it identically zero — a fabricated
        number. Unmarked or unproven positions are excluded here on purpose.
        """
        total = Decimal(0)
        for p in self.open_positions:
            mark = self.marks.get(p.instrument_id)
            if mark is None or not p.economics_proven:
                continue
            total += (mark - p.avg_entry_price.value) * p.quantity.value * p.side.sign
        return total

    @property
    def position_value(self) -> Decimal:
        """Signed market value of open positions.

        Cash is debited for the full notional when a position opens and credited
        when it closes, so equity must add the position's *market value* back — not
        merely its unrealized PnL. Adding only the PnL under-reports equity by the
        entire cost basis, which then propagates into drawdown, leverage, and every
        risk check that reads them.

        Market value is ``signed_quantity x price`` and needs no cost basis, so
        ``economics_proven`` does not gate it (it gates ``unrealized_pnl``, which
        genuinely cannot be computed without an entry price). Excluding unproven
        positions here while counting them in ``gross_exposure`` reported a
        1x book as 50x leverage (V-08).
        """
        return sum(
            (p.signed_quantity * self.valuation_price(p) for p in self.open_positions),
            Decimal(0),
        )

    @property
    def equity(self) -> Decimal:
        """Cash plus the market value of open positions."""
        return self.cash + self.position_value

    @property
    def gross_exposure(self) -> Decimal:
        """Sum of absolute position notionals. Every open position counts."""
        return sum(
            (p.quantity.value * self.valuation_price(p) for p in self.open_positions),
            Decimal(0),
        )

    @property
    def net_exposure(self) -> Decimal:
        """Signed sum of position notionals."""
        return sum(
            (p.signed_quantity * self.valuation_price(p) for p in self.open_positions),
            Decimal(0),
        )

    def exposure_for(self, instrument_id: InstrumentId) -> Decimal:
        p = self.position_for(instrument_id)
        return Decimal(0) if p is None else p.quantity.value * self.valuation_price(p)

    @property
    def leverage(self) -> Decimal:
        eq = self.equity
        return self.gross_exposure / eq if eq > 0 else Decimal(0)

    @property
    def drawdown(self) -> Decimal:
        """Fractional drawdown from peak equity, in [0, 1]."""
        if self.peak_equity <= 0:
            return Decimal(0)
        dd = (self.peak_equity - self.equity) / self.peak_equity
        return max(Decimal(0), dd)


class DecisionRecord(DomainModel):
    """The audit row. Design principle 6 made concrete.

    The field layout deliberately mirrors VectorBT's ``log_dt``: pre-state, request,
    validation, execution, post-state, outcome. One row answers what was asked, what
    state we were in, what happened, why, and what changed
    (ARCHITECTURE.md sec. 6).

    ``outcome_*`` fields start unset. They are filled in by the decision journal when
    the outcome becomes knowable, which is the two-phase pending/resolved protocol
    (ADR-012).
    """

    decision_id: DecisionId
    strategy_id: StrategyId
    instrument_id: InstrumentId
    ts_decision: UnixNanos

    # --- pre-state ---
    equity_before: Decimal = Decimal(0)
    position_before: Decimal = Decimal(0)
    cash_before: Decimal = Decimal(0)
    mark_price: Decimal | None = None
    data_quality: DataQuality = DataQuality.OK
    trading_state: TradingState = TradingState.ACTIVE

    # --- inputs ---
    decision: StrategyDecision | None = None
    feature_snapshot: dict[str, float] = Field(default_factory=dict)
    data_vintage_hash: str = ""

    # --- request ---
    intent: OrderIntent | None = None
    sizer_id: str = ""

    # --- validation ---
    risk_decision: RiskDecision | None = None
    config_hash: str = Field(
        default="",
        description=(
            "Content hash of the configuration in force. Without it, 'why did this "
            "order pass?' is answered by whatever the config file says today."
        ),
    )

    # --- execution ---
    orders: tuple[Order, ...] = ()
    fills: tuple[Fill, ...] = ()

    # --- post-state ---
    equity_after: Decimal | None = None
    position_after: Decimal | None = None
    realized_costs: dict[str, Decimal] = Field(default_factory=dict)
    latency_ns: dict[str, int] = Field(default_factory=dict)

    # --- outcome (resolved later; see ai.memory.journal) ---
    outcome_resolved: bool = False
    outcome_pnl: Decimal | None = None
    outcome_return: float | None = None
    outcome_holding_ns: int | None = None
    outcome_attribution: str = ""
    reflection: str = ""
    ts_resolved: UnixNanos | None = None

    @property
    def intent_id(self) -> IntentId | None:
        return self.intent.intent_id if self.intent else None

    @property
    def was_executed(self) -> bool:
        return bool(self.fills)

    @property
    def was_denied(self) -> bool:
        return self.risk_decision is not None and not self.risk_decision.is_approved

    @property
    def client_order_ids(self) -> tuple[ClientOrderId, ...]:
        return tuple(o.client_order_id for o in self.orders)

    def explain(self) -> dict[str, Any]:
        """The whole causal chain, reconstructed from one row.

        Structured by the eleven questions an audit has to be able to answer about
        any decision the system made. Each key is one of them, and each is filled
        from data the record already carries — nothing here is recomputed, so what
        this returns is what was true at the time rather than what would be true
        now (AUDIT 9).
        """
        decision = self.decision
        provenance = decision.provenance if decision else None
        rd = self.risk_decision
        return {
            "what": {
                "decision_id": str(self.decision_id),
                "direction": decision.direction.value if decision else None,
                "conviction": decision.conviction if decision else None,
                "requested_qty": str(self.intent.quantity) if self.intent else None,
                "sizer": self.sizer_id,
            },
            "when": {
                "ts_decision": self.ts_decision.to_iso(),
                "ts_decision_ns": int(self.ts_decision),
                "ts_resolved": self.ts_resolved.to_iso() if self.ts_resolved else None,
                "latency_ns": dict(self.latency_ns),
            },
            "why": {
                "rationale": decision.rationale if decision else "",
                "score_breakdown": dict(provenance.score_breakdown) if provenance else {},
                "signal_ids": list(provenance.signal_ids) if provenance else [],
                "used_advisory": decision.used_advisory if decision else False,
            },
            "which_model": {
                "prediction_ids": list(provenance.prediction_ids) if provenance else [],
                "advisory_ids": (
                    [str(a) for a in provenance.advisory_ids] if provenance else []
                ),
                "feature_set_version": provenance.feature_set_version if provenance else "",
            },
            "which_data": {
                "data_vintage_hash": self.data_vintage_hash
                or (provenance.data_vintage_hash if provenance else ""),
                "mark_price": str(self.mark_price) if self.mark_price is not None else None,
                "data_quality": self.data_quality.value,
                "feature_snapshot": dict(self.feature_snapshot),
            },
            "which_strategy": {
                "strategy_id": str(self.strategy_id),
                "instrument_id": str(self.instrument_id),
                "trading_state": self.trading_state.value,
            },
            "what_risk_check": {
                "config_hash": self.config_hash,
                "verdict": rd.decision.value if rd else None,
                "approved_qty": str(rd.approved_quantity) if rd and rd.approved_quantity else None,
                "deny_reason": rd.deny_reason.value if rd and rd.deny_reason else None,
                # Every check, not only the failures: a limit passed at 99%
                # utilisation is the interesting one.
                "checks": (
                    [
                        {
                            "name": c.name,
                            "passed": c.passed,
                            "observed": c.observed,
                            "limit": c.limit,
                            "detail": c.detail,
                        }
                        for c in rd.checks_run
                    ]
                    if rd
                    else []
                ),
            },
            "what_order": [
                {
                    "client_order_id": str(o.client_order_id),
                    "status": o.status.value,
                    "side": o.side.value,
                    "type": o.order_type.value,
                    "quantity": str(o.quantity),
                    "limit_price": str(o.limit_price) if o.limit_price else None,
                    "attempt": o.attempt,
                    "reject_reason": o.reject_reason,
                }
                for o in self.orders
            ],
            "what_fill": [
                {
                    "trade_id": str(f.trade_id),
                    "ts": f.ts_event.to_iso(),
                    "price": str(f.price),
                    "quantity": str(f.quantity),
                    "fee": str(f.fee),
                    "liquidity": f.liquidity_side.value,
                }
                for f in self.fills
            ],
            "what_outcome": {
                "resolved": self.outcome_resolved,
                "pnl": str(self.outcome_pnl) if self.outcome_pnl is not None else None,
                "return": self.outcome_return,
                "holding_ns": self.outcome_holding_ns,
                "attribution": self.outcome_attribution,
                "reflection": self.reflection,
                "equity_before": str(self.equity_before),
                "equity_after": (
                    str(self.equity_after) if self.equity_after is not None else None
                ),
                "realized_costs": {k: str(v) for k, v in self.realized_costs.items()},
            },
        }

    AUDIT_QUESTIONS: ClassVar[tuple[str, ...]] = (
        "what",
        "when",
        "why",
        "which_model",
        "which_data",
        "which_strategy",
        "what_risk_check",
        "what_order",
        "what_fill",
        "what_outcome",
    )
