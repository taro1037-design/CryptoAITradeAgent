"""Portfolio and the decision audit record."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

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

    @property
    def unrealized_pnl(self) -> Decimal:
        total = Decimal(0)
        for p in self.open_positions:
            mark = self.marks.get(p.instrument_id)
            if mark is None or not p.economics_proven:
                continue
            total += (mark - p.avg_entry_price.value) * p.quantity.value * p.side.sign
        return total

    @property
    def position_value(self) -> Decimal:
        """Signed mark-to-market value of open positions.

        Cash is debited for the full notional when a position opens and credited
        when it closes, so equity must add the position's *market value* back — not
        merely its unrealized PnL. Adding only the PnL under-reports equity by the
        entire cost basis, which then propagates into drawdown, leverage, and every
        risk check that reads them.

        Positions whose economics reconciliation could not prove are excluded: we
        know the size but not the cost basis, and a mark against an unknown entry is
        not a number worth carrying into a limit check.
        """
        return sum(
            (
                p.signed_quantity * mark
                for p in self.open_positions
                if p.economics_proven and (mark := self.marks.get(p.instrument_id)) is not None
            ),
            Decimal(0),
        )

    @property
    def equity(self) -> Decimal:
        """Cash plus the mark-to-market value of open positions."""
        return self.cash + self.position_value

    @property
    def gross_exposure(self) -> Decimal:
        """Sum of absolute position notionals. Unmarked positions are skipped."""
        return sum(
            (
                p.quantity.value * mark
                for p in self.open_positions
                if (mark := self.marks.get(p.instrument_id)) is not None
            ),
            Decimal(0),
        )

    @property
    def net_exposure(self) -> Decimal:
        """Signed sum of position notionals."""
        return sum(
            (
                p.quantity.value * mark * p.side.sign
                for p in self.open_positions
                if (mark := self.marks.get(p.instrument_id)) is not None
            ),
            Decimal(0),
        )

    def exposure_for(self, instrument_id: InstrumentId) -> Decimal:
        p = self.position_for(instrument_id)
        mark = self.marks.get(instrument_id)
        if p is None or mark is None:
            return Decimal(0)
        return p.quantity.value * mark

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
        """A flat, human-auditable summary of the whole causal chain."""
        rd = self.risk_decision
        return {
            "decision_id": str(self.decision_id),
            "ts": self.ts_decision.to_iso(),
            "instrument": str(self.instrument_id),
            "strategy": str(self.strategy_id),
            "direction": self.decision.direction.value if self.decision else None,
            "conviction": self.decision.conviction if self.decision else None,
            "used_advisory": self.decision.used_advisory if self.decision else False,
            "score_breakdown": (
                dict(self.decision.provenance.score_breakdown) if self.decision else {}
            ),
            "requested_qty": str(self.intent.quantity) if self.intent else None,
            "risk_decision": rd.decision.value if rd else None,
            "approved_qty": str(rd.approved_quantity) if rd and rd.approved_quantity else None,
            "deny_reason": rd.deny_reason.value if rd and rd.deny_reason else None,
            "checks_failed": [c.name for c in rd.failed_checks] if rd else [],
            "orders": [str(o.client_order_id) for o in self.orders],
            "fills": len(self.fills),
            "filled_qty": str(sum((f.quantity.value for f in self.fills), Decimal(0))),
            "costs": {k: str(v) for k, v in self.realized_costs.items()},
            "outcome_pnl": str(self.outcome_pnl) if self.outcome_pnl is not None else None,
            "reflection": self.reflection,
        }
