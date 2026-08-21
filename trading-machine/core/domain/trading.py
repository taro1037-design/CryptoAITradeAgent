"""Trading domain: signals, predictions, decisions, orders, fills, positions.

The type boundary in this module is the containment mechanism. Reading outward
from the venue:

    Signal / Prediction  (evidence)
        -> StrategyDecision           Ring 3 output
        -> OrderIntent                Ring 3 -> Gate B
        -> RiskDecision               Gate B verdict
        -> Order                      Ring 2, only constructible from an approved intent

``Order.from_approved_intent`` is the only public constructor that produces an
order, and it requires a ``RiskDecision`` that allows. There is no path from a
strategy — or from the AI plane, which cannot even name ``OrderIntent`` — to an
order that does not carry a risk verdict (ADR-001, ADR-010).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Self

from pydantic import Field, model_validator

from core.domain.enums import (
    CloseType,
    DenyReason,
    LiquiditySide,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionSide,
    RiskDecisionType,
    SignalDirection,
    TimeInForce,
    Urgency,
)
from core.domain.identifiers import (
    AdvisoryId,
    ClientOrderId,
    DecisionId,
    InstrumentId,
    IntentId,
    ModelId,
    PositionId,
    StrategyId,
    TradeId,
    VenueOrderId,
    derive_id,
)
from core.domain.market import DomainModel
from core.domain.primitives import Price, Quantity, UnixNanos

__all__ = [
    "AccountState",
    "CheckResult",
    "DecisionProvenance",
    "ExecutionConstraints",
    "Fill",
    "ModelVersion",
    "Order",
    "OrderIntent",
    "Position",
    "Prediction",
    "RiskDecision",
    "Signal",
    "StrategyDecision",
    "TradeRecord",
]


# --------------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------------


class Signal(DomainModel):
    """A deterministic signal from a strategy's own computation.

    ``ts_available`` is the point-in-time gate: a signal may only be consumed by a
    decision taken at or after it. It is normally the close of the bar the signal
    was computed from, never that bar's open.
    """

    signal_id: str = Field(min_length=1)
    instrument_id: InstrumentId
    strategy_id: StrategyId
    direction: SignalDirection
    strength: float = Field(ge=0.0, le=1.0, description="Conviction in [0, 1]")
    ts_event: UnixNanos
    ts_available: UnixNanos
    feature_snapshot: dict[str, float] = Field(default_factory=dict)
    warmup_satisfied: bool = True

    @model_validator(mode="after")
    def _check_availability(self) -> Self:
        if int(self.ts_available) < int(self.ts_event):
            raise ValueError("ts_available precedes ts_event — a signal cannot precede its data")
        return self

    @property
    def signed_strength(self) -> float:
        return self.direction.sign * self.strength


class ModelVersion(DomainModel):
    """An immutable model artifact identity.

    A model *is* its training window: ``training_end`` is part of the identity so
    that "which model produced this prediction, and what could it have seen?" is
    answerable months later (AI_ARCHITECTURE.md sec. 3, from FreqAI's
    ``timestamp_model_id``).
    """

    model_id: ModelId
    version: str = Field(min_length=1)
    model_type: str = Field(min_length=1)
    training_start: UnixNanos
    training_end: UnixNanos
    feature_set_id: str = Field(min_length=1)
    feature_schema_hash: str = Field(min_length=1)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    training_metrics: dict[str, float] = Field(default_factory=dict)
    validation_metrics: dict[str, float] = Field(default_factory=dict)
    created_at: UnixNanos
    code_sha: str = ""
    data_vintage_hash: str = ""

    @model_validator(mode="after")
    def _check_window(self) -> Self:
        if int(self.training_end) <= int(self.training_start):
            raise ValueError("training_end must be after training_start")
        return self

    @property
    def key(self) -> str:
        return f"{self.model_id}:{self.version}"


class Prediction(DomainModel):
    """A model output. Cannot be constructed without full provenance.

    Design principle 8 is enforced by the type: ``model_id``, ``model_version``,
    ``ts_event``, ``ts_inference``, and ``input_hash`` are all required. ``input_hash``
    makes a prediction re-derivable — given the hash you can retrieve the exact
    feature vector and re-run the model, so debugging is a lookup rather than an
    archaeology project.
    """

    prediction_id: str = Field(min_length=1)
    model_id: ModelId
    model_version: str = Field(min_length=1)
    instrument_id: InstrumentId
    ts_event: UnixNanos
    ts_inference: UnixNanos
    input_hash: str = Field(min_length=1)
    value: float
    confidence: float = Field(ge=0.0, le=1.0)
    horizon_ns: int = Field(gt=0)
    target: str = Field(default="return", min_length=1)

    @model_validator(mode="after")
    def _check_timing(self) -> Self:
        if int(self.ts_inference) < int(self.ts_event):
            raise ValueError("ts_inference precedes ts_event — inference cannot predate its input")
        return self

    @classmethod
    def make(
        cls,
        *,
        model: ModelVersion,
        instrument_id: InstrumentId,
        ts_event: UnixNanos,
        ts_inference: UnixNanos,
        input_hash: str,
        value: float,
        confidence: float,
        horizon_ns: int,
        target: str = "return",
    ) -> Prediction:
        return cls(
            prediction_id=derive_id(
                "prediction", model.key, instrument_id, int(ts_event), input_hash, target
            ),
            model_id=model.model_id,
            model_version=model.version,
            instrument_id=instrument_id,
            ts_event=ts_event,
            ts_inference=ts_inference,
            input_hash=input_hash,
            value=value,
            confidence=confidence,
            horizon_ns=horizon_ns,
            target=target,
        )


# --------------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------------


class DecisionProvenance(DomainModel):
    """The causal chain behind a decision. Satisfies design principle 6."""

    signal_ids: tuple[str, ...] = ()
    prediction_ids: tuple[str, ...] = ()
    advisory_ids: tuple[AdvisoryId, ...] = ()
    feature_set_version: str = ""
    data_vintage_hash: str = ""
    score_breakdown: dict[str, float] = Field(default_factory=dict)


class StrategyDecision(DomainModel):
    """A strategy's deterministic conclusion, before sizing and before risk."""

    decision_id: DecisionId
    strategy_id: StrategyId
    instrument_id: InstrumentId
    direction: SignalDirection
    conviction: float = Field(ge=0.0, le=1.0)
    ts_decision: UnixNanos
    provenance: DecisionProvenance = Field(default_factory=DecisionProvenance)
    rationale: str = ""
    used_advisory: bool = Field(
        default=False,
        description="Whether an AI advisory contributed; False means the deterministic baseline",
    )


class ExecutionConstraints(DomainModel):
    max_slippage_bps: Decimal = Field(default=Decimal(50), ge=0)
    time_in_force: TimeInForce = TimeInForce.GTC
    post_only: bool = False
    reduce_only: bool = False
    expire_at: UnixNanos | None = None


class OrderIntent(DomainModel):
    """Ring 3's request to change exposure. Gate B's input.

    Expresses a *target*, not an order: the execution layer decides how to get
    there. This is why the strategy layer never needs an order API and therefore
    never has one (Hummingbot's controller/executor split).
    """

    intent_id: IntentId
    decision_id: DecisionId
    strategy_id: StrategyId
    instrument_id: InstrumentId
    side: OrderSide
    quantity: Quantity
    order_type: OrderType = OrderType.MARKET
    limit_price: Price | None = None
    trigger_price: Price | None = None
    urgency: Urgency = Urgency.NORMAL
    constraints: ExecutionConstraints = Field(default_factory=ExecutionConstraints)
    provenance: DecisionProvenance = Field(default_factory=DecisionProvenance)
    ts_created: UnixNanos

    @model_validator(mode="after")
    def _check_price_requirements(self) -> Self:
        if self.order_type.requires_price and self.limit_price is None:
            raise ValueError(f"{self.order_type} requires limit_price")
        if self.order_type.requires_trigger and self.trigger_price is None:
            raise ValueError(f"{self.order_type} requires trigger_price")
        if self.order_type is OrderType.MARKET and self.limit_price is not None:
            raise ValueError("MARKET orders must not carry a limit_price")
        if self.quantity.is_zero:
            raise ValueError("intent quantity must be positive")
        return self


class CheckResult(DomainModel):
    """One risk check's outcome, recorded whether it passed or failed.

    Recording passes as well as failures is what makes "how close did we come to
    this limit?" answerable. A limit that is never approached is protecting nothing;
    a limit approached constantly is about to fire. Both are invisible in a system
    that logs only failures (RISK_ARCHITECTURE.md sec. 10).
    """

    name: str = Field(min_length=1)
    passed: bool
    reason: DenyReason | None = None
    detail: str = ""
    observed: float | None = None
    limit: float | None = None

    @property
    def utilisation(self) -> float | None:
        """Fraction of the limit consumed, for near-miss monitoring."""
        if self.observed is None or self.limit is None or self.limit == 0:
            return None
        return abs(self.observed) / abs(self.limit)


class RiskDecision(DomainModel):
    """Gate B's verdict. The only thing that authorises an order to exist."""

    intent_id: IntentId
    decision: RiskDecisionType
    checks_run: tuple[CheckResult, ...] = ()
    approved_quantity: Quantity | None = None
    deny_reason: DenyReason | None = None
    detail: str = ""
    ts_evaluated: UnixNanos

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.decision is RiskDecisionType.DENY:
            if self.deny_reason is None:
                raise ValueError("a DENY decision must carry a deny_reason")
            if self.approved_quantity is not None:
                raise ValueError("a DENY decision must not carry an approved_quantity")
        else:
            if self.approved_quantity is None:
                raise ValueError(f"a {self.decision} decision must carry an approved_quantity")
            if self.approved_quantity.is_zero:
                raise ValueError("an approving decision must not approve zero quantity")
            if self.deny_reason is not None:
                raise ValueError("an approving decision must not carry a deny_reason")
        return self

    @property
    def is_approved(self) -> bool:
        return self.decision is not RiskDecisionType.DENY

    @property
    def failed_checks(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks_run if not c.passed)


# --------------------------------------------------------------------------------
# Orders and fills
# --------------------------------------------------------------------------------


class Order(DomainModel):
    """An order. Constructible only from a risk-approved intent.

    Immutable: state changes produce a new instance via the order state machine
    (:mod:`execution.orders.state_machine`), which validates every transition. An
    order is the fold of its event history, never a mutable record.
    """

    client_order_id: ClientOrderId
    intent_id: IntentId
    decision_id: DecisionId | None = Field(
        default=None,
        description=(
            "The decision this order serves. None only for an order adopted from "
            "the venue, which by definition no local decision produced. Carrying "
            "it here is what lets a fill be traced back to the reasoning that "
            "caused it without joining through the intent table."
        ),
    )
    strategy_id: StrategyId
    instrument_id: InstrumentId
    side: OrderSide
    order_type: OrderType
    quantity: Quantity
    limit_price: Price | None = None
    trigger_price: Price | None = None
    time_in_force: TimeInForce = TimeInForce.GTC
    post_only: bool = False
    reduce_only: bool = False
    status: OrderStatus = OrderStatus.INITIALIZED
    filled_quantity: Quantity
    avg_fill_price: Price | None = None
    venue_order_id: VenueOrderId | None = None
    ts_created: UnixNanos
    ts_last_event: UnixNanos
    reject_reason: str = ""
    attempt: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_fill_bounds(self) -> Self:
        if self.filled_quantity.value > self.quantity.value:
            raise ValueError(
                f"filled {self.filled_quantity} exceeds order quantity {self.quantity}"
            )
        if self.status is OrderStatus.FILLED and self.filled_quantity.value != self.quantity.value:
            raise ValueError("FILLED status requires filled_quantity == quantity")
        return self

    @classmethod
    def from_approved_intent(
        cls,
        intent: OrderIntent,
        risk_decision: RiskDecision,
        *,
        client_order_id: ClientOrderId | None = None,
        ts_now: UnixNanos | None = None,
    ) -> Order:
        """Build an order from an intent that risk approved.

        Raises if the verdict denies, does not match the intent, or is missing.
        This is the enforcement point for design principle 5: no order exists
        without a passing risk verdict for *that specific intent*.
        """
        if risk_decision.intent_id != intent.intent_id:
            raise ValueError(
                f"risk decision is for intent {risk_decision.intent_id}, "
                f"not {intent.intent_id} — verdicts are not transferable"
            )
        if not risk_decision.is_approved:
            raise ValueError(
                f"cannot build an order from a denied intent "
                f"({risk_decision.deny_reason}): {risk_decision.detail}"
            )
        approved = risk_decision.approved_quantity
        assert approved is not None  # guaranteed by RiskDecision's validator
        ts = ts_now if ts_now is not None else intent.ts_created
        return cls(
            client_order_id=client_order_id
            or ClientOrderId.derive(intent.strategy_id, intent.intent_id, 0),
            intent_id=intent.intent_id,
            decision_id=intent.decision_id,
            strategy_id=intent.strategy_id,
            instrument_id=intent.instrument_id,
            side=intent.side,
            order_type=intent.order_type,
            quantity=approved,
            limit_price=intent.limit_price,
            trigger_price=intent.trigger_price,
            time_in_force=intent.constraints.time_in_force,
            post_only=intent.constraints.post_only,
            reduce_only=intent.constraints.reduce_only,
            status=OrderStatus.INITIALIZED,
            filled_quantity=Quantity(0, approved.precision),
            ts_created=ts,
            ts_last_event=ts,
        )

    @property
    def remaining_quantity(self) -> Quantity:
        return self.quantity - self.filled_quantity

    @property
    def is_open(self) -> bool:
        return self.status.is_open

    @property
    def is_terminal(self) -> bool:
        return self.status.is_terminal

    @property
    def is_in_flight(self) -> bool:
        return self.status.is_in_flight


class Fill(DomainModel):
    """An execution against an order. The atom of position and PnL accounting."""

    trade_id: TradeId
    client_order_id: ClientOrderId
    instrument_id: InstrumentId
    side: OrderSide
    quantity: Quantity
    price: Price
    fee: Decimal = Decimal(0)
    fee_currency: str = ""
    liquidity_side: LiquiditySide = LiquiditySide.TAKER
    ts_event: UnixNanos
    venue_order_id: VenueOrderId | None = None

    @model_validator(mode="after")
    def _check_positive(self) -> Self:
        if self.quantity.is_zero:
            raise ValueError("fill quantity must be positive")
        return self

    @property
    def notional(self) -> Decimal:
        return self.quantity.value * self.price.value


class Position(DomainModel):
    """Net exposure in one instrument for one strategy.

    Positions are *derived* from fills, never written directly, so they are
    verifiable: recompute from the event store and compare
    (EXECUTION_ARCHITECTURE.md sec. 10).
    """

    position_id: PositionId
    instrument_id: InstrumentId
    strategy_id: StrategyId
    side: PositionSide
    quantity: Quantity
    avg_entry_price: Price
    realized_pnl: Decimal = Decimal(0)
    fees_paid: Decimal = Decimal(0)
    funding_paid: Decimal = Decimal(0)
    ts_opened: UnixNanos
    ts_last_update: UnixNanos
    ts_closed: UnixNanos | None = None
    close_type: CloseType | None = None
    economics_proven: bool = Field(
        default=True,
        description=(
            "False when reconciliation recovered the position from bounded venue "
            "history that could not prove its cost basis. Evidence-gated economics: "
            "we recover the record and decline to fabricate the rest."
        ),
    )

    @property
    def is_open(self) -> bool:
        return self.side is not PositionSide.FLAT and not self.quantity.is_zero

    @property
    def signed_quantity(self) -> Decimal:
        return self.quantity.value * self.side.sign

    def unrealized_pnl(self, mark_price: Price, contract_size: Decimal = Decimal(1)) -> Decimal:
        """Mark-to-market PnL. Zero for a flat position, and zero if unprovable."""
        if not self.is_open or not self.economics_proven:
            return Decimal(0)
        delta = mark_price.value - self.avg_entry_price.value
        return delta * self.quantity.value * contract_size * self.side.sign

    def notional(self, mark_price: Price, contract_size: Decimal = Decimal(1)) -> Decimal:
        return self.quantity.value * contract_size * mark_price.value


class AccountState(DomainModel):
    """Venue-reported account state. The venue is the source of truth (principle 15)."""

    venue: str = Field(min_length=1)
    ts_event: UnixNanos
    balances: dict[str, Decimal] = Field(default_factory=dict, description="Total per currency")
    available: dict[str, Decimal] = Field(default_factory=dict, description="Free per currency")
    quote_currency: str = "USDT"

    @property
    def total_equity(self) -> Decimal:
        return self.balances.get(self.quote_currency, Decimal(0))

    @property
    def free_collateral(self) -> Decimal:
        return self.available.get(self.quote_currency, Decimal(0))


class TradeRecord(DomainModel):
    """A completed round trip: entry through exit, with realized economics.

    This is the unit the decision journal resolves and the unit performance
    analytics consume.
    """

    trade_record_id: str = Field(min_length=1)
    position_id: PositionId
    instrument_id: InstrumentId
    strategy_id: StrategyId
    side: PositionSide
    quantity: Quantity
    entry_price: Price
    exit_price: Price
    ts_entry: UnixNanos
    ts_exit: UnixNanos
    realized_pnl: Decimal
    fees_paid: Decimal = Decimal(0)
    funding_paid: Decimal = Decimal(0)
    close_type: CloseType
    decision_id: DecisionId | None = None

    @model_validator(mode="after")
    def _check_ordering(self) -> Self:
        if int(self.ts_exit) < int(self.ts_entry):
            raise ValueError("ts_exit precedes ts_entry")
        return self

    @property
    def holding_ns(self) -> int:
        return int(self.ts_exit) - int(self.ts_entry)

    @property
    def net_pnl(self) -> Decimal:
        """PnL after all realized costs. The only PnL figure worth reporting."""
        return self.realized_pnl - self.fees_paid - self.funding_paid

    @property
    def return_pct(self) -> Decimal:
        cost = self.entry_price.value * self.quantity.value
        return self.net_pnl / cost if cost else Decimal(0)

    @property
    def is_win(self) -> bool:
        return self.net_pnl > 0
