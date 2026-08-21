"""The paper trading runtime.

The first runnable mode, and the promotion gate to live. It exercises everything
except the venue's matching engine and real counterparty behaviour: real data
timing, real gaps, real reconnects, real rate limits, real clock drift.

The loop is deliberately explicit about ordering, because the order is a
correctness property:

    ingest -> reconcile -> decide -> size -> RISK -> execute -> fold in fills

Risk sits between sizing and execution and there is no path around it. The strategy
never sees an order API; it produces intents, and the intent endpoint is consumed
by the risk engine alone.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from ai.decision.gate import AdvisoryGate
from ai.memory.journal import DecisionJournal
from ai.researchers.graph import ResearchGraph
from apps.kernel import Kernel
from core.domain.enums import OrderSide, SignalDirection
from core.domain.identifiers import InstrumentId, IntentId, derive_id
from core.domain.market import Candle, OrderBook
from core.domain.portfolio import DecisionRecord
from core.domain.primitives import UnixNanos
from core.domain.trading import ExecutionConstraints, OrderIntent
from execution.exchange.simulated import SimulatedVenue
from research.strategies.base import Strategy, StrategyContext
from risk.position_sizing import Sizer, SizingContext

__all__ = ["PaperTrader", "TradingCycleResult"]

logger = logging.getLogger(__name__)


@dataclass
class TradingCycleResult:
    """What one evaluation cycle did, and why."""

    ts: UnixNanos
    instrument_id: InstrumentId
    direction: str = "FLAT"
    conviction: float = 0.0
    used_advisory: bool = False
    sized_quantity: str = "0"
    risk_decision: str = "NONE"
    deny_reason: str | None = None
    order_id: str | None = None
    filled: str = "0"
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts.to_iso(),
            "instrument": str(self.instrument_id),
            "direction": self.direction,
            "conviction": round(self.conviction, 4),
            "used_advisory": self.used_advisory,
            "sized_quantity": self.sized_quantity,
            "risk_decision": self.risk_decision,
            "deny_reason": self.deny_reason,
            "order_id": self.order_id,
            "filled": self.filled,
            "skipped_reason": self.skipped_reason,
        }


@dataclass
class PaperTrader:
    """Drives one strategy over one or more instruments in PAPER mode."""

    kernel: Kernel
    strategy: Strategy
    sizer: Sizer
    journal: DecisionJournal = field(default_factory=DecisionJournal)
    research_graph: ResearchGraph | None = None
    advisory_gate: AdvisoryGate | None = None

    cycles: list[TradingCycleResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.advisory_gate is None:
            self.advisory_gate = AdvisoryGate(
                min_conviction=self.kernel.config.ai.min_conviction,
                require_citations=self.kernel.config.ai.require_citations,
                max_cost_per_period=self.kernel.config.ai.max_cost_per_period,
                bus=self.kernel.bus,
            )

    def ingest(self, candles: list[Candle]) -> int:
        """Feed bars into the market-state cache."""
        accepted = 0
        for candle in candles:
            self.kernel.cache.update_bar(candle)
            accepted += 1
        return accepted

    def ingest_book(self, book: OrderBook) -> None:
        """Feed depth to both the cache and the venue.

        Both need it, for different reasons, and feeding only one is a silent
        failure: the cache uses depth for freshness and spread checks, while the
        simulated venue fills against it. A book that reaches only the venue leaves
        the risk engine looking at stale data and denying every order.
        """
        self.kernel.cache.update_book(book)
        venue = self.kernel.venue
        if isinstance(venue, SimulatedVenue):
            venue.update_book(book)

    async def run_cycle(
        self, instrument_id: InstrumentId, *, as_of: UnixNanos | None = None
    ) -> TradingCycleResult:
        """One full evaluation. Returns what happened and why."""
        clock = self.kernel.clock
        now = as_of if as_of is not None else clock.timestamp_ns()
        result = TradingCycleResult(ts=now, instrument_id=instrument_id)

        instrument = self.kernel.cache.instrument(instrument_id)
        if instrument is None:
            result.skipped_reason = "instrument not in cache"
            self.cycles.append(result)
            return result

        if not self.kernel.is_tradeable:
            result.skipped_reason = f"not tradeable: {self.kernel.risk_engine.trading_state.value}"
            self.cycles.append(result)
            return result

        # --- 1. market state and features --------------------------------------
        snapshot = self.kernel.cache.snapshot(
            instrument_id, now, self.kernel.config.data.timeframe
        )
        bars = self.kernel.cache.bars(instrument_id, self.kernel.config.data.timeframe)
        if len(bars) <= self.strategy.warmup_bars:
            result.skipped_reason = (
                f"warm-up unmet: {len(bars)} bars, need {self.strategy.warmup_bars + 1}"
            )
            self.cycles.append(result)
            return result

        vectors = self.strategy.feature_set.compute(list(bars))
        features = self.strategy.feature_set.available_at(vectors, now)
        if features is None or not features.warmup_satisfied:
            result.skipped_reason = "no feature vector available at this time"
            self.cycles.append(result)
            return result

        # --- 2. optional advisory, off the critical path -------------------------
        advisory = None
        if self.kernel.config.ai.enabled and self.research_graph is not None:
            try:
                candidate = self.research_graph.run(
                    instrument_id=instrument_id,
                    snapshot=snapshot,
                    features=dict(features.values),
                    as_of=now,
                )
                assert self.advisory_gate is not None
                advisory = self.advisory_gate.validate(
                    candidate, as_of=now, expected_instrument=instrument_id
                ).usable
            except Exception:
                # An AI failure must never stop trading; the baseline runs.
                logger.exception("research graph failed; continuing on the baseline")
                advisory = None

        # --- 3. deterministic decision --------------------------------------------
        decision = self.strategy.decide(
            StrategyContext(
                instrument_id=instrument_id,
                as_of=now,
                snapshot=snapshot,
                features=features,
                advisory=advisory,
                history=vectors,
            )
        )
        result.direction = decision.direction.value
        result.conviction = decision.conviction
        result.used_advisory = decision.used_advisory

        portfolio = self.kernel.cache.portfolio(now)
        record = DecisionRecord(
            decision_id=decision.decision_id,
            strategy_id=self.strategy.strategy_id,
            instrument_id=instrument_id,
            ts_decision=now,
            equity_before=portfolio.equity,
            cash_before=portfolio.cash,
            mark_price=(
                snapshot.reference_price.value if snapshot.reference_price else None
            ),
            data_quality=snapshot.quality,
            trading_state=self.kernel.risk_engine.trading_state,
            decision=decision,
            feature_snapshot=dict(features.values),
            sizer_id=self.sizer.sizer_id,
        )

        if decision.direction is SignalDirection.FLAT:
            self.journal.record(record)
            result.skipped_reason = "flat decision"
            self.cycles.append(result)
            return result

        # --- 4. sizing (an allocation policy, then validated by risk) ------------
        reference = snapshot.reference_price
        if reference is None:
            result.skipped_reason = "no reference price"
            self.cycles.append(result)
            return result

        quantity = self.sizer.size(
            SizingContext(
                instrument=instrument,
                snapshot=snapshot,
                portfolio=portfolio,
                conviction=decision.conviction,
                reference_price=reference.value,
                volatility=features.get("rvol_20", float("nan")) or None,
            )
        )
        result.sized_quantity = str(quantity)
        if quantity.is_zero:
            self.journal.record(record)
            result.skipped_reason = "sizer returned zero"
            self.cycles.append(result)
            return result

        intent = OrderIntent(
            intent_id=IntentId(
                derive_id("intent", decision.decision_id, instrument_id, int(now))
            ),
            decision_id=decision.decision_id,
            strategy_id=self.strategy.strategy_id,
            instrument_id=instrument_id,
            side=OrderSide.BUY if decision.direction is SignalDirection.LONG else OrderSide.SELL,
            quantity=quantity,
            constraints=ExecutionConstraints(
                max_slippage_bps=self.kernel.config.risk.max_slippage_bps
            ),
            provenance=decision.provenance,
            ts_created=now,
        )
        record = record.model_copy(update={"intent": intent})

        # --- 5. RISK: the mandatory hop ------------------------------------------
        verdict = self.kernel.risk_engine.evaluate(
            intent, instrument=instrument, snapshot=snapshot, portfolio=portfolio
        )
        record = record.model_copy(update={"risk_decision": verdict})
        result.risk_decision = verdict.decision.value
        result.deny_reason = verdict.deny_reason.value if verdict.deny_reason else None

        if not verdict.is_approved:
            self.journal.record(record)
            self.cycles.append(result)
            return result

        # --- 6. execution ----------------------------------------------------------
        order = await self.kernel.execution_engine.submit(intent, verdict)
        result.order_id = str(order.client_order_id)

        # --- 7. fold in whatever the venue did ------------------------------------
        venue = self.kernel.venue
        if isinstance(venue, SimulatedVenue):
            for fill in await venue.fetch_fills():
                if not self.kernel.cache.has_seen_trade(str(fill.trade_id)):
                    self.kernel.execution_engine.on_fill(fill)

        updated = self.kernel.cache.order(order.client_order_id)
        if updated is not None:
            result.filled = str(updated.filled_quantity)
            record = record.model_copy(
                update={
                    "orders": (updated,),
                    "fills": self.kernel.cache.fills(order.client_order_id),
                }
            )

        self.journal.record(record)
        self.cycles.append(result)
        return result

    async def run(
        self,
        instrument_ids: list[InstrumentId],
        *,
        cycles: int = 1,
        interval_seconds: float = 0.0,
    ) -> list[TradingCycleResult]:
        """Run the loop over a set of instruments."""
        out: list[TradingCycleResult] = []
        for _ in range(cycles):
            for instrument_id in instrument_ids:
                out.append(await self.run_cycle(instrument_id))
            if interval_seconds > 0:
                await asyncio.sleep(interval_seconds)
        return out

    def summary(self) -> dict[str, Any]:
        by_outcome: dict[str, int] = {}
        for cycle in self.cycles:
            key = (
                cycle.skipped_reason
                or cycle.deny_reason
                or (cycle.risk_decision if cycle.risk_decision != "NONE" else "no action")
            )
            by_outcome[key] = by_outcome.get(key, 0) + 1
        return {
            "cycles": len(self.cycles),
            "outcomes": dict(sorted(by_outcome.items(), key=lambda kv: -kv[1])),
            "journal": self.journal.stats(),
            "kernel": self.kernel.summary(),
        }
