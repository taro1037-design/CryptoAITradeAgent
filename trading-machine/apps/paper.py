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
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ai.decision.gate import AdvisoryGate
from ai.memory.journal import DecisionJournal, OutcomeEvidence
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
    _resolved_trades: int = 0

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

    def resolve_outcomes(self) -> int:
        """Close the feedback loop: attach realised outcomes to their decisions.

        Called at the end of every cycle. Each newly closed trade is matched back
        to the decision that opened it and resolved with *measured* evidence —
        realised slippage against what the intent expected, the data quality and
        model health at the moment of the decision, and the regime at entry versus
        exit. The attribution follows from that evidence, deterministically.

        This is what stops the journal degenerating into "LONG lost 2%, so go SHORT
        next time". A loss whose slippage exceeded its whole result is a BAD_EXECUTION
        entry, and BAD_EXECUTION entries are not training labels (V-04).

        Returns the number of entries resolved.
        """
        engine = self.kernel.execution_engine
        closed = engine.closed_trades[self._resolved_trades :]
        self._resolved_trades = len(engine.closed_trades)
        resolved = 0
        for trade in closed:
            if trade.decision_id is None:
                continue
            entry = self.journal.get(trade.decision_id)
            if entry is None:
                continue
            self.journal.resolve(
                trade.decision_id,
                ts_resolved=trade.ts_exit,
                realised_pnl=trade.net_pnl,
                realised_return=float(trade.return_pct),
                holding_ns=trade.holding_ns,
                evidence=self._evidence_for(trade),
            )
            resolved += 1
        return resolved

    def _evidence_for(self, trade: Any) -> OutcomeEvidence:
        """Measure why a trade turned out the way it did. No model is consulted."""
        cache = self.kernel.cache
        timeframe = self.kernel.config.data.timeframe
        entry_snapshot = cache.snapshot(trade.instrument_id, trade.ts_entry, timeframe)

        # Realised slippage: what the fill cost against the reference at decision time.
        reference = entry_snapshot.reference_price
        slippage_bps = 0.0
        if reference is not None and reference.value:
            drift = (trade.entry_price.value - reference.value) / reference.value
            slippage_bps = abs(float(drift)) * 10_000

        return OutcomeEvidence(
            data_quality_ok=entry_snapshot.quality.is_trustworthy,
            model_healthy=self.kernel.is_tradeable,
            slippage_bps=slippage_bps,
            expected_slippage_bps=0.0,
            regime_at_entry=self._regime_label(trade.instrument_id, trade.ts_entry),
            regime_at_exit=self._regime_label(trade.instrument_id, trade.ts_exit),
            expected_move_pct=self._noise_floor(trade),
            max_tolerable_slippage_bps=float(self.kernel.config.risk.max_slippage_bps),
        )

    def _closes_before(self, instrument_id: InstrumentId, ts: UnixNanos) -> list[float]:
        return [
            float(b.close.value)
            for b in self.kernel.cache.bars(instrument_id, self.kernel.config.data.timeframe)
            if int(b.ts_close) <= int(ts)
        ]

    @staticmethod
    def _stdev(closes: Sequence[float]) -> float:
        returns = [
            (closes[i] - closes[i - 1]) / closes[i - 1]
            for i in range(1, len(closes))
            if closes[i - 1]
        ]
        if not returns:
            return 0.0
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / len(returns)
        return float(variance**0.5)

    def _noise_floor(self, trade: Any) -> float:
        """Typical move over the holding period, from realised volatility.

        A result inside this band is not evidence about the decision, whichever
        sign it carries: it is inside the range the instrument moves anyway.
        """
        closes = self._closes_before(trade.instrument_id, trade.ts_entry)
        if len(closes) < 20:
            return 0.0
        return self._stdev(closes[-20:])

    def _regime_label(self, instrument_id: InstrumentId, ts: UnixNanos) -> str:
        """Coarse volatility regime from data available at ``ts``, and nothing later.

        Three buckets from the ratio of short-window to long-window realised
        volatility. Deliberately coarse — this exists to answer "did the market
        change underneath the trade", not to be a regime model.
        """
        closes = self._closes_before(instrument_id, ts)
        if len(closes) < 100:
            return ""
        short = self._stdev(closes[-20:])
        long = self._stdev(closes[-100:])
        if long <= 0:
            return ""
        ratio = short / long
        if ratio > 1.5:
            return "HIGH_VOL"
        if ratio < 0.67:
            return "LOW_VOL"
        return "NORMAL_VOL"

    async def run_cycle(
        self, instrument_id: InstrumentId, *, as_of: UnixNanos | None = None
    ) -> TradingCycleResult:
        """One full evaluation. Returns what happened and why."""
        clock = self.kernel.clock
        now = as_of if as_of is not None else clock.timestamp_ns()
        result = TradingCycleResult(ts=now, instrument_id=instrument_id)
        # Resolve first: a trade closed by the position executor between cycles has
        # an outcome waiting, and an early return below must not strand it.
        self.resolve_outcomes()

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
        self.resolve_outcomes()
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
            "calibration": self.journal.calibration(),
            "kernel": self.kernel.summary(),
        }
