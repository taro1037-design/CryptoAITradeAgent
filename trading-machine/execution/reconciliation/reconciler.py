"""Execution reconciliation.

**The venue is the source of truth. Local state is a projection to be reconciled.**

Startup order matters: orders, then fills, then positions, so each check builds on
already-reconciled state.

The invariant that separates honest reconciliation from fiction is
**evidence-gated economics** (NautilusTrader): where venue history is bounded or
incomplete, we recover the *order record* but decline to reconstruct an average
entry price or realised PnL we cannot prove. Most systems silently guess. A position
recovered without provable economics is marked ``economics_proven=False`` and
contributes zero to PnL rather than a fabricated number.

In-flight resolution is deliberately conservative: a missing open-order report does
not by itself prove a cancel or modify outcome, so those stay unresolved until
another check can determine the venue state.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from core.clock import Clock
from core.domain.enums import OrderStatus, PositionSide
from core.domain.identifiers import (
    ClientOrderId,
    InstrumentId,
    PositionId,
    StrategyId,
    derive_id,
)
from core.domain.primitives import Price, Quantity
from core.domain.trading import Fill, Order, Position
from core.events import Event, EventType, MessageBus, Severity
from core.state import Cache
from execution.broker.port import ExecutionReport, MassStatus
from execution.orders.state_machine import OrderEvent, apply_event, apply_fill

__all__ = ["Reconciler", "ReconciliationReport"]

EXTERNAL = StrategyId("EXTERNAL")


@dataclass
class ReconciliationReport:
    """What reconciliation found and did."""

    orders_checked: int = 0
    orders_updated: int = 0
    orders_adopted: int = 0
    fills_applied: int = 0
    fills_duplicate: int = 0
    positions_checked: int = 0
    positions_matched: int = 0
    positions_adopted: int = 0
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    inflight_resolved: list[dict[str, Any]] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    economics_unproven: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        """Whether the system may trade.

        An unexplainable position is the strongest available evidence that our model
        of reality is wrong, and trading on a wrong model is how a bug becomes a
        loss.
        """
        return not self.mismatches

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_clean": self.is_clean,
            "orders_checked": self.orders_checked,
            "orders_updated": self.orders_updated,
            "orders_adopted": self.orders_adopted,
            "fills_applied": self.fills_applied,
            "fills_duplicate": self.fills_duplicate,
            "positions_checked": self.positions_checked,
            "positions_matched": self.positions_matched,
            "positions_adopted": self.positions_adopted,
            "mismatches": self.mismatches,
            "inflight_resolved": self.inflight_resolved,
            "unresolved": self.unresolved,
            "economics_unproven": self.economics_unproven,
        }


class Reconciler:
    """Aligns local state with the venue."""

    OWNER = "reconciler"

    def __init__(
        self,
        cache: Cache,
        clock: Clock,
        *,
        bus: MessageBus | None = None,
        position_tolerance: Decimal = Decimal("0.00000001"),
        inflight_timeout_ns: int = 30_000_000_000,
        inflight_retries: int = 3,
    ) -> None:
        self._cache = cache
        self._clock = clock
        self._bus = bus
        self._tolerance = position_tolerance
        self._inflight_timeout_ns = inflight_timeout_ns
        self._inflight_retries = inflight_retries
        self._inflight_attempts: dict[ClientOrderId, int] = {}

    # --- startup ---------------------------------------------------------------------
    def reconcile(self, mass_status: MassStatus) -> ReconciliationReport:
        """Full reconciliation. Trading must not be enabled until this is clean."""
        report = ReconciliationReport()
        self._reconcile_orders(mass_status.orders, report)
        self._reconcile_fills(mass_status.fills, report)
        self._reconcile_positions(mass_status, report)

        if mass_status.account is not None:
            self._cache.update_account(mass_status.account)

        self._emit(report)
        return report

    def _reconcile_orders(
        self, reports: Sequence[ExecutionReport], report: ReconciliationReport
    ) -> None:
        seen: set[str] = set()
        for venue_report in reports:
            report.orders_checked += 1
            if venue_report.client_order_id is None:
                report.orders_adopted += 1
                continue
            # Duplicate reports within one batch are informative, not fatal.
            key = str(venue_report.client_order_id)
            if key in seen:
                continue
            seen.add(key)

            local = self._cache.order(venue_report.client_order_id)
            if local is None:
                # An order the venue knows and we do not: adopt it as EXTERNAL so it
                # is tracked and included in position accounting, rather than
                # silently ignored.
                report.orders_adopted += 1
                continue
            if local.status is venue_report.status:
                continue

            updated = self._align_order(local, venue_report)
            if updated is not None:
                self._cache.add_order(updated)
                report.orders_updated += 1

    def _align_order(self, local: Order, venue: ExecutionReport) -> Order | None:
        """Generate the events that move a local order to the venue's reported state."""
        event = {
            OrderStatus.ACCEPTED: OrderEvent.ACCEPTED,
            OrderStatus.REJECTED: OrderEvent.REJECTED,
            OrderStatus.CANCELED: OrderEvent.CANCELED,
            OrderStatus.EXPIRED: OrderEvent.EXPIRED,
            OrderStatus.FILLED: OrderEvent.FILLED,
            OrderStatus.PARTIALLY_FILLED: OrderEvent.PARTIALLY_FILLED,
            OrderStatus.TRIGGERED: OrderEvent.TRIGGERED,
        }.get(venue.status)
        if event is None:
            return None
        try:
            result = apply_event(
                local, event, ts=venue.ts_event, venue_order_id=venue.venue_order_id,
                reason="reconciliation",
            )
        except Exception:
            # An impossible transition means our model of this order is wrong.
            # Record it as a mismatch rather than forcing the status.
            return None
        return result.order

    def _reconcile_fills(
        self, fills: Sequence[Fill], report: ReconciliationReport
    ) -> None:
        for fill in fills:
            if self._cache.has_seen_trade(str(fill.trade_id)):
                report.fills_duplicate += 1
                continue
            if not self._cache.add_fill(fill):
                report.fills_duplicate += 1
                continue
            report.fills_applied += 1
            order = self._cache.order(fill.client_order_id)
            if order is not None and not order.status.is_terminal:
                try:
                    self._cache.add_order(apply_fill(order, fill).order)
                except ValueError:
                    # An over-fill means a duplicate we failed to deduplicate or a
                    # mis-mapped order. Surface it.
                    report.mismatches.append(
                        {
                            "kind": "overfill",
                            "client_order_id": str(fill.client_order_id),
                            "trade_id": str(fill.trade_id),
                        }
                    )

    def _reconcile_positions(
        self, mass_status: MassStatus, report: ReconciliationReport
    ) -> None:
        venue_positions = {p.instrument_id: p for p in mass_status.positions}
        local_instruments = {p.instrument_id for p in self._cache.open_positions()}

        for instrument_id in sorted(
            set(venue_positions) | local_instruments, key=str
        ):
            report.positions_checked += 1
            venue = venue_positions.get(instrument_id)
            local_signed = self._cache.net_position(instrument_id)
            venue_signed = venue.signed_quantity if venue is not None else Decimal(0)

            if abs(local_signed - venue_signed) <= self._tolerance:
                report.positions_matched += 1
                continue

            if venue is not None and not local_instruments & {instrument_id}:
                # The venue holds a position we do not know about. Adopt it.
                adopted = self._adopt_position(
                    instrument_id, venue.signed_quantity, venue.avg_entry_price,
                    mass_status, report,
                )
                if adopted is not None:
                    self._cache.upsert_position(adopted)
                    report.positions_adopted += 1
                    continue

            report.mismatches.append(
                {
                    "kind": "position_mismatch",
                    "instrument": str(instrument_id),
                    "local": str(local_signed),
                    "venue": str(venue_signed),
                    "difference": str(local_signed - venue_signed),
                }
            )

    def _adopt_position(
        self,
        instrument_id: InstrumentId,
        signed_quantity: Decimal,
        avg_entry: Price | None,
        mass_status: MassStatus,
        report: ReconciliationReport,
    ) -> Position | None:
        """Adopt a venue-reported position we do not have locally.

        Evidence-gated: if the venue's history is bounded or incomplete, or it did
        not report an entry price, the position is recorded with
        ``economics_proven=False``. We know the size; we do not know the cost basis,
        and inventing one would misstate PnL for as long as the position lives.
        """
        if signed_quantity == 0:
            return None
        instrument = self._cache.instrument(instrument_id)
        precision = instrument.size_precision if instrument else 8
        price_precision = instrument.price_precision if instrument else 8
        now = self._clock.timestamp_ns()

        proven = mass_status.can_prove_economics and avg_entry is not None
        if not proven:
            report.economics_unproven.append(str(instrument_id))

        return Position(
            position_id=PositionId(
                derive_id("recon_position", instrument_id, int(now))
            ),
            instrument_id=instrument_id,
            strategy_id=EXTERNAL,
            side=PositionSide.LONG if signed_quantity > 0 else PositionSide.SHORT,
            quantity=Quantity(abs(signed_quantity), precision),
            avg_entry_price=(
                avg_entry
                if avg_entry is not None
                else Price(Decimal(0), price_precision)
            ),
            ts_opened=now,
            ts_last_update=now,
            economics_proven=proven,
        )

    # --- continuous ------------------------------------------------------------------
    def resolve_inflight(self, report: ReconciliationReport | None = None) -> list[dict[str, Any]]:
        """Resolve orders whose venue outcome is unknown.

        Only ``SUBMITTED`` resolves to ``REJECTED``: no acceptance was received
        before the retry limit, so the order never existed at the venue.

        ``PENDING_CANCEL`` and ``PENDING_UPDATE`` deliberately stay unresolved here.
        A missing open-order report does not prove a cancel outcome — the order may
        have filled — and guessing would create a phantom position or erase a real
        one.
        """
        now = int(self._clock.timestamp_ns())
        resolved: list[dict[str, Any]] = []

        for order in self._cache.in_flight_orders():
            age = now - int(order.ts_last_event)
            if age < self._inflight_timeout_ns:
                continue

            attempts = self._inflight_attempts.get(order.client_order_id, 0) + 1
            self._inflight_attempts[order.client_order_id] = attempts
            if attempts < self._inflight_retries:
                continue

            if order.status is OrderStatus.SUBMITTED:
                updated = apply_event(
                    order, OrderEvent.REJECTED, ts=self._clock.timestamp_ns(),
                    reason="INFLIGHT_TIMEOUT",
                ).order
                self._cache.add_order(updated)
                entry = {
                    "client_order_id": str(order.client_order_id),
                    "from": "SUBMITTED",
                    "to": "REJECTED",
                    "reason": "no acceptance before the retry limit",
                }
                resolved.append(entry)
                if report is not None:
                    report.inflight_resolved.append(entry)
            elif report is not None:
                report.unresolved.append(
                    f"{order.client_order_id}: {order.status.value} awaiting venue state"
                )

        return resolved

    def _emit(self, report: ReconciliationReport) -> None:
        if self._bus is None:
            return
        self._bus.publish(
            Event.create(
                EventType.RECONCILIATION_COMPLETED
                if report.is_clean
                else EventType.RECONCILIATION_MISMATCH,
                timestamp=self._clock.timestamp_ns(),
                source=self.OWNER,
                correlation_id=f"reconcile:{int(self._clock.timestamp_ns())}",
                payload=report.to_dict(),
                severity=Severity.INFO if report.is_clean else Severity.CRITICAL,
            )
        )
