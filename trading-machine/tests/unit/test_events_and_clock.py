"""Event system, bus authorisation, clock determinism, cache projection."""

from __future__ import annotations

import logging
from decimal import Decimal

import pytest

from core.clock import LiveClock, TestClock
from core.domain import (
    DataQuality,
    InstrumentId,
    Price,
    Quantity,
    Tick,
    UnixNanos,
)
from core.events import (
    Event,
    EventType,
    InMemoryEventStore,
    MessageBus,
    PublisherNotAuthorised,
    Severity,
)
from core.state import Cache
from tests.conftest import HOUR, MINUTE, T0, make_candle


class TestEventIdentity:
    def test_all_mandatory_fields_present(self) -> None:
        required = {
            "event_id", "timestamp", "source", "correlation_id", "payload", "schema_version"
        }
        assert required <= set(Event.model_fields)

    def test_event_id_is_content_derived_not_random(self) -> None:
        kwargs = {"timestamp": T0, "source": "s", "correlation_id": "c", "payload": {"a": 1}}
        a = Event.create(EventType.SIGNAL_CREATED, **kwargs)
        b = Event.create(EventType.SIGNAL_CREATED, **kwargs)
        assert a.event_id == b.event_id

    def test_payload_key_order_does_not_change_identity(self) -> None:
        a = Event.create(
            EventType.SIGNAL_CREATED,
            timestamp=T0, source="s", correlation_id="c", payload={"a": 1, "b": 2},
        )
        b = Event.create(
            EventType.SIGNAL_CREATED,
            timestamp=T0, source="s", correlation_id="c", payload={"b": 2, "a": 1},
        )
        assert a.event_id == b.event_id

    def test_different_payloads_differ(self) -> None:
        a = Event.create(
            EventType.SIGNAL_CREATED, timestamp=T0, source="s", correlation_id="c",
            payload={"a": 1},
        )
        b = Event.create(
            EventType.SIGNAL_CREATED, timestamp=T0, source="s", correlation_id="c",
            payload={"a": 2},
        )
        assert a.event_id != b.event_id

    def test_dedup_key_pins_identity_independently_of_payload(self) -> None:
        # A fill's identity is the venue trade id, not the surrounding payload.
        a = Event.create(
            EventType.FULL_FILL, timestamp=T0, source="s", correlation_id="c",
            payload={"noise": 1}, dedup_key="trade-99",
        )
        b = Event.create(
            EventType.FULL_FILL, timestamp=T0, source="s", correlation_id="c",
            payload={"noise": 2}, dedup_key="trade-99",
        )
        assert a.event_id == b.event_id

    def test_causation_chain_propagates_correlation(self) -> None:
        root = Event.create(
            EventType.MARKET_DATA, timestamp=T0, source="feed", correlation_id="chain-1"
        )
        child = root.caused(EventType.SIGNAL_CREATED, timestamp=T0, source="strategy")
        grandchild = child.caused(EventType.ORDER_INTENT_CREATED, timestamp=T0, source="strategy")
        assert grandchild.correlation_id == "chain-1"
        assert grandchild.causation_id == child.event_id

    def test_market_data_is_not_state_affecting(self) -> None:
        # Tick-rate data belongs in the catalog; putting it in the ordered log
        # forces the log to be trimmed, and the log is what an incident needs.
        assert not EventType.MARKET_DATA.is_state_affecting
        assert not EventType.ORDERBOOK_UPDATE.is_state_affecting
        assert EventType.FULL_FILL.is_state_affecting
        assert EventType.RISK_CHECK_FAILED.is_state_affecting

    def test_system_error_cannot_be_info_severity(self) -> None:
        with pytest.raises(Exception, match="SYSTEM_ERROR"):
            Event.create(
                EventType.SYSTEM_ERROR, timestamp=T0, source="s", correlation_id="c",
                severity=Severity.INFO,
            )

    def test_spec_mandated_event_types_all_exist(self) -> None:
        for name in [
            "MARKET_DATA", "ORDERBOOK_UPDATE", "SIGNAL_CREATED", "AI_ANALYSIS_COMPLETED",
            "RISK_CHECK_STARTED", "RISK_CHECK_FAILED", "ORDER_INTENT_CREATED",
            "ORDER_SUBMITTED", "ORDER_ACCEPTED", "ORDER_REJECTED", "PARTIAL_FILL",
            "FULL_FILL", "POSITION_UPDATED", "POSITION_CLOSED", "MODEL_RETRAINED",
            "SYSTEM_WARNING", "SYSTEM_ERROR", "KILL_SWITCH",
        ]:
            assert hasattr(EventType, name), name


class TestMessageBusAuthorisation:
    """ADR-001 enforced at the transport, not by convention."""

    def test_owner_may_publish(self) -> None:
        bus = MessageBus()
        bus.register_publisher(EventType.ORDER_SUBMITTED, "execution_engine")
        event = Event.create(
            EventType.ORDER_SUBMITTED, timestamp=T0, source="x", correlation_id="c"
        )
        bus.publish(event, publisher="execution_engine")
        assert bus.published_count == 1

    def test_non_owner_is_refused(self) -> None:
        bus = MessageBus()
        bus.register_publisher(EventType.ORDER_SUBMITTED, "execution_engine")
        event = Event.create(
            EventType.ORDER_SUBMITTED, timestamp=T0, source="x", correlation_id="c"
        )
        with pytest.raises(PublisherNotAuthorised, match="containment boundary"):
            bus.publish(event, publisher="ai_agent")

    def test_anonymous_publish_to_owned_endpoint_is_refused(self) -> None:
        bus = MessageBus()
        bus.register_publisher(EventType.ORDER_SUBMITTED, "execution_engine")
        with pytest.raises(PublisherNotAuthorised):
            bus.publish(
                Event.create(
                    EventType.ORDER_SUBMITTED, timestamp=T0, source="x", correlation_id="c"
                )
            )

    def test_unowned_endpoints_stay_open(self) -> None:
        bus = MessageBus()
        bus.publish(
            Event.create(EventType.MARKET_DATA, timestamp=T0, source="feed", correlation_id="c")
        )
        assert bus.published_count == 1

    def test_two_owners_cannot_claim_one_endpoint(self) -> None:
        bus = MessageBus()
        bus.register_publisher(EventType.ORDER_SUBMITTED, "a")
        bus.register_publisher(EventType.ORDER_SUBMITTED, "a")  # idempotent
        with pytest.raises(PublisherNotAuthorised, match="already owned"):
            bus.register_publisher(EventType.ORDER_SUBMITTED, "b")

    def test_handler_exception_does_not_break_the_bus(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        bus = MessageBus()
        delivered: list[str] = []

        def broken(_: Event) -> None:
            raise RuntimeError("analytics bug")

        bus.subscribe(EventType.SYSTEM_WARNING, broken)
        bus.subscribe(EventType.SYSTEM_WARNING, lambda e: delivered.append(e.source))
        with caplog.at_level(logging.ERROR):
            bus.publish(
                Event.create(
                    EventType.SYSTEM_WARNING, timestamp=T0, source="s", correlation_id="c"
                )
            )
        assert delivered == ["s"]  # the healthy handler still ran
        assert bus.dispatch_error_count == 1


class TestEventStore:
    def test_captures_state_affecting_events_only(self) -> None:
        store = InMemoryEventStore()
        bus = MessageBus(store)
        bus.publish(
            Event.create(EventType.MARKET_DATA, timestamp=T0, source="f", correlation_id="c")
        )
        bus.publish(
            Event.create(EventType.FULL_FILL, timestamp=T0, source="e", correlation_id="c")
        )
        assert len(store) == 1
        assert store.events[0].event_type is EventType.FULL_FILL

    def test_duplicate_append_is_idempotent(self) -> None:
        store = InMemoryEventStore()
        event = Event.create(
            EventType.FULL_FILL, timestamp=T0, source="e", correlation_id="c",
            dedup_key="trade-1",
        )
        assert store.append(event) is True
        assert store.append(event) is False
        assert len(store) == 1
        assert store.duplicate_count == 1

    def test_capture_precedes_dispatch_so_a_failing_handler_cannot_erase_history(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = InMemoryEventStore()
        bus = MessageBus(store)
        bus.subscribe(EventType.FULL_FILL, lambda e: (_ for _ in ()).throw(RuntimeError()))
        with caplog.at_level(logging.ERROR):
            bus.publish(
                Event.create(EventType.FULL_FILL, timestamp=T0, source="e", correlation_id="c")
            )
        assert len(store) == 1

    def test_replay_filters(self) -> None:
        store = InMemoryEventStore()
        store.append(
            Event.create(EventType.FULL_FILL, timestamp=T0, source="e", correlation_id="a")
        )
        store.append(
            Event.create(
                EventType.ORDER_REJECTED, timestamp=UnixNanos(int(T0) + HOUR),
                source="e", correlation_id="b",
            )
        )
        assert len(list(store.replay(correlation_id="a"))) == 1
        assert len(list(store.replay(event_types=frozenset({EventType.ORDER_REJECTED})))) == 1
        assert len(list(store.replay(since_ns=int(T0) + 1))) == 1


class TestTestClock:
    def test_time_does_not_advance_on_its_own(self) -> None:
        clock = TestClock(T0)
        assert clock.timestamp_ns() == T0
        assert clock.timestamp_ns() == T0

    def test_timers_fire_in_deterministic_order(self) -> None:
        def run() -> list[str]:
            clock = TestClock(T0)
            clock.set_timer("hourly", HOUR)
            clock.set_alert("once", int(T0) + 90 * MINUTE)
            clock.set_timer("half-hourly", 30 * MINUTE)
            return [e.name for e in clock.advance_by(2 * HOUR)]

        first = run()
        assert first == run()  # same inputs, same firing order
        # Ties at the same timestamp break by registration sequence, so the order
        # is total: at t+60m the hourly timer (registered first) precedes the
        # re-armed half-hourly.
        assert first == [
            "half-hourly", "hourly", "half-hourly", "once", "half-hourly",
            "hourly", "half-hourly",
        ]

    def test_alerts_fire_once(self) -> None:
        clock = TestClock(T0)
        clock.set_alert("once", int(T0) + MINUTE)
        assert len(clock.advance_by(HOUR)) == 1
        assert len(clock.advance_by(HOUR)) == 0

    def test_cancelled_timers_do_not_fire(self) -> None:
        clock = TestClock(T0)
        clock.set_timer("t", MINUTE)
        clock.cancel_timer("t")
        assert clock.advance_by(HOUR) == []

    def test_re_registering_a_name_replaces_it(self) -> None:
        clock = TestClock(T0)
        clock.set_timer("t", MINUTE)
        clock.set_timer("t", HOUR)
        assert len(clock.advance_by(2 * HOUR)) == 2  # hourly, not minutely

    def test_cannot_rewind(self) -> None:
        clock = TestClock(T0)
        clock.advance_by(HOUR)
        with pytest.raises(ValueError, match="rewind"):
            clock.advance_to(T0)

    def test_callbacks_receive_the_fired_event(self) -> None:
        clock = TestClock(T0)
        seen: list[int] = []
        clock.set_timer("t", HOUR, lambda e: seen.append(int(e.ts)))
        clock.advance_by(2 * HOUR)
        assert seen == [int(T0) + HOUR, int(T0) + 2 * HOUR]


class TestLiveClock:
    def test_offset_is_applied(self) -> None:
        clock = LiveClock()
        base = int(clock.timestamp_ns())
        clock.set_offset_ns(10 * 60 * 1_000_000_000)
        assert int(clock.timestamp_ns()) > base


class TestCacheProjection:
    def test_forming_bar_replaces_rather_than_appends(self, btc_id: InstrumentId) -> None:
        cache = Cache()
        cache.update_bar(make_candle(btc_id, T0, v="1", is_closed=False))
        cache.update_bar(make_candle(btc_id, T0, v="5", is_closed=False))
        bars = cache.bars(btc_id, "1h", closed_only=False)
        assert len(bars) == 1
        assert bars[0].volume == Quantity("5", 4)

    def test_forming_bars_excluded_by_default(self, btc_id: InstrumentId) -> None:
        cache = Cache()
        cache.update_bar(make_candle(btc_id, T0, is_closed=True))
        cache.update_bar(make_candle(btc_id, UnixNanos(int(T0) + HOUR), is_closed=False))
        assert len(cache.bars(btc_id, "1h")) == 1
        assert len(cache.bars(btc_id, "1h", closed_only=False)) == 2

    def test_out_of_order_book_is_ignored(self, btc_id: InstrumentId, book) -> None:
        cache = Cache()
        newer = book.model_copy(
            update={"ts_event": UnixNanos(int(T0) + HOUR), "ts_init": UnixNanos(int(T0) + HOUR)}
        )
        cache.update_book(newer)
        cache.update_book(book)  # stale arrival
        assert cache.book(btc_id).ts_event == newer.ts_event

    def test_snapshot_excludes_data_after_as_of(self, btc_id: InstrumentId) -> None:
        cache = Cache()
        cache.update_tick(
            Tick(
                instrument_id=btc_id,
                ts_event=UnixNanos(int(T0) + HOUR),
                ts_init=UnixNanos(int(T0) + HOUR),
                price=Price("50000", 2),
                size=Quantity("1", 4),
            )
        )
        assert cache.snapshot(btc_id, T0).last_price is None

    def test_snapshot_marks_stale_beyond_deadline(self, btc_id: InstrumentId) -> None:
        cache = Cache(staleness_deadline_ns=MINUTE)
        cache.update_bar(make_candle(btc_id, T0))
        fresh = cache.snapshot(btc_id, UnixNanos(int(T0) + HOUR))
        assert fresh.quality is DataQuality.STALE
        assert not fresh.is_tradeable

    def test_snapshot_with_no_data_is_suspect(self, btc_id: InstrumentId) -> None:
        assert Cache().snapshot(btc_id, T0).quality is DataQuality.SUSPECT

    def test_duplicate_fill_is_rejected(self, btc_id: InstrumentId) -> None:
        from core.domain import ClientOrderId, Fill, OrderSide, TradeId

        cache = Cache()
        fill = Fill(
            trade_id=TradeId("t-1"),
            client_order_id=ClientOrderId("c-1"),
            instrument_id=btc_id,
            side=OrderSide.BUY,
            quantity=Quantity("1", 4),
            price=Price("50000", 2),
            ts_event=T0,
        )
        assert cache.add_fill(fill) is True
        assert cache.add_fill(fill) is False
        assert len(cache.fills(ClientOrderId("c-1"))) == 1

    def test_point_in_time_universe(self, btc: object) -> None:
        cache = Cache()
        cache.add_instrument(btc)  # type: ignore[arg-type]
        assert len(cache.universe_at(T0)) == 1
        assert len(cache.universe_at(UnixNanos.from_iso("2019-01-01T00:00:00+00:00"))) == 0

    def test_portfolio_tracks_peak_equity(self) -> None:
        cache = Cache()
        cache.set_cash(Decimal(100_000))
        assert cache.portfolio(T0).peak_equity == Decimal(100_000)
        cache.adjust_cash(Decimal(-20_000))
        pf = cache.portfolio(UnixNanos(int(T0) + HOUR))
        assert pf.equity == Decimal(80_000)
        assert pf.drawdown == Decimal("0.2")
