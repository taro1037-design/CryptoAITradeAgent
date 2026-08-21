"""Data engine: capabilities, throttling, catalog bitemporality, book sync, ingestion."""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

from core.clock import TestClock
from core.domain import (
    BookLevel,
    DataQuality,
    InstrumentId,
    OrderBook,
    Price,
    Quantity,
    UnixNanos,
    VenueErrorClass,
)
from core.events import EventType, InMemoryEventStore, MessageBus
from core.state import Cache
from data.market.ccxt_adapter import classify_ccxt_error, timeframe_to_ns
from data.market.ingestion import IngestionService
from data.market.interfaces import SentimentScore, VenueCapabilities, VenueError
from data.market.throttle import RateLimiter
from data.news.providers import InMemoryNewsProvider
from data.orderbook.maintainer import BookDelta, BookMaintainer, BookState
from data.sentiment.providers import LexiconSentimentProvider, score_text
from data.storage.catalog import DataCatalog, synthesize_candles
from tests.conftest import DAY, HOUR, MINUTE, T0


class TestVenueCapabilities:
    def test_unknown_method_is_not_supported(self) -> None:
        caps = VenueCapabilities("binance", supports={"fetchOHLCV": True})
        assert caps.has("fetchOHLCV")
        assert not caps.has("fetchFundingRate")

    def test_require_raises_a_deterministic_refusal(self) -> None:
        caps = VenueCapabilities("binance", supports={})
        with pytest.raises(VenueError) as excinfo:
            caps.require("editOrder")
        assert excinfo.value.is_deterministic

    def test_volume_currency_must_be_declared_correctly(self) -> None:
        # Getting this wrong silently corrupts every volume-derived signal, which is
        # why it is validated rather than assumed.
        with pytest.raises(ValueError, match=r"base.*quote"):
            VenueCapabilities("x", ohlcv_volume_currency="lots")

    def test_defaults_are_conservative(self) -> None:
        # Assuming partial candles and no atomic amend is safe if wrong; the
        # opposite assumptions are silently incorrect.
        caps = VenueCapabilities("x")
        assert caps.ohlcv_partial_candle is True
        assert caps.supports_atomic_amend is False


class TestErrorClassification:
    """ADR-006: classification, not call site, decides retry safety."""

    def test_network_errors_are_unknown_outcome(self) -> None:
        import ccxt

        for exc in (
            ccxt.NetworkError("x"),
            ccxt.RequestTimeout("x"),
            ccxt.ExchangeNotAvailable("x"),
            ccxt.RateLimitExceeded("x"),
        ):
            assert classify_ccxt_error(exc) is VenueErrorClass.UNKNOWN_OUTCOME

    def test_venue_refusals_are_deterministic(self) -> None:
        import ccxt

        for exc in (
            ccxt.InsufficientFunds("x"),
            ccxt.InvalidOrder("x"),
            ccxt.BadSymbol("x"),
            ccxt.AuthenticationError("x"),
        ):
            assert classify_ccxt_error(exc) is VenueErrorClass.DETERMINISTIC_REFUSAL

    def test_unrecognised_errors_default_to_unknown_outcome(self) -> None:
        # The safe direction: treating an unknown outcome as a refusal would drop a
        # real order, while the reverse merely triggers a reconciliation query.
        assert classify_ccxt_error(RuntimeError("?")) is VenueErrorClass.UNKNOWN_OUTCOME


class TestTimeframeParsing:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [("1m", MINUTE), ("5m", 5 * MINUTE), ("1h", HOUR), ("4h", 4 * HOUR), ("1d", DAY)],
    )
    def test_parses(self, text: str, expected: int) -> None:
        assert timeframe_to_ns(text) == expected

    @pytest.mark.parametrize("bad", ["", "h", "1y", "abc", "m1"])
    def test_rejects_garbage(self, bad: str) -> None:
        with pytest.raises(ValueError, match="timeframe"):
            timeframe_to_ns(bad)


class TestRateLimiter:
    def test_blocks_past_the_limit(self) -> None:
        clock = TestClock(T0)
        limiter = RateLimiter(limit_per_minute=3, clock=clock)
        assert all(limiter.try_acquire() for _ in range(3))
        assert not limiter.try_acquire()

    def test_window_expiry_restores_budget(self) -> None:
        clock = TestClock(T0)
        limiter = RateLimiter(limit_per_minute=2, clock=clock)
        limiter.try_acquire()
        limiter.try_acquire()
        assert not limiter.try_acquire()
        clock.advance_by(61 * 1_000_000_000)
        assert limiter.try_acquire()

    def test_weighted_cost(self) -> None:
        # Venues price endpoints differently; a book fetch is not a ticker fetch.
        clock = TestClock(T0)
        limiter = RateLimiter(limit_per_minute=10, clock=clock)
        assert limiter.try_acquire(cost=8)
        assert not limiter.try_acquire(cost=5)
        assert limiter.try_acquire(cost=2)

    def test_wait_time_is_precise_not_blind_backoff(self) -> None:
        clock = TestClock(T0)
        limiter = RateLimiter(limit_per_minute=1, clock=clock)
        limiter.try_acquire()
        assert limiter.wait_ns() == 60 * 1_000_000_000
        clock.advance_by(30 * 1_000_000_000)
        assert limiter.wait_ns() == 30 * 1_000_000_000

    async def test_acquire_eventually_succeeds(self) -> None:
        clock = TestClock(T0)
        limiter = RateLimiter(limit_per_minute=100, clock=clock)
        await asyncio.wait_for(limiter.acquire(), timeout=1.0)
        assert limiter.consumed == 1


class TestCatalogBitemporality:
    def test_known_at_excludes_late_arriving_data(self, btc_id: InstrumentId) -> None:
        # A revision that arrived on Tuesday is not available to a decision made on
        # Monday, even though it describes Monday.
        catalog = DataCatalog()
        bars = synthesize_candles(btc_id, start=T0, count=10, interval_ns=HOUR)
        late = bars[-1].model_copy(update={"ts_init": UnixNanos(int(T0) + 100 * HOUR)})
        catalog.write_candles([*bars[:-1], late])

        all_bars = catalog.load_candles(btc_id, "1h")
        as_known = catalog.load_candles(
            btc_id, "1h", known_at=UnixNanos(int(T0) + 11 * HOUR)
        )
        assert len(all_bars) == 10
        assert len(as_known) == 9

    def test_end_filter_excludes_bars_closing_after_the_window(
        self, btc_id: InstrumentId
    ) -> None:
        catalog = DataCatalog()
        catalog.write_candles(synthesize_candles(btc_id, start=T0, count=10, interval_ns=HOUR))
        end = UnixNanos(int(T0) + 5 * HOUR)
        loaded = catalog.load_candles(btc_id, "1h", end=end)
        assert all(int(c.ts_close) <= int(end) for c in loaded)
        assert len(loaded) == 5

    def test_forming_bars_are_never_stored(self, btc_id: InstrumentId) -> None:
        catalog = DataCatalog()
        bars = synthesize_candles(btc_id, start=T0, count=3, interval_ns=HOUR)
        forming = bars[-1].model_copy(update={"is_closed": False})
        assert catalog.write_candles([*bars[:-1], forming]) == 2

    def test_duplicate_writes_are_idempotent(self, btc_id: InstrumentId) -> None:
        catalog = DataCatalog()
        bars = synthesize_candles(btc_id, start=T0, count=5, interval_ns=HOUR)
        assert catalog.write_candles(bars) == 5
        assert catalog.write_candles(bars) == 0
        assert catalog.duplicate_count == 5

    def test_vintage_hash_changes_with_content(self, btc_id: InstrumentId) -> None:
        a = DataCatalog()
        a.write_candles(synthesize_candles(btc_id, start=T0, count=5, interval_ns=HOUR))
        b = DataCatalog()
        b.write_candles(synthesize_candles(btc_id, start=T0, count=6, interval_ns=HOUR))
        assert a.vintage_hash != b.vintage_hash

    def test_vintage_hash_is_stable_for_identical_content(self, btc_id: InstrumentId) -> None:
        a, b = DataCatalog(), DataCatalog()
        bars = synthesize_candles(btc_id, start=T0, count=5, interval_ns=HOUR, seed=1)
        a.write_candles(bars)
        b.write_candles(synthesize_candles(btc_id, start=T0, count=5, interval_ns=HOUR, seed=1))
        assert a.vintage_hash == b.vintage_hash

    def test_quality_report_measures_gaps(self, btc_id: InstrumentId) -> None:
        catalog = DataCatalog()
        catalog.write_candles(synthesize_candles(btc_id, start=T0, count=10, interval_ns=HOUR))
        catalog.write_candles(
            synthesize_candles(
                btc_id, start=UnixNanos(int(T0) + 20 * HOUR), count=5, interval_ns=HOUR
            )
        )
        report = catalog.quality_report(btc_id, "1h", expected_interval_ns=HOUR)
        assert report.gap_count == 1
        assert report.completeness < 1.0
        assert not report.is_clean

    def test_roundtrip_through_disk(self, btc_id: InstrumentId, tmp_path) -> None:
        catalog = DataCatalog(tmp_path / "catalog")
        catalog.write_candles(synthesize_candles(btc_id, start=T0, count=20, interval_ns=HOUR))
        original = catalog.vintage_hash
        assert catalog.persist() == 20

        reloaded = DataCatalog(tmp_path / "catalog")
        assert reloaded.load_from_disk() == 20
        assert reloaded.vintage_hash == original

    def test_synthesis_is_deterministic_by_seed(self, btc_id: InstrumentId) -> None:
        a = synthesize_candles(btc_id, start=T0, count=50, interval_ns=HOUR, seed=7)
        b = synthesize_candles(btc_id, start=T0, count=50, interval_ns=HOUR, seed=7)
        c = synthesize_candles(btc_id, start=T0, count=50, interval_ns=HOUR, seed=8)
        assert [str(x.close) for x in a] == [str(x.close) for x in b]
        assert [str(x.close) for x in a] != [str(x.close) for x in c]


class TestBookMaintainer:
    def _snapshot(self, btc_id: InstrumentId, sequence: int) -> OrderBook:
        return OrderBook(
            instrument_id=btc_id,
            ts_event=T0,
            ts_init=T0,
            sequence=sequence,
            bids=(BookLevel(price=Price("99", 2), size=Quantity("3", 4)),),
            asks=(BookLevel(price=Price("101", 2), size=Quantity("3", 4)),),
        )

    def test_deltas_before_the_snapshot_are_buffered_and_filtered(
        self, btc_id: InstrumentId
    ) -> None:
        m = BookMaintainer(instrument_id=btc_id)
        m.apply_delta(BookDelta(btc_id, T0, 5, bids=((Decimal(98), Decimal(1)),)))
        m.apply_delta(BookDelta(btc_id, T0, 6, asks=((Decimal(102), Decimal(1)),)))
        m.apply_snapshot(self._snapshot(btc_id, sequence=5))
        # seq 5 is already in the snapshot; seq 6 is not.
        assert m.last_sequence == 6
        assert m.state is BookState.SYNCED
        assert len(m.build().asks) == 2

    def test_duplicate_delta_is_an_idempotent_noop(self, btc_id: InstrumentId) -> None:
        m = BookMaintainer(instrument_id=btc_id)
        m.apply_snapshot(self._snapshot(btc_id, sequence=1))
        assert m.apply_delta(BookDelta(btc_id, T0, 2)) is True
        assert m.apply_delta(BookDelta(btc_id, T0, 2)) is False
        assert m.duplicate_count == 1
        assert m.state is BookState.SYNCED

    def test_sequence_gap_forces_resync_rather_than_a_patch(
        self, btc_id: InstrumentId
    ) -> None:
        m = BookMaintainer(instrument_id=btc_id)
        m.apply_snapshot(self._snapshot(btc_id, sequence=1))
        assert m.apply_delta(BookDelta(btc_id, T0, 5)) is False
        assert m.state is BookState.GAPPED
        assert m.needs_resync
        assert m.gap_count == 1

    def test_gapped_book_is_emitted_flagged_not_withheld(self, btc_id: InstrumentId) -> None:
        # The consumer needs to know the book exists and is untrustworthy, not
        # merely that no book arrived.
        m = BookMaintainer(instrument_id=btc_id)
        m.apply_snapshot(self._snapshot(btc_id, sequence=1))
        m.apply_delta(BookDelta(btc_id, T0, 9))
        assert m.build().quality is DataQuality.SUSPECT

    def test_zero_size_delta_deletes_the_level(self, btc_id: InstrumentId) -> None:
        m = BookMaintainer(instrument_id=btc_id)
        m.apply_snapshot(self._snapshot(btc_id, sequence=1))
        m.apply_delta(BookDelta(btc_id, T0, 2, bids=((Decimal(99), Decimal(0)),)))
        assert m.build().bids == ()

    def test_resync_clears_state(self, btc_id: InstrumentId) -> None:
        m = BookMaintainer(instrument_id=btc_id)
        m.apply_snapshot(self._snapshot(btc_id, sequence=1))
        m.apply_delta(BookDelta(btc_id, T0, 9))
        m.mark_resynced()
        assert m.state is BookState.AWAITING_SNAPSHOT
        assert m.last_sequence is None
        assert m.resync_count == 1


class TestIngestion:
    def _service(self, cache: Cache, clock: TestClock, store: InMemoryEventStore):
        return IngestionService(
            cache, clock, MessageBus(store), expected_intervals_ns={"1h": HOUR}
        )

    def test_rejects_bars_that_close_in_the_future(self, btc_id: InstrumentId) -> None:
        clock = TestClock(T0)
        service = self._service(Cache(), clock, InMemoryEventStore())
        bars = synthesize_candles(
            btc_id, start=UnixNanos(int(T0) + HOUR), count=3, interval_ns=HOUR
        )
        assert service.ingest_candles(bars) == 0
        assert service.stats.rejected_future == 3
        assert service.stats.quarantine  # retained for forensics, not discarded

    def test_replaying_the_same_bars_is_idempotent(self, btc_id: InstrumentId) -> None:
        clock = TestClock(UnixNanos(int(T0) + 100 * HOUR))
        service = self._service(Cache(), clock, InMemoryEventStore())
        bars = synthesize_candles(btc_id, start=T0, count=20, interval_ns=HOUR)
        assert service.ingest_candles(bars) == 20
        assert service.ingest_candles(bars) == 0

    def test_gap_emits_an_event(self, btc_id: InstrumentId) -> None:
        clock = TestClock(UnixNanos(int(T0) + 100 * HOUR))
        store = InMemoryEventStore()
        service = self._service(Cache(), clock, store)
        service.ingest_candles(synthesize_candles(btc_id, start=T0, count=5, interval_ns=HOUR))
        service.ingest_candles(
            synthesize_candles(
                btc_id, start=UnixNanos(int(T0) + 30 * HOUR), count=3, interval_ns=HOUR
            )
        )
        gaps = [e for e in store.events if e.event_type is EventType.DATA_GAP]
        assert len(gaps) == 1
        assert gaps[0].payload["missing_bars"] == 25

    def test_out_of_order_bar_does_not_rewind_the_cache(self, btc_id: InstrumentId) -> None:
        clock = TestClock(UnixNanos(int(T0) + 100 * HOUR))
        cache = Cache()
        service = self._service(cache, clock, InMemoryEventStore())
        bars = synthesize_candles(btc_id, start=T0, count=10, interval_ns=HOUR)
        service.ingest_candles(bars)
        assert service.ingest_candles([bars[2]]) == 0
        assert cache.latest_bar(btc_id, "1h").ts_event == bars[-1].ts_event

    def test_partial_bars_are_dropped(self, btc_id: InstrumentId) -> None:
        clock = TestClock(UnixNanos(int(T0) + 100 * HOUR))
        service = self._service(Cache(), clock, InMemoryEventStore())
        bars = [
            c.model_copy(update={"is_closed": False})
            for c in synthesize_candles(btc_id, start=T0, count=3, interval_ns=HOUR)
        ]
        assert service.ingest_candles(bars) == 0
        assert service.stats.partial_bars_dropped == 3

    def test_staleness_check_emits_and_reports(self, btc_id: InstrumentId) -> None:
        clock = TestClock(UnixNanos(int(T0) + 10 * HOUR))
        cache = Cache(staleness_deadline_ns=HOUR)
        store = InMemoryEventStore()
        service = IngestionService(cache, clock, MessageBus(store))
        cache.update_bar(synthesize_candles(btc_id, start=T0, count=1, interval_ns=HOUR)[0])
        assert service.check_staleness([btc_id], "1h", HOUR) == [btc_id]
        assert any(e.event_type is EventType.DATA_STALE for e in store.events)

    def test_clock_drift_is_measured(self, btc_id: InstrumentId) -> None:
        clock = TestClock(T0)
        service = IngestionService(Cache(), clock)
        assert service.record_clock_drift(int(T0) - 5_000_000_000) == 5_000_000_000


class TestNewsAndSentiment:
    def test_ingestion_lag_gates_availability(self, btc_id: InstrumentId) -> None:
        provider = InMemoryNewsProvider()
        item = provider.add_headline(
            headline="BTC surges", ts_published=T0, instrument_ids=[btc_id],
            ingestion_lag_ns=HOUR,
        )
        assert int(item.ts_available) == int(T0) + HOUR
        assert provider.as_of([btc_id], T0) == ()
        assert len(provider.as_of([btc_id], UnixNanos(int(T0) + HOUR))) == 1

    @pytest.mark.parametrize(
        ("text", "sign"),
        [
            ("BTC surges on record inflows", 1),
            ("Exchange hacked, mass liquidations", -1),
            ("The meeting is on Tuesday", 0),
            ("Analysts say this is not bullish", -1),
        ],
    )
    def test_lexicon_polarity(self, text: str, sign: int) -> None:
        score = score_text(text)
        assert (score > 0) - (score < 0) == sign

    async def test_sentiment_respects_point_in_time(self, btc_id: InstrumentId) -> None:
        news = InMemoryNewsProvider()
        news.add_headline(
            headline="BTC surges", ts_published=T0, instrument_ids=[btc_id],
            ingestion_lag_ns=2 * HOUR,
        )
        provider = LexiconSentimentProvider(news)
        assert await provider.fetch_sentiment([btc_id], as_of=T0) == ()
        later = await provider.fetch_sentiment([btc_id], as_of=UnixNanos(int(T0) + 2 * HOUR))
        assert len(later) == 1
        assert later[0].score > 0

    async def test_syndicated_duplicates_are_collapsed(self, btc_id: InstrumentId) -> None:
        # One wire story republished by forty outlets is one signal, not forty.
        news = InMemoryNewsProvider()
        for source in ("wire", "outlet-a", "outlet-b"):
            news.add_headline(
                headline="BTC surges on approval", ts_published=T0,
                instrument_ids=[btc_id], source=source,
            )
        provider = LexiconSentimentProvider(news)
        scores = await provider.fetch_sentiment([btc_id], as_of=UnixNanos(int(T0) + HOUR))
        assert scores[0].sample_size == 1

    def test_sentiment_score_validates_bounds(self, btc_id: InstrumentId) -> None:
        with pytest.raises(ValueError, match=r"\[-1, 1\]"):
            SentimentScore(
                instrument_id=btc_id, score=2.0, ts_event=T0, ts_available=T0,
                scorer_version="v1",
            )

    def test_sentiment_score_rejects_backwards_availability(
        self, btc_id: InstrumentId
    ) -> None:
        with pytest.raises(ValueError, match="precedes"):
            SentimentScore(
                instrument_id=btc_id, score=0.0, ts_event=UnixNanos(int(T0) + HOUR),
                ts_available=T0, scorer_version="v1",
            )
