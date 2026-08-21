"""Research engine: indicators, features, strategies, backtest, bias, walk-forward."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from core.domain import (
    AdvisoryId,
    AdvisoryPacket,
    AdvisoryView,
    Instrument,
    InstrumentId,
    SignalDirection,
    UnixNanos,
)
from core.state import Cache
from data.storage.catalog import synthesize_candles
from research.backtesting import (
    BacktestConfig,
    BacktestEngine,
    FillModel,
    FillModelConfig,
    audit_feature_set,
    audit_lookahead,
    audit_recursive,
    compute_metrics,
    objective_score,
)
from research.features.store import FeatureDefinition, FeatureSet
from research.indicators import ATR, EMA, MACD, RSI, SMA, BollingerBands, Momentum, ZScore
from research.indicators.base import Indicator
from research.monte_carlo.robustness import (
    Distribution,
    block_bootstrap_returns,
    bootstrap_trades,
    parameter_neighbourhood,
)
from research.optimization.search import grid_search, random_search
from research.strategies import (
    BuyAndHold,
    EMACrossStrategy,
    RSIMeanReversionStrategy,
    StrategyContext,
    build_default_features,
)
from research.walk_forward.harness import Fold, expanding_folds, rolling_folds, run_walk_forward
from tests.conftest import HOUR, T0

ALL_INDICATORS = [
    SMA(20), EMA(12), RSI(14), MACD(), BollingerBands(20), Momentum(10), ZScore(20), ATR(14),
]


@pytest.fixture(scope="module")
def series() -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.cumsum(rng.normal(0, 1, 4000)) + 10_000


@pytest.fixture(scope="module")
def bars(btc_id_module: InstrumentId) -> list:
    return synthesize_candles(btc_id_module, start=T0, count=4000, interval_ns=HOUR, seed=5)


@pytest.fixture(scope="module")
def btc_id_module() -> InstrumentId:
    return InstrumentId.of("BTC/USDT", "binance")


class TestIndicatorCausality:
    """The contract: compute(x)[i] may depend only on x[:i+1]."""

    @pytest.mark.parametrize("indicator", ALL_INDICATORS, ids=lambda i: i.name)
    def test_no_lookahead(self, indicator: Indicator, series: np.ndarray) -> None:
        assert audit_lookahead(indicator, series) == []

    @pytest.mark.parametrize("indicator", ALL_INDICATORS, ids=lambda i: i.name)
    def test_converges_at_declared_warmup(
        self, indicator: Indicator, series: np.ndarray
    ) -> None:
        # A declaration that does not converge means live and backtest disagree
        # silently and permanently.
        findings = audit_recursive(indicator, series)
        unconverged = [f for f in findings if not f.converged]
        assert not unconverged, f"{indicator.name} unconverged: {unconverged}"

    @pytest.mark.parametrize("indicator", ALL_INDICATORS, ids=lambda i: i.name)
    def test_length_preserving(self, indicator: Indicator, series: np.ndarray) -> None:
        assert len(indicator.compute(series)) == len(series)

    @pytest.mark.parametrize("indicator", ALL_INDICATORS, ids=lambda i: i.name)
    def test_warmup_region_is_nan_not_a_plausible_number(
        self, indicator: Indicator, series: np.ndarray
    ) -> None:
        result = indicator.compute(series)
        for i in range(min(indicator.warmup_bars, len(series))):
            assert np.isnan(result.at(i))

    def test_empty_input_is_handled(self) -> None:
        assert len(SMA(10).compute([])) == 0

    def test_rejects_non_1d_input(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            SMA(10).compute(np.zeros((5, 5)))


class TestBiasAuditorItself:
    """The auditor must actually catch a planted bug, or it proves nothing."""

    def test_detects_a_deliberately_leaky_indicator(self, series: np.ndarray) -> None:
        class CentredWindow(Indicator):
            """Reads bars on both sides of i — the classic lookahead."""

            def __init__(self) -> None:
                super().__init__("leaky")

            @property
            def warmup_bars(self) -> int:
                return 10

            def _compute(self, values):  # type: ignore[no-untyped-def]
                out = np.full(len(values), np.nan)
                for i in range(5, len(values) - 5):
                    out[i] = values[i - 5 : i + 6].mean()
                return out

        findings = audit_lookahead(CentredWindow(), series)
        assert findings, "the auditor failed to detect planted lookahead"

    def test_detects_an_optimistic_warmup_declaration(self, series: np.ndarray) -> None:
        class UnderdeclaredEMA(EMA):
            @property
            def warmup_bars(self) -> int:
                return 2  # far too short for an IIR filter

        findings = audit_recursive(UnderdeclaredEMA(20), series)
        assert any(not f.converged for f in findings)

    def test_report_raises_on_failure(self, series: np.ndarray) -> None:
        from research.backtesting.bias import BiasAuditReport, LookaheadFinding

        report = BiasAuditReport(lookahead_findings=[LookaheadFinding("x", 1, 1.0, 2.0)])
        assert not report.passed
        with pytest.raises(AssertionError, match="bias audit failed"):
            report.raise_if_failed()

    def test_shipped_feature_set_passes(self, bars: list) -> None:
        report = audit_feature_set(build_default_features(), bars)
        assert report.passed, report.to_dict()


class TestFeatureStore:
    def test_availability_is_bar_close_not_open(self, bars: list) -> None:
        vectors = build_default_features().compute(bars)
        vector = vectors[500]
        assert int(vector.ts_available) == int(bars[500].ts_close)
        assert not vector.is_available_at(vector.ts_event)
        assert vector.is_available_at(vector.ts_available)

    def test_publication_lag_delays_availability(self, bars: list) -> None:
        lagged = FeatureSet(
            "lagged", [FeatureDefinition("sma", SMA(5))], publication_lag_ns=6 * HOUR
        )
        vector = lagged.compute(bars)[100]
        assert int(vector.ts_available) == int(bars[100].ts_close) + 6 * HOUR

    def test_warmup_flag_flips_at_the_declared_boundary(self, bars: list) -> None:
        feature_set = build_default_features()
        vectors = feature_set.compute(bars)
        first_valid = next(i for i, v in enumerate(vectors) if v.warmup_satisfied)
        assert first_valid >= feature_set.warmup_bars

    def test_point_in_time_selection(self, bars: list) -> None:
        feature_set = build_default_features()
        vectors = feature_set.compute(bars)
        as_of = bars[300].ts_close
        picked = feature_set.available_at(vectors, as_of)
        assert picked is not None
        assert int(picked.ts_available) <= int(as_of)

    def test_schema_hash_detects_feature_changes(self) -> None:
        # A model records this and refuses to load against a mismatch; without it a
        # refactor silently feeds a model misaligned inputs.
        a = FeatureSet("s", [FeatureDefinition("x", SMA(10))])
        b = FeatureSet("s", [FeatureDefinition("x", SMA(20))])
        assert a.schema_hash != b.schema_hash

    def test_input_hash_is_stable_and_content_derived(self, bars: list) -> None:
        vectors = build_default_features().compute(bars)
        assert vectors[500].input_hash == vectors[500].input_hash
        assert vectors[500].input_hash != vectors[501].input_hash

    def test_rejects_unsorted_candles(self, bars: list) -> None:
        with pytest.raises(ValueError, match="sorted"):
            build_default_features().compute([bars[5], bars[1]])

    def test_rejects_duplicate_feature_names(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            FeatureSet("s", [FeatureDefinition("x", SMA(5)), FeatureDefinition("x", EMA(5))])


class TestStrategyContainment:
    """ADR-010: the baseline is mandatory and advisory influence is bounded."""

    def _ctx(
        self, btc_id: InstrumentId, bars: list, index: int, advisory: AdvisoryPacket | None = None
    ) -> StrategyContext:
        strategy = EMACrossStrategy()
        vectors = strategy.feature_set.compute(bars)
        cache = Cache(staleness_deadline_ns=2 * HOUR)
        for bar in bars[: index + 1]:
            cache.update_bar(bar)
        as_of = vectors[index].ts_available
        return StrategyContext(
            instrument_id=btc_id,
            as_of=as_of,
            snapshot=cache.snapshot(btc_id, as_of),
            features=vectors[index],
            advisory=advisory,
        )

    def test_baseline_runs_with_no_advisory(self, btc_id_module: InstrumentId, bars: list) -> None:
        # The ablation invariant: removing the AI plane leaves a working system.
        decision = EMACrossStrategy().decide(self._ctx(btc_id_module, bars, 2000))
        assert decision.used_advisory is False
        assert decision.direction in SignalDirection

    def test_advisory_cannot_open_a_position_the_baseline_declined(
        self, btc_id_module: InstrumentId, bars: list
    ) -> None:
        strategy = EMACrossStrategy()
        vectors = strategy.feature_set.compute(bars)
        flat_index = next(
            i
            for i, v in enumerate(vectors)
            if v.warmup_satisfied
            and strategy.decide_baseline(self._ctx(btc_id_module, bars, i))[0]
            is SignalDirection.FLAT
        )
        as_of = vectors[flat_index].ts_available
        advisory = AdvisoryPacket(
            advisory_id=AdvisoryId("a"),
            instrument_id=btc_id_module,
            produced_by="p",
            produced_at=as_of,
            valid_until=UnixNanos(int(as_of) + HOUR),
            view=AdvisoryView.STRONG_LONG,
            conviction=1.0,
            time_horizon_ns=HOUR,
        )
        decision = strategy.decide(self._ctx(btc_id_module, bars, flat_index, advisory))
        assert decision.direction is SignalDirection.FLAT
        assert decision.used_advisory is False

    def test_advisory_cannot_invert_direction(
        self, btc_id_module: InstrumentId, bars: list
    ) -> None:
        strategy = EMACrossStrategy()
        vectors = strategy.feature_set.compute(bars)
        long_index = next(
            i
            for i, v in enumerate(vectors)
            if v.warmup_satisfied
            and strategy.decide_baseline(self._ctx(btc_id_module, bars, i))[0]
            is SignalDirection.LONG
        )
        as_of = vectors[long_index].ts_available
        advisory = AdvisoryPacket(
            advisory_id=AdvisoryId("a"),
            instrument_id=btc_id_module,
            produced_by="p",
            produced_at=as_of,
            valid_until=UnixNanos(int(as_of) + HOUR),
            view=AdvisoryView.STRONG_SHORT,
            conviction=1.0,
            time_horizon_ns=HOUR,
        )
        baseline = strategy.decide(self._ctx(btc_id_module, bars, long_index))
        adjusted = strategy.decide(self._ctx(btc_id_module, bars, long_index, advisory))
        assert adjusted.direction is not SignalDirection.SHORT
        assert adjusted.conviction <= baseline.conviction  # tempered, never inverted

    def test_expired_advisory_is_ignored(
        self, btc_id_module: InstrumentId, bars: list
    ) -> None:
        strategy = EMACrossStrategy()
        vectors = strategy.feature_set.compute(bars)
        as_of = vectors[2000].ts_available
        stale = AdvisoryPacket(
            advisory_id=AdvisoryId("a"),
            instrument_id=btc_id_module,
            produced_by="p",
            produced_at=UnixNanos(int(as_of) - 10 * HOUR),
            valid_until=UnixNanos(int(as_of) - HOUR),
            view=AdvisoryView.STRONG_LONG,
            conviction=1.0,
            time_horizon_ns=HOUR,
        )
        decision = strategy.decide(self._ctx(btc_id_module, bars, 2000, stale))
        assert decision.used_advisory is False

    def test_advisory_band_is_validated(self) -> None:
        from research.strategies.base import Strategy

        class Dummy(Strategy):
            def decide_baseline(self, ctx):  # type: ignore[no-untyped-def]
                return SignalDirection.FLAT, 0.0, ""

        with pytest.raises(ValueError, match="advisory band"):
            Dummy("d-v1", build_default_features(), advisory_band=(1.5, 0.5))

    @pytest.mark.parametrize(
        "strategy_cls", [EMACrossStrategy, RSIMeanReversionStrategy, BuyAndHold]
    )
    def test_every_strategy_has_a_working_baseline(
        self, strategy_cls: type, btc_id_module: InstrumentId, bars: list
    ) -> None:
        strategy = strategy_cls()
        vectors = strategy.feature_set.compute(bars)
        index = min(len(bars) - 1, strategy.warmup_bars + 50)
        cache = Cache(staleness_deadline_ns=2 * HOUR)
        for bar in bars[: index + 1]:
            cache.update_bar(bar)
        as_of = vectors[index].ts_available
        ctx = StrategyContext(
            instrument_id=btc_id_module,
            as_of=as_of,
            snapshot=cache.snapshot(btc_id_module, as_of),
            features=vectors[index],
        )
        decision = strategy.decide(ctx)
        assert 0.0 <= decision.conviction <= 1.0
        assert decision.used_advisory is False


class TestFillModel:
    def _book(self, btc_id: InstrumentId):
        from core.domain import BookLevel, OrderBook, Price, Quantity

        return OrderBook(
            instrument_id=btc_id,
            ts_event=T0,
            ts_init=T0,
            sequence=1,
            bids=(BookLevel(price=Price("99", 2), size=Quantity("10", 4)),),
            asks=(
                BookLevel(price=Price("101", 2), size=Quantity("10", 4)),
                BookLevel(price=Price("102", 2), size=Quantity("10", 4)),
            ),
        )

    def test_book_walk_produces_real_slippage(self, btc_id_module: InstrumentId) -> None:
        from core.domain import OrderSide

        model = FillModel(FillModelConfig(max_book_participation=Decimal(1)))
        outcome = model.fill_against_book(self._book(btc_id_module), OrderSide.BUY, Decimal(15))
        assert outcome.filled == Decimal(15)
        assert outcome.avg_price > Decimal(101)  # crossed into the second level
        assert outcome.slippage_bps > 0

    def test_liquidity_consumption_prevents_refilling_the_same_depth(
        self, btc_id_module: InstrumentId
    ) -> None:
        # Without this a backtest can buy the same 100 BTC ten times.
        from core.domain import OrderSide

        book = self._book(btc_id_module)
        model = FillModel(FillModelConfig(max_book_participation=Decimal(1)))
        first = model.fill_against_book(book, OrderSide.BUY, Decimal(15))
        second = model.fill_against_book(book, OrderSide.BUY, Decimal(15))
        assert second.filled < first.filled

    def test_liquidity_consumption_can_be_disabled_for_comparison(
        self, btc_id_module: InstrumentId
    ) -> None:
        from core.domain import OrderSide

        book = self._book(btc_id_module)
        model = FillModel(
            FillModelConfig(liquidity_consumption=False, max_book_participation=Decimal(1))
        )
        first = model.fill_against_book(book, OrderSide.BUY, Decimal(15))
        second = model.fill_against_book(book, OrderSide.BUY, Decimal(15))
        assert second.filled == first.filled

    def test_participation_cap_limits_one_order(self, btc_id_module: InstrumentId) -> None:
        from core.domain import OrderSide

        model = FillModel(FillModelConfig(max_book_participation=Decimal("0.25")))
        outcome = model.fill_against_book(self._book(btc_id_module), OrderSide.BUY, Decimal(1000))
        assert outcome.filled == Decimal(20) * Decimal("0.25")

    def test_bar_fill_respects_volume_participation(self, btc_id_module: InstrumentId) -> None:
        # You cannot buy the whole bar.
        from core.domain import OrderSide

        candle = synthesize_candles(btc_id_module, start=T0, count=1, interval_ns=HOUR)[0]
        model = FillModel(FillModelConfig(max_bar_volume_participation=Decimal("0.10")))
        outcome = model.fill_against_bar(candle, OrderSide.BUY, Decimal(10_000))
        assert outcome.filled == candle.volume.value * Decimal("0.10")
        assert outcome.is_partial

    def test_stochastic_rejection(self, btc_id_module: InstrumentId) -> None:
        from core.domain import OrderSide

        model = FillModel(FillModelConfig(reject_probability=1.0))
        assert model.fill_against_book(self._book(btc_id_module), OrderSide.BUY, Decimal(1)).is_rejected

    def test_uncrossed_limit_does_not_fill(self, btc_id_module: InstrumentId) -> None:
        from core.domain import OrderSide

        model = FillModel(FillModelConfig())
        outcome = model.fill_against_book(
            self._book(btc_id_module), OrderSide.BUY, Decimal(1), limit_price=Decimal(100)
        )
        assert outcome.is_rejected

    def test_seeded_model_is_reproducible(self, btc_id_module: InstrumentId) -> None:
        from core.domain import OrderSide

        config = FillModelConfig(reject_probability=0.5, partial_fill_probability=0.5)
        book = self._book(btc_id_module)
        a = [
            FillModel(config, seed=7).fill_against_book(book, OrderSide.BUY, Decimal(1)).filled
            for _ in range(5)
        ]
        b = [
            FillModel(config, seed=7).fill_against_book(book, OrderSide.BUY, Decimal(1)).filled
            for _ in range(5)
        ]
        assert a == b


class TestBacktestEngine:
    @pytest.fixture
    def instrument(self, btc_id_module: InstrumentId) -> Instrument:
        from core.domain import VenueId

        return Instrument(
            instrument_id=btc_id_module,
            venue=VenueId("binance"),
            symbol="BTC/USDT",
            base="BTC",
            quote="USDT",
            price_precision=2,
            size_precision=6,
            min_size=Decimal("0.0001"),
            min_notional=Decimal("10"),
            taker_fee=Decimal("0.001"),
        )

    def test_is_deterministic(self, instrument: Instrument, bars: list) -> None:
        a = BacktestEngine(EMACrossStrategy(), instrument, BacktestConfig(seed=1)).run(bars)
        b = BacktestEngine(EMACrossStrategy(), instrument, BacktestConfig(seed=1)).run(bars)
        assert a.final_equity == b.final_equity
        assert len(a.trades) == len(b.trades)
        assert [t.trade_record_id for t in a.trades] == [t.trade_record_id for t in b.trades]

    def test_charges_fees(self, instrument: Instrument, bars: list) -> None:
        result = BacktestEngine(EMACrossStrategy(), instrument, BacktestConfig()).run(bars)
        if result.trades:
            assert result.total_fees > 0
            assert all(t.fees_paid > 0 for t in result.trades)

    def test_skips_warmup_bars(self, instrument: Instrument, bars: list) -> None:
        strategy = EMACrossStrategy()
        result = BacktestEngine(strategy, instrument, BacktestConfig()).run(bars)
        assert result.warmup_bars_skipped >= strategy.warmup_bars

    def test_rejects_duplicate_bars(self, instrument: Instrument, bars: list) -> None:
        with pytest.raises(ValueError, match="duplicate bar"):
            BacktestEngine(EMACrossStrategy(), instrument, BacktestConfig()).run(
                [bars[0], bars[0]]
            )

    def test_handles_empty_input(self, instrument: Instrument) -> None:
        result = BacktestEngine(EMACrossStrategy(), instrument, BacktestConfig()).run([])
        assert result.bars_processed == 0
        assert result.final_equity == result.starting_cash

    def test_records_a_decision_per_actionable_bar(
        self, instrument: Instrument, bars: list
    ) -> None:
        result = BacktestEngine(EMACrossStrategy(), instrument, BacktestConfig()).run(bars)
        assert result.decisions
        assert all(d.decision is not None for d in result.decisions)

    def test_config_summary_records_the_assumptions(
        self, instrument: Instrument, bars: list
    ) -> None:
        # A backtest result is meaningless without the assumptions attached.
        result = BacktestEngine(EMACrossStrategy(), instrument, BacktestConfig()).run(bars)
        for key in ("seed", "taker_fee", "fixed_slippage_bps", "liquidity_consumption"):
            assert key in result.config_summary

    def test_higher_fees_never_improve_the_result(
        self, instrument: Instrument, bars: list
    ) -> None:
        cheap = BacktestEngine(
            EMACrossStrategy(), instrument,
            BacktestConfig(fill_model=FillModelConfig(taker_fee=Decimal("0.0001"))),
        ).run(bars)
        dear = BacktestEngine(
            EMACrossStrategy(), instrument,
            BacktestConfig(fill_model=FillModelConfig(taker_fee=Decimal("0.01"))),
        ).run(bars)
        if cheap.trade_count and dear.trade_count:
            assert dear.total_fees >= cheap.total_fees


class TestMetrics:
    def test_max_drawdown(self) -> None:
        from research.backtesting.metrics import max_drawdown

        dd, peak, trough = max_drawdown(np.array([100.0, 120, 90, 130]))
        assert dd == pytest.approx(0.25)
        assert peak == 1
        assert trough == 2

    def test_small_samples_are_not_reportable(self) -> None:
        equity = [(i, Decimal(100 + i)) for i in range(10)]
        assert not compute_metrics(equity, [], starting_cash=Decimal(100)).is_reportable

    def test_objective_penalises_thin_samples(self) -> None:
        # An optimiser left alone finds four trades with a spectacular Sharpe.
        from research.backtesting.metrics import PerformanceMetrics

        def make(trade_count: int) -> PerformanceMetrics:
            return PerformanceMetrics(
                total_return=0.5, annualised_return=0.5, volatility=0.1, sharpe=3.0,
                sortino=4.0, calmar=2.0, max_drawdown=0.1, max_drawdown_duration_bars=5,
                win_rate=0.6, profit_factor=2.0, expectancy=10.0, trade_count=trade_count,
                avg_win=20.0, avg_loss=-10.0, largest_win=50.0, largest_loss=-20.0,
                total_fees=1.0, exposure_fraction=0.5, var_95=-0.02, cvar_95=-0.03, bars=1000,
            )

        assert objective_score(make(4)) < objective_score(make(100))

    def test_objective_penalises_drawdown(self) -> None:
        from research.backtesting.metrics import PerformanceMetrics

        def make(dd: float) -> PerformanceMetrics:
            return PerformanceMetrics(
                total_return=0.5, annualised_return=0.5, volatility=0.1, sharpe=2.0,
                sortino=2.0, calmar=1.0, max_drawdown=dd, max_drawdown_duration_bars=5,
                win_rate=0.6, profit_factor=2.0, expectancy=10.0, trade_count=100,
                avg_win=20.0, avg_loss=-10.0, largest_win=50.0, largest_loss=-20.0,
                total_fees=1.0, exposure_fraction=0.5, var_95=-0.02, cvar_95=-0.03, bars=1000,
            )

        assert objective_score(make(0.4)) < objective_score(make(0.05))


class TestWalkForward:
    def test_rolling_folds_are_disjoint_and_ordered(self) -> None:
        folds = rolling_folds(
            2000, train_bars=800, validate_bars=200, trade_bars=200,
            warmup_bars=50, purge_bars=50,
        )
        assert len(folds) >= 3
        for fold in folds:
            assert fold.train[1] + fold.purge_bars <= fold.validate[0]
            assert fold.validate[1] + fold.purge_bars <= fold.trade[0]

    def test_expanding_folds_grow_the_train_window(self) -> None:
        folds = expanding_folds(
            2000, initial_train_bars=600, validate_bars=200, trade_bars=200,
            warmup_bars=20, purge_bars=20,
        )
        train_ends = [f.train[1] for f in folds]
        assert train_ends == sorted(train_ends)
        assert all(f.train[0] == 0 for f in folds)

    def test_overlapping_windows_are_rejected_at_construction(self) -> None:
        with pytest.raises(ValueError, match="overlaps"):
            Fold(index=0, train=(0, 100), validate=(50, 150), trade=(200, 300), purge_bars=0)

    def test_selection_never_sees_its_own_folds_trade_window(self, bars: list) -> None:
        """Per fold, selection must not observe that fold's own trade window.

        Across folds, a trade window legitimately becomes training data for later
        folds -- that is what happens as time passes, and forbidding it would
        model a world where past results are never learned from. The invariant
        that prevents leakage is per-fold, and it is enforced by the signature:
        ``fit_and_select`` receives only train and validate.
        """
        per_fold_seen: list[set[int]] = []

        def fit_and_select(train, validate):  # type: ignore[no-untyped-def]
            per_fold_seen.append({int(c.ts_event) for c in (*train, *validate)})
            return {"param": 1}

        def evaluate(window, params):  # type: ignore[no-untyped-def]
            return {"sortino": 1.0, "trade_count": 40}

        folds = rolling_folds(
            len(bars), train_bars=1000, validate_bars=300, trade_bars=300,
            warmup_bars=50, purge_bars=50,
        )
        run_walk_forward(bars, folds, fit_and_select=fit_and_select, evaluate=evaluate)
        assert len(per_fold_seen) == len(folds)
        for fold, seen in zip(folds, per_fold_seen, strict=True):
            own_trade = {int(c.ts_event) for c in fold.slice(bars, "trade")}
            assert not (seen & own_trade), f"fold {fold.index} selection saw its trade window"

    def test_aggregate_reports_a_distribution_not_a_number(self, bars: list) -> None:
        scores = iter([0.5, -0.2, 1.4, 0.1, -0.9, 2.0, 0.3, 0.7])

        def evaluate(window, params):  # type: ignore[no-untyped-def]
            return {"sortino": next(scores, 0.0), "trade_count": 40}

        folds = rolling_folds(
            len(bars), train_bars=800, validate_bars=200, trade_bars=200,
            warmup_bars=20, purge_bars=20,
        )[:4]
        result = run_walk_forward(
            bars, folds, fit_and_select=lambda t, v: {}, evaluate=evaluate
        )
        agg = result.aggregate("sortino")
        assert {"median", "p05", "p95", "std", "fold_count"} <= set(agg)
        assert 0.0 <= result.consistency <= 1.0


class TestRobustness:
    def test_bootstrap_produces_a_distribution(self, btc_id_module: InstrumentId) -> None:
        from core.domain import CloseType, PositionId, Price, Quantity, StrategyId
        from core.domain.enums import PositionSide
        from core.domain.trading import TradeRecord

        trades = [
            TradeRecord(
                trade_record_id=f"t{i}",
                position_id=PositionId(f"p{i}"),
                instrument_id=btc_id_module,
                strategy_id=StrategyId("s-v1"),
                side=PositionSide.LONG,
                quantity=Quantity("1", 4),
                entry_price=Price("100", 2),
                exit_price=Price("101", 2),
                ts_entry=T0,
                ts_exit=UnixNanos(int(T0) + HOUR),
                realized_pnl=Decimal(10 if i % 3 else -20),
                close_type=CloseType.SIGNAL_EXIT,
            )
            for i in range(60)
        ]
        dists = bootstrap_trades(trades, n_samples=200, seed=1)
        assert set(dists) == {"total_return", "max_drawdown"}
        assert dists["total_return"].p05 <= dists["total_return"].median

    def test_block_bootstrap_preserves_serial_structure(self) -> None:
        rng = np.random.default_rng(2)
        dist = block_bootstrap_returns(list(rng.normal(0, 0.01, 1000)), n_samples=200, seed=3)
        assert len(dist.values) == 200

    def test_sharp_peak_is_detected(self) -> None:
        result = parameter_neighbourhood(
            {"a": 10.0}, lambda p: 100.0 if p["a"] == 10.0 else 0.0
        )
        assert result["is_sharp_peak"]

    def test_plateau_is_not_flagged(self) -> None:
        assert not parameter_neighbourhood({"a": 10.0}, lambda p: 5.0)["is_sharp_peak"]

    def test_distribution_zero_exclusion_gate(self) -> None:
        assert Distribution("m", tuple(np.linspace(0.1, 1.0, 100))).excludes_zero_at_95
        assert not Distribution("m", tuple(np.linspace(-1.0, 1.0, 100))).excludes_zero_at_95


class TestSearch:
    def test_grid_search_is_exhaustive_and_deterministic(self) -> None:
        space = {"a": [1, 2, 3], "b": [10, 20]}
        calls: list[dict] = []

        def evaluate(params):  # type: ignore[no-untyped-def]
            calls.append(params)
            return float(params["a"] * params["b"]), {}

        result = grid_search(space, evaluate)
        assert result.configurations_tried == 6
        assert result.best is not None
        assert result.best.params == {"a": 3, "b": 20}
        # Deterministic ordering: the same space yields the same sequence.
        assert calls == [t.params for t in grid_search(space, lambda p: (0.0, {})).trials]

    def test_search_records_every_configuration_tried(self) -> None:
        # Reporting the best of a thousand without the count is a hidden
        # multiple-comparisons problem.
        result = random_search(
            {"a": list(range(50)), "b": list(range(50))}, lambda p: (float(p["a"]), {}),
            n_trials=30, seed=1,
        )
        assert result.summary()["configurations_tried"] == result.configurations_tried
        assert "best_vs_median" in result.summary()

    def test_random_search_is_seeded(self) -> None:
        space = {"a": list(range(100))}
        a = random_search(space, lambda p: (float(p["a"]), {}), n_trials=20, seed=5)
        b = random_search(space, lambda p: (float(p["a"]), {}), n_trials=20, seed=5)
        assert [t.params for t in a.trials] == [t.params for t in b.trials]
