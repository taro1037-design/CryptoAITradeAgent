# Implementation Status

Build state of `trading-machine/` against the architecture in
[`ARCHITECTURE.md`](ARCHITECTURE.md).

**Verification at time of writing:** 476 tests passing (417 unit, 17 integration,
37 adversarial, 5 property-based), 87% statement coverage, `ruff` clean,
`mypy --strict` clean across 98 source modules.

**No profitability claim is made.** Everything below describes machinery for
measuring honestly, not evidence that anything makes money.

---

## COMPLETE

### Phase 1 — Core domain models
- Fail-fast value primitives: `Price`/`Quantity` on `Decimal` (never float),
  `UnixNanos` that rejects seconds-or-millis-as-nanos, immutable with validating
  constructors.
- Venue-qualified `InstrumentId` (`SYMBOL.VENUE`); deterministic `ClientOrderId`
  derivation honouring per-venue charset and length limits.
- `Instrument`, `Candle`, `Tick`, `OrderBook` (with depth-walking), `MarketSnapshot`,
  `FundingRate`, `Signal`, `Prediction`, `StrategyDecision`, `RiskDecision`,
  `OrderIntent`, `Order`, `Fill`, `Position`, `Portfolio`, `AccountState`,
  `ModelVersion`, `TradeRecord`, `DecisionRecord`.
- **`Order.from_approved_intent` is the only order constructor** and requires a
  `RiskDecision` that approves *that* intent. Verdicts are not transferable.
- `AdvisoryPacket` / `AgentReport` / `EvidenceRef` carry no order fields at all.

### Phase 2 — Event system
- All 18 spec-mandated event types plus 10 lifecycle events the engines need.
- Every event carries `event_id`, `timestamp`, `source`, `correlation_id`,
  `payload`, `schema_version`, plus `causation_id` and `severity`.
- Content-derived event IDs, so replay collapses into idempotence.
- `MessageBus` with **registered publishers** — the mechanism that makes the risk
  engine unbypassable. Capture happens before dispatch, so a failing handler cannot
  erase history.
- `Clock` port (`TestClock`/`LiveClock`) with totally-ordered timer firing.
- `Cache`: write-through projection with point-in-time snapshots and staleness as a
  first-class state.
- Versioned, hashed configuration with coherence validation.

### Phase 3 — Data engine
- `MarketDataProvider`, `HistoricalDataProvider`, `OrderBookProvider`,
  `NewsProvider`, `SentimentProvider` ports. Strategy code never names a venue.
- `VenueCapabilities`: two layers — CCXT's `has` plus behavioural quirks CCXT does
  not normalize (`ohlcv_partial_candle`, `ohlcv_volume_currency`,
  `supports_atomic_amend`, …).
- CCXT adapter with **error classification** into deterministic-refusal vs
  unknown-outcome, verified against real `ccxt` exception types.
- Weighted rolling-window rate limiter with precise wait computation.
- Bitemporal `DataCatalog` answering "what did we know at T", with vintage hashing
  and gap/quality reporting.
- Nonce-gated order book maintainer: buffers pre-snapshot deltas, deduplicates
  redeliveries, resyncs on a gap rather than patching.
- Ingestion pipeline that quarantines rather than discards, rejects bars closing in
  the future, and detects gaps.
- News and sentiment with publication-vs-ingestion lag and syndication dedup.

### Phase 4 — Research engine
- Causal, length-preserving indicators with **measured** warm-up declarations.
- Point-in-time `FeatureSet` (availability = bar close + publication lag) with
  schema hashing.
- Strategies emitting direction and conviction, never orders; mandatory
  deterministic baseline; bounded advisory influence.
- Event-driven backtest executing on the **next** bar, never the decision's own price.
- Fill models: real book-walk slippage, fee charging, volume-participation caps,
  liquidity consumption on by default, stochastic rejection, seeded.
- Risk-adjusted metrics with a reportability floor; a composite objective with a
  low-trade-count penalty.
- **Bias auditors** (lookahead + recursive) — verified to catch planted bugs, and
  they caught two real ones in this codebase.
- Walk-forward with three disjoint windows and a purge gap; fold dispersion reported.
- Monte Carlo: trade bootstrap, block bootstrap, parameter-neighbourhood stability.
- Grid and random parameter search recording every configuration tried.

### Phase 5 — AI research engine
- Seven agents (market, technical, news, sentiment, macro, bull, bear) with
  **capability separation**: each may read only its declared evidence kinds.
- Deterministic ground-truth snapshots anchoring numeric claims.
- Research graph with hard-counter debate termination and deterministic synthesis.
- Every failure mode degrades to a neutral flagged report; nothing raises.
- LLM provider port with a declarative capability table; `NullLLMProvider` is a
  legitimate production configuration.
- Output matches the spec's documented structured shape.

### Phase 6 — Decision engine
- Composite scoring over signals, models, advisory, regime, liquidity, and risk.
- Advisory weight **hard-capped at 0.25**; a config where it meets or exceeds
  deterministic weight is refused at construction.
- `require_deterministic_support`: an advisory may modulate a view, never create one.
- Regime/liquidity/risk are non-negative gates — bad conditions shrink, never create.
- Full `score_breakdown` recorded, so any decision is re-derivable.

### Phase 7 — Risk engine
- 15 ordered, short-circuiting checks recording inputs and results for **passes as
  well as failures**, giving near-miss telemetry.
- Graduated: checks reduce where they can, deny only where they must.
- `TradingState` ∈ `ACTIVE / REDUCING / FLATTENING / HALTED`; `HALTED` still admits
  reduce-only barrier exits.
- Batch evaluation with **incremental collateral locking**, with a test showing the
  unlocked path over-allocates.
- Six sizers returning zero rather than guessing on a missing estimate; Kelly
  hard-capped; rounding always down.
- Protections issuing time-boxed locks with actionable reasons; rolling windows.
- Kill switch with automatic triggers, human-authorised resume from `HALTED`, and
  cooldown-gated auto-recovery from `REDUCING`.

### Phase 8 — Execution engine
- Order state machine: 54 explicit transitions returning `Result`, encoding observed
  venue misbehaviour. Terminal states absorb nothing; over-fills are refused.
- MARKET / LIMIT / STOP / STOP_LIMIT with TIF and post-only/reduce-only.
- Small `VenuePort` (12 methods) with a `MassStatus` provenance contract.
- Retry policy by error class; unknown-outcome writes are never blind-retried.
- Reconciliation: startup and continuous, **evidence-gated economics**, in-flight
  `SUBMITTED` → `REJECTED`, `PENDING_CANCEL` deliberately left unresolved.
- `PositionExecutor` with prioritised barriers on its own loop, dust guard, bounded
  retries, and `force_stop_with_position_hold`.

### Phase 9 — Paper trading
- `SimulatedVenue` behind the same `VenuePort`: real book-walk fills, real fees,
  liquidity consumption, venue-side validation, idempotent duplicate submissions,
  injectable outages raising unknown-outcome.
- Paper is the default; `PaperTrader` runs the full pipeline with risk in the middle.

### Phase 10 — Memory
- Two-phase journal: `PENDING` at decision time, `RESOLVED` with outcome and a
  bounded reflection later.
- **Only resolved entries reach prompt context or training labels.** An unresolved
  entry raises rather than rendering a lesson.
- Calibration by conviction bucket; advisory-vs-baseline outcome comparison.
- NDJSON persistence with round-trip fidelity.

### Phase 11 — Model registry
- Immutable artifacts keyed by training window; re-registration refused.
- Promotion gauntlet: bias audit, ≥8 walk-forward folds, robustness, ablation.
- Shadow period cannot be skipped; deployment needs a named authoriser.
- Feature-schema mismatch refuses to serve. Drift breaches auto-retire.

### Phase 12 — Monitoring
- Metrics registry (counters, labelled gauges, bounded histograms with percentiles).
- Performance snapshot with a reportability floor.
- Component health where the worst component decides; AI disabled by config is
  **not** a degradation.
- Rich CLI dashboard withholding ratios on thin samples.

### Phase 13 — Failure recovery
- Atomic snapshot writes (temp + fsync + rename); torn final event lines tolerated.
- Restore runs the **normal** startup path; invariants verified afterwards.
- Corruption halts and writes forensics rather than repairing in place.
- Duplicate fills after a restart cannot double a position.

### Phase 14 — Testing
- 476 tests. Adversarial suite covers all ten spec scenarios plus AI containment by
  static import analysis and a wall-clock ban enforced by AST inspection.
- Integration tests across data → signal → AI → decision → risk → execution →
  portfolio.

### Phase 15 — Deployment
- Non-root Dockerfile, compose (paper + research profiles), `.env.example`,
  Makefile with every command the spec asked for.

---

## PARTIAL

| Area | State | What is missing |
|---|---|---|
| **Live venue adapter** | Port and CCXT data adapter exist; `tm live` refuses | A `VenuePort` implementation with credential handling, WS user-stream, and a passing venue conformance suite. Deliberately absent — shipping an untested live path is worse than shipping none |
| **Websocket streaming** | Book maintainer and reconnect logic complete; poll-based fallback in the CCXT adapter | CCXT Pro socket wiring |
| **ML prediction models** | `Prediction`, registry, schema-hash guard, and walk-forward harness complete | Concrete model implementations. The scaffolding is there; no model is fitted |
| **RL agents** | Not started | Deliberate — RL is ADR-listed as advisory-only and last in priority |
| **Execution algorithms** | `Immediate` behaviour via the executor | TWAP/iceberg/passive-then-aggressive slicing |
| **Regime detection** | `RegimeState` threaded through the decision engine and risk config | The detector itself. Thresholds must be calibrated in-sample only |
| **Correlation clusters** | Risk-engine support and limits exist; assignment is manual | Rolling correlation estimation with a pinned per-run definition |
| **Storage engine** | NDJSON catalog and snapshots | Parquet/columnar. Deferred by ADR until volume is measured |
| **Continuous learning loop** | Journal, registry, shadow status, and drift retirement exist | The scheduler that runs retrain → validate → shadow → promote |

---

## TODO

- Venue conformance suite runnable against testnets.
- Funding accrual at funding times for perpetuals (modelled in the domain, not yet
  applied on a schedule).
- Live-vs-paper divergence monitoring — the feedback loop that corrects the
  simulator's assumptions with evidence.
- Alert routing (the events exist; there is no pager integration).
- Seeded deterministic simulation of concurrent reconciliation orderings (ADR-016).
- Multi-venue and multi-strategy orchestration in one kernel.
- Purge-gap sizing driven automatically from feature warm-up.

---

## KNOWN LIMITATIONS

**These are design decisions or honest gaps, not oversights.**

1. **No live trading path ships.** Three gates refuse it and no adapter exists.
   Enabling live requires writing an adapter and passing conformance.

2. **Synthetic data proves the machinery, not any strategy.** `make backtest`
   generates a seeded random walk. It exercises the engine and says nothing about
   whether anything works on real data.

3. **The included strategies are references, not proposals.** EMA-cross, RSI
   reversion, and buy-and-hold exist so failures point at the platform rather than
   at strategy logic. None has passed the promotion gauntlet, and buy-and-hold is
   there so every other result has an honest comparison.

4. **Bar-level backtesting only.** No tick-level replay, so intrabar path
   dependence (a stop and a target both touched within one bar) is not resolved.

5. **Single-process, single-kernel.** No distributed execution. Deferred by ADR
   until single-node capacity is a demonstrated constraint.

6. **Not built for low latency.** Python and CCXT are explicit choices (ADR-014).
   Latency-sensitive strategies are out of scope, and the robustness suite's latency
   sweep will correctly reject strategies that only work at speeds we do not have.

7. **The lexicon sentiment scorer is a placeholder** with a transparent word list.
   It exists so the pipeline has a deterministic, inspectable scorer with no
   external dependency. It is not a good sentiment model and does not claim to be.

8. **Correlation clusters must be assigned manually** today, so the cluster
   exposure limit only binds where an operator has configured it.

9. **No live LLM provider is wired.** `NullLLMProvider` and `ScriptedLLMProvider`
   ship. Adding a real provider means implementing the port and registering its
   capabilities — the containment properties do not change.

10. **Coverage is 87%, not 100%.** The gaps are concentrated in persistence error
    paths and CLI rendering. Risk, execution, and domain code — the paths that
    matter — are covered well above that.

11. **Reconciliation implements the invariants, not the full contract.** Order
    state, position quantity, ID determinism, and evidence-gating are done.
    Bounded-history economic replay is deliberately deferred, per the audit's own
    recommendation.

---

## Adversarial audit (post-build)

An independent adversarial audit found and fixed **twelve** vulnerabilities, one
critical. The full record is in `RED_TEAM_REPORT.md`; readiness by category is in
`PRODUCTION_READINESS.md`; the remaining gaps are in `KNOWN_FAILURES.md`.

Changes made to the implementation as a result:

- `Portfolio` values unmarked positions at entry price so exposure limits cannot
  silently disappear, and reports `unmarked_positions` / `unmarked_exposure`.
- New `MarkIntegrityCheck` (16 risk checks now) refuses new risk on an unpriced book.
- `Kernel.portfolio_breaches` and `Kernel.supervise` enforce aggregate limits and
  run the automatic kill-switch triggers **every cycle** — they were previously
  never invoked by any runtime.
- `PaperTrader.enforce_exposure` actively sells into a limit breach; `PaperTrader`
  closes positions on a FLAT decision, which it previously ignored entirely.
- `DataCatalog` raises `ConflictingBarError` on contradictory bars.
- `rolling_folds` / `expanding_folds` require `warmup_bars` and validate the purge
  gap against it.
- `FundingModel` charges perpetual funding; a perpetual cannot be backtested without
  one, and the cash-only engine refuses `position_fraction > 1`.
- The decision journal attributes outcomes across six failure modes and excludes
  non-decision outcomes from training labels and calibration.
- Model prose is sanitised at the domain boundary and attributed when rendered.
- `FillModelConfig.from_settings` is the single source of simulation assumptions.
- `Order` carries its `decision_id`; `DecisionRecord.explain()` answers all ten audit
  questions; `PaperTrader.explain(decision_id)` exposes it.

Item 10 above (coverage) predates the audit and has not been re-measured.

---

## Verification

```bash
cd trading-machine
make test        # 568 passed
make lint        # ruff: all checks passed
make typecheck   # mypy --strict: no issues in 99 source files
make adversarial # 128 tests: containment, red team, scenarios
make scenarios   # the ten paper-trading scenarios
make benchmark   # per-stage cycle latency
make audit       # bias audits pass on the shipped feature set
```

**Mode: PAPER. Live trading is disabled and requires the human-gated process in
`GO_LIVE_CHECKLIST.md`.**
