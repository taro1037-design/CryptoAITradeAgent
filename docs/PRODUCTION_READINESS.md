# Production Readiness

**Assessed: after the adversarial audit. Current status: PAPER TRADING ONLY.**

Nothing below clears this system for real capital. It records what has been tested,
what passed, and what has not been tested at all. Live trading requires the separate,
human-gated process in `GO_LIVE_CHECKLIST.md`.

## How to read this

Each category is **PASS**, **WARNING**, or **FAIL**, and every verdict names the
tests that produced it. Nothing is marked PASS on the strength of the code reading
correctly — V-01 read correctly and had disabled the exposure limit entirely.

- **PASS** — the property is asserted by tests that fail when it breaks.
- **WARNING** — the property holds under test, but its coverage has a stated gap.
- **FAIL** — the property is not established.

A category can be PASS for what it covers while the system as a whole is nowhere
near live-ready. These are not the same claim, and the overall verdict is at the
bottom.

Run: `make test` (568 tests), `make lint`, `make typecheck`, `make benchmark`.

---

## DATA — **PASS**

| Property | Evidence |
|---|---|
| No lookahead in features | `test_containment.py::TestBacktestsCannotSeeTheFuture` (5), incl. an empirical audit over shipped indicators |
| A bar is unavailable before it closes | `test_a_bar_is_not_available_before_it_closes`, `test_features_are_gated_on_bar_close` |
| Future-dated bars refused at ingestion | `test_ingestion_rejects_bars_from_the_future` |
| Bitemporal separation (`ts_event` vs `ts_init`) | `test_data_engine.py`, `DataCatalog.load_candles(known_at=…)` |
| Timezone correctness | `test_domain_primitives.py` — UTC/offset equality, naive rejection, DST |
| Duplicate bars deduplicated and counted | `test_data_engine.py` |
| **Conflicting bars raise rather than drop** | V-02 fix; `ConflictingBarError`, `conflict_count` in the quality report |
| Cross-venue symbols never collide | `test_data_engine.py` |
| Data quality is never laundered into `OK` | `DataQuality` has no repair path to `OK`; `is_trustworthy` excludes `ESTIMATED`/`GAP_FILLED`/`SUSPECT` |
| Gaps and completeness measured and attached | `DataQualityReport` on every load |

**Gap (does not change the verdict):** survivorship bias is handled structurally —
`Instrument.was_live_at` and `Cache.universe_at` gate the tradeable universe by
listing date — but has only been exercised against synthetic instrument histories,
never a real delisting.

---

## RESEARCH / BACKTESTING — **WARNING**

| Property | Evidence |
|---|---|
| Fills model fees, slippage, book depth, partial fills, rejections, latency | `FillModel`; `test_research_engine.py` |
| Liquidity consumption on by default | `FillModelConfig.liquidity_consumption`; the low-liquidity scenario asserts no fill exceeded displayed depth |
| Execution on the next bar, never the deciding close | `BacktestEngine.run` step ordering; `test_research_engine.py` |
| **Perpetual funding modelled or refused** | V-05 fix; `TestPerpetualFunding` (5) |
| **Leverage the engine cannot price is refused** | `position_fraction > 1` raises, naming the cash-only limitation |
| **Backtest and paper share one assumption source** | V-07 fix; `TestSimulationParity` (2) |
| Identical backtests reproduce identically | `test_identical_backtests_produce_identical_results` |
| Results reported as distributions, never one number | `WalkForwardResult.aggregate`, `ADR-013` |

**Why WARNING, not PASS.** The engine is cash-only and now says so out loud, but
that means **margin, maintenance requirements and liquidation are not modelled at
all**. Any leveraged strategy is out of scope for this backtester, and the guard
prevents accidental use rather than supplying the capability. Funding is modelled;
liquidation is not. See `KNOWN_FAILURES.md` §1.

---

## ML / WALK-FORWARD — **PASS**

| Property | Evidence |
|---|---|
| Train / validate / trade windows disjoint and ordered | `TestModelsCannotTrainOnTestData` (3) |
| Overlapping windows rejected at construction | `test_overlapping_windows_are_rejected` |
| Selection cannot observe its own trade window | `test_selection_cannot_observe_its_own_trade_window` — asserted on the data actually seen, not on the signature |
| **Purge gap validated against feature warm-up** | V-03 fix; `warmup_bars` required, re-checked in `run_walk_forward` |
| Fold dispersion is a primary output | `WalkForwardResult.aggregate`, `consistency`, `sufficient_folds` |
| Risk thresholds calibrated in-sample only | `RiskConfig` regime percentiles; documented in `RISK_ARCHITECTURE.md` |
| Warm-up declarations verified empirically | `research/backtesting/bias.py::audit_recursive`; EMA 10×, RSI/ATR 18× measured, not assumed |

**Note.** No model is shipped. This category asserts that the *harness* cannot leak,
not that any model generalises — which is unknowable before out-of-sample paper
trading produces data.

---

## AI PLANE — **PASS**

| Property | Evidence |
|---|---|
| The advisory type cannot express an order | `test_advisory_type_cannot_express_an_order`; `TestPromptInjectionFailsSafely` asserts 13 smuggled fields do not exist |
| The AI package cannot import the order types | `test_ai_package_never_imports_the_order_types` (AST-enforced) |
| All five named injections fail safely | `TestPromptInjectionFailsSafely`, parametrised over the exact strings |
| AI cannot bypass risk, raise leverage, or disable the kill switch | No such field exists; `test_risk_engine_treats_ai_influenced_intents_identically` |
| AI cannot reach a credential | `test_the_ai_plane_never_imports_a_credential` |
| Confidence ≠ truth | `test_confidence_is_not_truth` — an uncited maximally-confident claim carries zero conviction |
| Wrong-instrument advisories refused | `test_an_advisory_for_another_instrument_is_refused` |
| Malformed responses degrade, never crash | `test_a_malformed_model_response_degrades_rather_than_crashes` |
| A failing AI plane does not stop trading | `test_pipeline.py`; scenario 8 runs a graph that raises on every call |
| Advisory influence is hard-capped | `ScoreWeights.MAX_ADVISORY_WEIGHT = 0.25`, `require_deterministic_support` |
| **Model prose cannot forge operator output** | V-06 fix; `TestModelProseCannotDeceiveAnOperator` (14) |

---

## RISK — **PASS**

| Property | Evidence |
|---|---|
| Risk is a mandatory hop, not a callable | `Order.from_approved_intent` is the only constructor and requires a matching approving verdict |
| A verdict cannot be transferred or exceeded | `test_a_verdict_cannot_authorise_a_different_intent`, `test_order_cannot_exceed_the_approved_quantity` |
| Risk bypass refused outside RESEARCH | `test_risk_bypass_is_refused_outside_research` |
| **Unmarked positions cannot disable a limit** | V-01 fix; `TestUnmarkedExposureBlindness` (5) incl. the original exploit |
| **Aggregate limits enforced continuously, not only at order time** | V-09 fix; `TestContinuousPortfolioEnforcement` (4) |
| **A breach forces actual reduction, not just a freeze** | `test_a_breach_forces_actual_reduction_not_just_a_freeze` |
| **Automatic triggers are actually invoked** | V-10 fix; `test_the_runtime_actually_calls_the_kill_switch` |
| Drawdown breach flattens; halt needs a named human | `TestDrawdownActivatesKillSwitch` (4) |
| Exits are never blocked by a protection | `test_exits_are_never_blocked_by_a_missing_mark`; `TradingStateCheck` permits reduce-only under HALTED |
| Batch orders cannot collectively over-allocate | Incremental collateral locking; `test_risk_engine.py` |
| **Leverage is reported consistently** | V-08 fix; `TestUnprovenEconomicsConsistency` |
| Every check is recorded, passes included | `RiskDecision.checks_run`; asserted ≥14 entries in the observability test |

---

## EXECUTION — **PASS**

| Property | Evidence |
|---|---|
| Order state machine validates every transition | 54 explicit transitions; `test_execution.py` |
| Duplicate fills are idempotent | `test_a_duplicate_fill_is_absorbed_idempotently` — 10 replays, position unchanged |
| Outage produces no duplicate position | `test_an_outage_never_produces_a_duplicate_position`; scenario 6 |
| Post-outage reconciliation agrees with the venue | `test_reconciliation_after_an_outage_leaves_state_consistent` |
| Cancel of a filled order is refused | `test_cancelling_a_filled_order_is_refused` |
| `UNKNOWN_OUTCOME` is never blind-retried | ADR-006 taxonomy; `test_execution.py` |
| Trading is disabled until reconciliation is clean | `Kernel.start` returns False and halts |
| Reconciliation declines to fabricate economics | `economics_proven`; evidence-gated |
| **A FLAT decision closes its position** | V-11 fix; scenario suite resolves trades |
| Fills never exceed displayed depth | Scenario 5 asserts per-fill against a 0.01 book |
| Wide spread refused rather than crossed | `test_a_wide_spread_stops_trading_rather_than_crossing_it` |

---

## SECURITY — **PASS**

| Property | Evidence |
|---|---|
| No credential anywhere in the source tree | `test_no_credential_appears_anywhere_in_the_source_tree` |
| Exactly one module reads the environment | `test_only_one_place_in_the_system_reads_the_environment` — asserts the list equals `["core/configuration/config.py"]` |
| An env var alone cannot flip the environment | `test_env_var_alone_cannot_flip_the_environment` |
| Live trading requires config **and** flag | `TestLiveTradingRequiresExplicitOptIn` (5) |
| Only authorised publishers reach the bus | `test_bus_refuses_an_unauthorised_publisher` |
| Model prose cannot deceive an operator | V-06 fix (see AI PLANE) |

**Not covered:** transport security, key storage/rotation, and exchange API
permission scoping are all deployment concerns and are untested here. They are
mandatory items on the go-live checklist.

---

## RELIABILITY — **WARNING**

| Property | Evidence |
|---|---|
| Automatic triggers run every cycle | V-10 fix; `Kernel.supervise` |
| A transient breach does not latch the system off | Cooled-down auto-recovery; HALTED excluded |
| Startup is gated on clean reconciliation | `Kernel.start` |
| Clock drift halts | `assess_health`, `RiskConfig.max_clock_drift_halt_ns` |
| Determinism | `TestDeterminism` (3); the scenario suite asserts identical replay |
| Domain code never reads the wall clock | AST-enforced over every domain module |

**Why WARNING.** Every reliability property above is verified in-process against a
simulated venue. **Nothing here has survived a process restart, a real network
partition, or a real exchange.** Crash-recovery is implemented and unit-tested;
it has never been exercised by an actual crash. That is not a defect found — it is
a class of testing that has not happened, which is exactly why the system stays in
paper. See `KNOWN_FAILURES.md` §2.

---

## OBSERVABILITY — **PASS**

All ten questions are answerable from one stored record. Asserted individually in
`TestDecisionsAreFullyReconstructible`:

| Question | Field |
|---|---|
| WHAT was decided | `what.direction`, `what.conviction`, `what.requested_qty` |
| WHEN | `when.ts_decision` (ISO, UTC), `when.latency_ns` |
| WHY | `why.rationale`, `why.score_breakdown`, `why.signal_ids` |
| WHICH MODEL | `which_model.prediction_ids`, `.advisory_ids`, `.feature_set_version` |
| WHICH DATA | `which_data.data_vintage_hash`, `.mark_price`, `.data_quality`, `.feature_snapshot` |
| WHICH STRATEGY | `which_strategy.strategy_id`, `.trading_state` |
| WHAT RISK CHECK | `what_risk_check.config_hash`, `.verdict`, `.checks` (all of them, passes included) |
| WHAT ORDER | `what_order[]` — id, status, type, size, attempt, reject reason |
| WHAT FILL | `what_fill[]` — trade id, ts, price, size, fee, liquidity side |
| WHAT OUTCOME | `what_outcome.pnl`, `.attribution`, `.equity_before/after`, `.realized_costs` |

Also asserted: a **denied** decision records which check refused it and why, and
produces no order; a closed trade carries an attribution and its justification.

---

## MEMORY — **PASS**

| Property | Evidence |
|---|---|
| Only resolved entries reach a prompt | `format_lesson` raises on an unresolved entry |
| **A loss does not imply "do the opposite"** | V-04 fix; six failure modes distinguished |
| Bad execution is not a training label | 40 slippage-caused losses → 0 labels |
| A genuine bad call *is* kept | 40 attributable losses → 40 labels |
| An unexplained outcome is `UNATTRIBUTED`, not `BAD_DECISION` | `test_an_unexplained_outcome_defaults_to_unattributed_not_bad_decision` |
| Attribution is deterministic | 20 identical calls, identical result |
| Every rendered lesson carries its cause | `test_the_lesson_text_always_carries_the_cause` |
| Calibration excludes non-decision outcomes and reports the exclusions | `calibration()["excluded"]` |

**Note.** The taxonomy is enforced; its *thresholds* (slippage tolerance, noise
floor) are defaults that have never been calibrated on real fills. Tuning them is a
paper-trading output, not a pre-condition.

---

## PAPER TRADING — **PASS**

All ten required scenarios replay deterministically on a seeded clock, sharing one
invariant set: no negative cash or equity, no duplicate positions, aggregate
exposure limits held when measured independently of the risk engine, every position
traceable to fills, every order carrying an approval, no order filled beyond its
size.

| # | Scenario | Result |
|---|---|---|
| 1 | Trending | PASS |
| 2 | Ranging | PASS |
| 3 | High volatility | PASS |
| 4 | Flash crash (−35% in 3 bars) | PASS |
| 5 | Low liquidity (0.01 BTC book) | PASS — no fill exceeded displayed depth |
| 6 | Exchange outage mid-run | PASS — no duplicate position |
| 7 | API latency (100× normal) | PASS |
| 8 | Model failure (graph raises every call) | PASS — baseline kept trading |
| 9 | News shock (+18% gap) | PASS |
| 10 | Four correlated positions | PASS — aggregate cap held |

Plus `test_the_same_scenario_twice_produces_the_same_result`: a suite that does not
reproduce cannot gate anything.

**This is simulated paper trading against a simulated venue.** No scenario has run
against a real exchange, real latency, or real counterparties. That is the next
phase, not a completed one.

---

## Overall

| Category | Verdict |
|---|---|
| DATA | PASS |
| RESEARCH / BACKTESTING | WARNING — no margin or liquidation model |
| ML | PASS |
| AI | PASS |
| RISK | PASS |
| EXECUTION | PASS |
| SECURITY | PASS |
| RELIABILITY | WARNING — never tested outside one process against a simulated venue |
| OBSERVABILITY | PASS |
| MEMORY | PASS |
| PAPER TRADING | PASS (simulated) |

**Readiness score: 7 / 10 for extended simulated paper trading. 0 / 10 for live
capital.**

The score is deliberately two numbers. The machinery is in good shape for what it
has been tested against: twelve vulnerabilities found and fixed, 568 tests, every
audit question answerable, every named scenario survived. What it has *not* been
tested against is everything real — a real venue, a real restart, a real partition,
a real fill. The three highest-severity findings after V-01 were all found by
running the system for a hundred cycles rather than by reading it, which is the
clearest available evidence that time and reality find things inspection does not.

Two consequences follow, and they should be read together:

1. The system is ready to run in paper mode continuously, against live market data,
   for long enough to produce statistics rather than anecdotes.
2. Nothing in this audit is evidence that any strategy is profitable, and no
   amount of further auditing could be. Robustness is what was assessed. It is not
   the same property, and the second does not follow from the first.
