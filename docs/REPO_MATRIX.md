# Repository Matrix

Decision table derived from the source audit in [`REPOSITORY_RESEARCH.md`](REPOSITORY_RESEARCH.md).

**Reading the columns**

- **Risk** — the risk of *adopting the idea into our system*: how likely it is to introduce
  correctness, safety, or maintenance hazards. Not the quality of the source project.
- **Complexity** — implementation and ongoing maintenance cost of our own version of the idea.
- **Priority** — build order. `P0` = foundation, nothing works without it. `P1` = required for
  a credible paper-trading system. `P2` = required for research quality. `P3` = later.

No entry implies that any concept, strategy, or system is profitable.

---

## Master matrix

| # | Repository | Best feature | Architecture worth borrowing | What NOT to borrow | Risk | Complexity | Priority |
|---|---|---|---|---|---|---|---|
| 1 | **NautilusTrader** | Risk engine as a mandatory hop in the message topology — a strategy has no handle that can reach execution | Kernel shared across Backtest/Sandbox/Live; `MessageBus` + `Cache` + engines; event-sourced order state machine with an exhaustive `(status, event) → status` table; `TradingState {Active, Reducing, Halted}`; execution reconciliation with evidence-gated economics and deterministic synthetic IDs; `Clock` abstraction (`TestClock`/`LiveClock`); fail-fast on invalid domain values | Rust + Cython + PyO3 for v1; `panic="abort"` as a Python idiom; the full 3-report adapter surface for every venue on day one; the complete order-type matrix before a strategy needs it | **Low** — every borrowed idea is a structural constraint that removes failure modes rather than adding them | **High** — the order state machine and reconciliation loop are the two largest single components in the plan | **P0** |
| 2 | **Freqtrade** | `lookahead-analysis` and `recursive-analysis` — empirical detection of the two bias classes that unit tests structurally cannot catch | Bias auditors as CI gates; dry-run implemented *inside* the exchange adapter with fills walked against the real live L2 book; `_ft_has` venue-quirks table layered over CCXT; `IProtection` returning a time-boxed `(lock, until, reason)`; FreqAI's sliding train/predict window as *the* ML backtest; multi-metric hyperopt loss with an explicit low-trade-count penalty; declarative strategy attributes with imperative escape hatches | The pandas-DataFrame-plus-string-columns strategy API (it is *why* the bias auditor is necessary); `process_only_new_candles` candle-close-only cadence; single-strategy-per-process deployment; `_ft_has` as an untyped dict | **Low** — the bias auditors only ever *reject* work; a false positive costs an investigation, a false negative costs a live loss | **Medium** — the lookahead auditor needs a re-runnable backtest with a truncatable data window, which the architecture provides anyway | **P0** (dry-run port, `_ft_has`), **P1** (protections), **P2** (bias auditors, FreqAI window) |
| 3 | **Hummingbot** | Controller/Executor split — the decision layer's entire output vocabulary is three declarative verbs on a queue | `CreateExecutor` / `StopExecutor` / `StoreExecutor` as the complete decision→execution contract; per-position executor owning its own barriers (stop / trailing / take-profit / time limit) on its own loop; `BudgetChecker` with **incremental collateral locking** across a batch; `force_stop_with_position_hold` shutdown-deadline semantics; `evaluate_max_retries` as a loop invariant; `CloseType` attribution on every closure | The v1 Cython strategy framework; global `AllConnectorSettings` reached from inside domain models; `ExecutorFilter` as a query language growing inside a config object; hand-written per-venue connectors as the *default* integration path; the separate TypeScript Gateway service | **Low–Medium** — the pattern is safe; the hazard is executor proliferation (Hummingbot has eight) diluting testing effort. Start with two | **Medium** — one `PositionExecutor` done properly is most of the value | **P0** (action vocabulary, budget checker), **P1** (position executor, shutdown semantics) |
| 4 | **CCXT** | The `ExchangeError` vs `OperationFailed` split — the distinction that determines whether a retry is safe | The four-valued capability map (`true`/`false`/`undefined`/`'emulated'`); deterministic-refusal vs unknown-outcome error taxonomy; `info: any` preserving the raw payload on every normalized structure; `precision` + `limits` reaching the risk engine; weighted-cost leaky-bucket and rolling-window throttlers; nonce-gated order book snapshot/delta reconciliation; deduplicating cache structures (`ArrayCache`, `ArrayCacheByTimestamp`) | The transpiled-TypeScript authoring model and its `//@ts-nocheck` style; `Order.status`'s three states as an internal model; implicit method generation from endpoint config; trusting the normalization over `info`; assuming venues behave uniformly | **Medium** — CCXT is our fastest path to venue breadth and simultaneously our largest source of semantic drift. Every venue needs conformance tests and a quirks entry | **Low** to consume, **Medium** to wrap correctly | **P0** (error taxonomy, throttler, adapter) |
| 5 | **VectorBT** | Friction modeled as first-class broadcastable parameters — including `reject_prob` and a `val_price` separate from execution price | The `log_dt` record shape (pre-state + request + post-state + result + `res_status_info`) as the audit row for "every trade must be explainable"; `RollingSplitter`/`ExpandingSplitter` producing index ranges so walk-forward is a dimension not a loop; `ConflictMode` / `DirectionConflictMode` / `CallSeqType` making bar-level ambiguity explicit and measurable; risk-adjusted metric library | Vectorized simulation as the *only* engine (it cannot express resting, partially-filled, amended orders); accessor/metaclass machinery; 45-parameter function signatures; Numba as a core-domain dependency; **and note the licence** — Apache 2.0 *with Commons Clause*, which is not OSI open source: learn from it, do not vendor it | **Medium** — the real hazard is treating a fast vectorized sweep as evidence. It is a *search* tool; every survivor must be re-confirmed on the event-driven engine | **Medium** — we implement our own sweep engine over our own event engine rather than adopting the library | **P2** |
| 6 | **TradingAgents** | Two-phase memory: decisions logged `pending` at t0, resolved with realized outcome and reflection at t1, and **only resolved entries are ever re-injected into a prompt** | The pending/resolved decision journal as a leakage-free feedback loop; typed structured output at every agent hand-off with `render_*` back to a stable shape; deterministic parsing of your own schema (never LLM-parses-LLM); tool-differentiated agent roles (capability separation, not prompt separation); hard-counter debate termination; deterministic ground-truth snapshots that anchor numeric claims; checkpoint keys that fold in graph *shape*; the declarative model-capability table; quick/deep two-tier model routing | Prose blobs as the inter-agent contract; equity-market assumptions (SPY alpha, insider transactions, balance sheets, market hours); serial analyst execution; regex-parsed markdown as the memory substrate | **Medium–High** — this is the only borrowed component with an LLM in the loop. Contained by construction: the AI plane cannot emit a trading command, only a proposal that a deterministic compiler must accept | **Medium–High** — the graph is straightforward; the cost/latency/nondeterminism budget and the evaluation harness are not | **P2** (journal + provider layer), **P3** (multi-agent debate) |
| 7 | **Backtrader** | `Sizer` as a first-class component — signal generation and position sizing are different problems with different failure modes | Sizer/Strategy/Broker/Analyzer/Observer as orthogonal pluggable roles; `Analyzer` computing metrics by *observing* the same notifications rather than by the measured thing computing its own stats; `CommInfoBase` distinguishing stock-like (cash outlay = size × price) from futures-like (margin + multiplier) economics — crypto perps are futures-like; `fillers.py` capping fills at a fraction of bar volume (`BarPointPerc`); explicit warm-up via `prenext`/`nextstart`; `add_order_history` for accounting conformance tests | The whole metaclass system (`MetaParams`, `with_metaclass`); the `lines` structure with `[0]` = now and `[-1]` = previous and runtime-synthesised `self.dataX_Y` attributes; single-process single-threaded design; its live-trading stores | **Very Low** — these are decomposition principles, adopted as our own code | **Low** — mostly a matter of drawing boundaries correctly at design time | **P1** |
| 8 | **Lumibot** | A Broker port small enough to actually implement — ~12 abstract methods — with the backtest engine as just another implementation | The minimal `Broker` ABC and `BacktestingBroker(Broker)`; **wiring-time coherence validation** (a live data source paired with a backtesting broker raises at construction); `on_bot_crash` / `on_abrupt_closing` lifecycle hooks; capability restriction by phase (order-mutation APIs physically blocked during preparation-only lifecycles); uniform `@lifecycle_method` instrumentation; a small explicit domain vocabulary (`Asset`, `Bars`, `Order`, `Position`, `TradingFee`) | The `Broker` god-class (telemetry + cash events + corporate actions + calendars + LRU caches + cleanup policies + streams + parsing in one base class); the 15-module backtesting-class explosion including `_pandas`/`_polars` twins; equity/options market-hours logic as the default cadence; import-time environment-variable credential loading | **Low** | **Low** | **P1** |
| 9 | **FinRL** | The environment as an enforcement boundary — the agent's action is clipped to what is holdable and affordable, and a turbulence gate overrides the policy entirely | Environment/engine re-derives what *actually* executed rather than trusting the requested action; a systemic regime override that liquidates regardless of what the model wants, calibrated from **in-sample data only** (90th percentile of training turbulence); train/validate/trade as three disjoint windows with model selection on validation only; `DRLEnsembleAgent` — train N models, select by out-of-sample validation metric, deploy for one window, carry portfolio state across handovers; a library-agnostic agent facade | The environment god-class (simulator + risk + accounting + costs + reward + logging + plotting in one object); array-index state addressing (`self.state[index + 2*self.stock_dim + 1]`); reward as raw PnL (trains for unbounded risk); CSV files as the inter-component interface; RL as the primary decision-maker at all | **High** — RL is sample-inefficient, brittle under distribution shift, and near-impossible to explain per trade. The *containment pattern* is P1; RL itself is optional and advisory-only | **High** for RL; **Low** for the containment pattern and the ensemble-selection loop | **P1** (containment pattern, walk-forward model selection), **P3** (RL as one advisory signal) |

---

## Priority-ordered build sequence

Each phase is gated: the exit criteria must hold before the next phase starts.

### P0 — Foundation

Nothing above this layer can be trusted until it is right.

| Component | Primary source | Why it is P0 |
|---|---|---|
| Domain model (`Instrument`, `Price`, `Quantity`, `Order`, `Fill`, `Position`, `Account`) with fail-fast construction | Nautilus | Every other component's correctness is downstream of these types |
| `Clock` port (`TestClock` / `LiveClock`) | Nautilus | Backtest/live parity is impossible without it, and retrofitting it is a full-codebase rewrite |
| `MessageBus` + `EventStore` + `Cache` as write-through projection | Nautilus | The audit trail and the recovery path both derive from this |
| Order state machine (exhaustive transition table, `Result`-returning) | Nautilus | Every reconciliation decision reads from it |
| `RiskEngine` as a mandatory topology hop; `TradingState`; `OrderDenied` as a published event | Nautilus | Retrofitting a mandatory gate onto a system that grew without one does not work |
| Venue port + CCXT adapter + `VenueCapabilities` quirks table | CCXT + Freqtrade | Breadth without semantic drift |
| Error taxonomy: deterministic-refusal vs unknown-outcome | CCXT | Determines every retry and reconciliation decision in the system |
| Weighted throttler (leaky bucket + rolling window) | CCXT | A rate-limit ban is an outage |
| `SimulatedVenue` behind the same port, fills walked against real book depth | Freqtrade + Lumibot | Paper trading must not be a second code path |
| Decision vocabulary: `TradeIntent` / `ExecutorAction` | Hummingbot | The containment boundary must exist before anything is placed behind it |
| Batch pre-trade validation with incremental collateral locking | Hummingbot | Approving N individually-affordable orders that collectively over-allocate is a day-one bug |

**Exit criteria.** A hand-written strategy runs identically under `Backtest`, `Paper`, and a
`Live` connection to a testnet, with byte-identical decision logs given identical inputs; every
order is traceable end to end in the event store; the risk engine cannot be bypassed by any
public API.

### P1 — Credible paper trading

| Component | Primary source |
|---|---|
| `PositionExecutor` with stop / trailing / take-profit / time-limit barriers on its own loop | Hummingbot |
| `force_stop_with_position_hold` shutdown-deadline path; `CloseType` attribution | Hummingbot |
| Startup + continuous reconciliation; in-flight timeout resolution; deterministic synthetic IDs | Nautilus |
| `Sizer` as a separate component; `CommissionModel` with perp/funding economics | Backtrader |
| `Protection` plugins returning time-boxed `(lock, until, reason)`; `PositionLocks` | Freqtrade |
| `Analyzer`/observer metrics layer | Backtrader |
| Crash and abrupt-close lifecycle hooks; wiring-time environment coherence checks | Lumibot |
| Action clipping — the engine re-derives what executed | FinRL |
| Kill switch with graduated states and an operator console | Nautilus + Freqtrade |

**Exit criteria.** Thirty days continuous paper trading with zero unreconciled state, zero
unexplained positions, and a full decision→order→fill→PnL trace for every trade.

### P2 — Research quality

| Component | Primary source |
|---|---|
| `lookahead-analysis` and `recursive-analysis` as CI gates | Freqtrade |
| Walk-forward harness over index ranges (rolling + expanding) | VectorBT |
| Monte Carlo / robustness suite: fill-model sweep, execution-lag sweep, bootstrap, `CallSeqType` randomization, parameter-neighbourhood stability | VectorBT + Nautilus |
| ML pipeline where the backtest *is* the sliding retrain loop; model registry keyed by training-window end; feature-schema validation on load | Freqtrade FreqAI |
| Multi-objective selection with a low-trade-count penalty | Freqtrade |
| Train/validate/trade windows with selection on validation only; ensemble model selection | FinRL |
| Decision journal: pending → outcome-resolved, resolved-only re-injection | TradingAgents |
| LLM provider layer with a declarative capability table | TradingAgents |
| Deterministic seeded simulation of concurrency and reconciliation orderings | Nautilus DST |

**Exit criteria.** Every strategy artifact carries a bias-audit report, a walk-forward result
across ≥ 8 folds, and a robustness distribution rather than a point estimate. No result is
reportable as a single number.

### P3 — Advanced AI

| Component | Primary source |
|---|---|
| Multi-agent research graph (analysts → debate → synthesis) over crypto-native data | TradingAgents |
| Strategy *specification* generation — AI emits validated declarative specs, never code | TradingAgents + Freqtrade |
| RL as one advisory signal among several, never as the decision-maker | FinRL |
| Regime detection feeding the systemic override | FinRL turbulence |
| Hand-written low-latency connectors for the one or two venues carrying real size | Hummingbot |

**Exit criteria.** Every AI output is a proposal that a deterministic compiler accepted or
rejected, with the rejection reason logged; ablating the entire AI plane leaves a functioning,
safe system.

---

## Adoption risk register

| Risk | Source of exposure | Mitigation |
|---|---|---|
| CCXT normalizes the API but not the semantics; a venue behaves differently than the unified interface implies | CCXT | Per-venue `VenueCapabilities` table + a venue conformance test suite run against testnet before any venue is enabled; `info` retained on every record so mis-normalization is recoverable |
| A fast vectorized sweep is mistaken for evidence | VectorBT | Sweep results are *candidates* only. Promotion to paper requires re-confirmation on the event-driven engine plus a passing bias audit |
| LLM nondeterminism, cost, and latency leak into the trading path | TradingAgents | AI plane runs off the execution path on its own cadence; outputs are advisory packets with explicit TTLs; a stale or missing packet degrades the strategy to its deterministic baseline rather than blocking it |
| Executor proliferation dilutes testing | Hummingbot | Ship exactly two executors (`Position`, `TWAP`). A third requires a written justification and a full barrier-invariant test suite |
| Reconciliation complexity exceeds the team's capacity to reason about it | Nautilus | Implement the *invariants* first (order state, position quantity, ID determinism), defer bounded-history economic replay, and never fabricate PnL that cannot be proven from reports |
| Bar-based backtests overstate results by assuming unlimited fill at the touch | Backtrader + Nautilus | `liquidity_consumption=True` by default; volume-capped fillers; fill-model sweeps rather than a single model; report a distribution |
| RL policy degrades silently under distribution shift | FinRL | Advisory-only, with drift monitoring on both features and predictions, and a systemic override that does not consult the model |
| Vendored code creates a licence problem | VectorBT (Commons Clause) | No source is vendored from any reference repository. Ideas are re-implemented; every third-party dependency's licence is recorded before adoption |
| Backtest/live divergence from indicator warm-up | Freqtrade | Every feature declares `warmup_bars`; recursive analysis runs in CI and fails the build on non-convergence |
| Retrying an order after an unknown-outcome error double-submits | CCXT | `OperationFailed` never triggers a blind retry — it triggers a reconciliation query. Client order IDs are deterministic so a duplicate submit is idempotent at the venue |
