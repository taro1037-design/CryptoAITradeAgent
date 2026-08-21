# Repository Research

Reverse-engineering notes from a direct source inspection of nine reference systems.
Every claim below is grounded in a file that was read during the audit; paths are cited so
that any statement can be re-verified.

**Scope note.** This is a study of *architecture*, not of performance. Nothing here asserts,
implies, or should be read as evidence that any strategy, model, or system is profitable.
Several of these projects are excellent engineering and still make no profitability claim;
we adopt the same posture.

**Method.** Each repository was cloned at its current head and read directly — engine loops,
domain models, state machines, risk gates, test scaffolding. For each system we asked five
questions:

1. What is the *one* idea this codebase gets more right than anyone else?
2. What structural invariant makes that idea work?
3. Where does the abstraction leak, and what does the leak cost?
4. What would break if we lifted this idea into a different system?
5. What in here is a local accident of history that must **not** be copied?

---

## 1. TradingAgents

`refs/TradingAgents` — LangGraph multi-agent equity research framework.

### Graph architecture

The pipeline is an explicit `StateGraph` over a typed `AgentState`
(`tradingagents/graph/setup.py`, `agents/utils/agent_states.py`). Topology:

```
START → [analysts in sequence] → Bull ⇄ Bear → Research Manager
      → Trader → Aggressive ⇄ Conservative ⇄ Neutral → Portfolio Manager → END
```

Each analyst node is a three-node sub-cycle: `agent → tool_node → agent → clear_node`.
The `clear_node` (`create_msg_delete`) truncates the message history before handing off, so
each analyst's tool-call chatter does not leak into the next analyst's context window. This
is context hygiene as a *graph structure*, not as a prompt instruction.

**Failure mode they hit and fixed, worth learning from.** `setup.py` carries a comment on
issue #1088: conditional routers return a *speaker label string*, and a fall-through return
(from prompt drift, i18n, or a refactor of the speaker names) used to hit a missing
`path_map` entry and crash LangGraph mid-run. Their fix was to give *every* edge driven by a
shared router the *complete* path map (`DEBATE_PATH_MAP`, `RISK_ANALYSIS_PATH_MAP`). The
general lesson: **when an LLM-influenced value is used as a control-flow key, the routing
table must be total.** Any partial mapping is a latent mid-run crash.

### Analyst roles and debate

Four analysts (`market`, `social`, `news`, `fundamentals`) are *tool-differentiated*, not
merely prompt-differentiated: each gets a distinct `ToolNode` with a distinct tool list
(`graph/trading_graph.py::_create_tool_nodes`). The market analyst can reach OHLCV,
indicators, and a verification snapshot; the fundamentals analyst can reach balance sheet,
cashflow, and income statement, and *nothing else*. Role separation is enforced by capability,
which is far more robust than asking a model to stay in its lane.

Debate termination is a hard counter, not a model judgement
(`graph/conditional_logic.py`): `count >= 2 * max_debate_rounds` for the two-sided research
debate, `count >= 3 * max_risk_discuss_rounds` for the three-sided risk debate. Debate cannot
run away. This matters more than it looks: an LLM asked "are we done debating?" will
sometimes say no forever.

### Trader, risk, and portfolio manager

The chain narrows deliberately. `agents/schemas.py` encodes the narrowing in types:

- `ResearchPlan.recommendation: PortfolioRating` — 5-tier `Buy/Overweight/Hold/Underweight/Sell`
- `TraderAction` — 3-tier `Buy/Hold/Sell`, with an explicit docstring noting that nuanced
  over/underweight calls are *deferred to the Portfolio Manager*
- Portfolio Manager emits the final `PortfolioDecision`

Each stage produces a **typed, enumerated** decision, rendered back to markdown by an explicit
`render_*` helper so downstream consumers (display, memory log, saved reports) read a stable
shape regardless of which provider generated it.

`graph/signal_processing.py` is the sharpest lesson in the repo. It used to be an LLM call
that extracted the final rating from prose. It is now a deterministic regex
(`utils/rating.py::parse_rating`), and the module docstring explains why: once the PM emits
*structured* output and renders it through a known template, a second LLM call to read your
own structured output is pure cost and pure risk. **Do not use a model to parse a model when
you control the schema.**

### Memory and reflection — the standout idea

`agents/utils/memory.py` implements an append-only markdown decision log with a
**two-phase commit against reality**:

- *Phase A* (`store_decision`) — at decision time, append
  `[date | ticker | rating | pending]` plus the decision text. No LLM call. Idempotent via a
  raw-text scan for an existing pending tag on the same `(date, ticker)`.
- *Phase B* (`update_with_outcome`, driven by `trading_graph.py::_resolve_pending_entries`)
  — on a *later* run, fetch realized returns, compute alpha against a resolved benchmark, call
  `Reflector.reflect_on_final_decision`, and atomically rewrite the entry from `pending` to
  resolved with a `REFLECTION:` section appended.

The critical detail is in `get_past_context`: it filters to
`[e for e in self.load_entries() if not e.get("pending")]`. **Only outcome-resolved entries
are ever injected back into a prompt.** An unresolved decision has no lesson attached and
cannot bias a future run. This is a leakage-free feedback loop, and it is the single most
transferable idea in the repository.

The reflection prompt is deliberately budget-constrained: "exactly 2-4 sentences of plain
prose... Your output will be stored verbatim in a decision log and re-read by future analysts,
so every word must earn its place." Memory that grows without bound destroys the context
window it is meant to enrich.

Context injection is split: `n_same=5` same-ticker analyses (full detail) plus `n_cross=3`
cross-ticker *reflections only*. Specific history where it is relevant; generalized lessons
where it is not.

### Checkpoints

`graph/checkpointer.py` — per-ticker SQLite `SqliteSaver`, so concurrent tickers do not
contend on one database. `thread_id` is `sha256(TICKER:date:signature)[:16]`, and the
`signature` (`trading_graph.py::_run_signature`) folds in **every input that changes the shape
of the graph**: selected analysts, debate rounds, risk rounds, asset type.

> A resume under a different graph shape must not reuse a checkpoint built by the old shape.

This is the correct general rule for any cache key: *the key must cover the shape of the
computation, not just its inputs.* We adopt it verbatim for feature caches, model artifacts,
and backtest result caches.

### Provider abstraction and model routing

`llm_clients/` is a small ports-and-adapters layer: `BaseLLMClient` + a lazy-importing
`factory.create_llm_client` (heavy SDKs are imported only when the provider is selected, so
test collection does not require every vendor's package or API key).

`llm_clients/capabilities.py` is the piece to steal. Instead of model-name `if`-ladders
scattered through client code, there is one declarative table:

```python
@dataclass(frozen=True)
class ModelCapabilities:
    supports_tool_choice: bool
    supports_json_mode: bool
    supports_json_schema: bool
    preferred_structured_method: StructuredMethod  # function_calling|json_mode|json_schema|none
    requires_reasoning_content_roundtrip: bool = False
    requires_reasoning_split: bool = False
```

Adding a provider quirk means editing a table, not editing dispatch logic. Note the
convergence: this is structurally identical to CCXT's `has` map and Freqtrade's `_ft_has`.
Three independent systems, three different domains, same answer — **capability tables beat
conditionals at an integration boundary.**

Model routing is a two-tier split — `quick_thinking_llm` for analysts and debaters,
`deep_thinking_llm` for the Research Manager and Portfolio Manager. Cost is spent where a
decision is actually made.

### Deterministic grounding of LLM claims

`dataflows/market_data_validator.py` exists because "the market analyst is an LLM that can
confabulate exact numbers — citing a Bollinger band or a 'historically validated bounce' that
the underlying data doesn't support (#830)." The fix: compute a fixed-shape ground-truth
snapshot (latest OHLCV row on or before the analysis date, a fixed indicator set, recent
closes), expose it as a tool the analyst is *required* to call, and instruct the analyst to
treat it as the source of truth for any exact numeric claim.

Note the defensive re-filtering inside `_verified_rows`:

```python
# ``load_ohlcv`` already normalizes the Date column and filters out
# look-ahead rows, but we re-apply the cutoff defensively — this is a
# verification path, so it must not trust its input to be pre-filtered.
```

A verification path that trusts its inputs is not a verification path.

Similarly `resolve_instrument_context` performs a deterministic identity lookup once at run
start and injects it into shared state "so every agent anchors to the real company instead of
hallucinating one from the price chart (#814)."

### What NOT to borrow

- **Prose as the primary inter-agent medium.** Reports are passed between agents as markdown
  blobs in `AgentState`. It works for a human-readable research product; it is unusable as a
  machine contract. Every hand-off we care about must be typed.
- **Equity-market assumptions.** Benchmark resolution by ticker suffix, SPY alpha, insider
  transactions, balance sheets, market hours. Crypto has none of this and has funding rates,
  perpetual basis, and 24/7 sessions instead.
- **Serial analyst execution.** Analysts run in sequence because they share one message
  channel. Four independent analysts should run concurrently.
- **Markdown-file memory.** The two-phase pending/resolved *protocol* is excellent; storing it
  as regex-parsed markdown with an HTML-comment separator is a liability at volume.

---

## 2. Freqtrade

`refs/freqtrade` — production crypto trading bot, Python, CCXT-based.

### Strategy lifecycle

`freqtrade/strategy/interface.py` defines the richest strategy surface of any system audited —
roughly two dozen optional hooks over a declarative attribute block. Two distinct kinds:

**Declarative attributes** (evaluated by the framework, not the strategy):
`minimal_roi`, `stoploss`, `trailing_stop`, `trailing_stop_positive`, `can_short`,
`timeframe`, `order_types`, `order_time_in_force`, `process_only_new_candles`,
`position_adjustment_enable`, `max_entry_position_adjustment`,
`ignore_buying_expired_candle_after`, `startup_candle_count`, `protections`.

**Imperative hooks**, in lifecycle order: `bot_start` → `bot_loop_start` →
`populate_indicators` → `populate_entry_trend` / `populate_exit_trend` → `custom_stake_amount`
→ `custom_entry_price` → `confirm_trade_entry` → `adjust_entry_price` → `adjust_trade_position`
→ `custom_stoploss` / `custom_roi` / `custom_exit` → `custom_exit_price` →
`confirm_trade_exit` → `order_filled` → `leverage`.

The design principle: **the default path is fully declarative and requires no code; every
declarative decision has an imperative escape hatch.** A user writes zero Python to get a
trailing stop, and overrides `custom_stoploss` when they need something the attribute cannot
express. This graduation is worth copying exactly.

`startup_candle_count` deserves special attention — it is the strategy's declaration of how
much warm-up history its indicators need before signals are valid. It is the input to the
recursive-bias analyser below, and the thing that most commonly makes a live bot behave
differently from its backtest.

### Bias analysis — the most underrated tooling in the audit

`freqtrade/optimize/analysis/` contains two analysers that no other audited system has, and
they detect the two classes of bug that unit tests structurally cannot catch.

**`lookahead.py` — empirical lookahead detection.** Run the backtest over the full range and
record every trade. Then, for each signal, re-run the backtest with data *truncated to just
before that signal* and check whether the signal still appears
(`analyze_row` → `report_signal`). If a signal that fired with full data does not fire with
truncated data, the strategy read the future. Counters: `total_signals`,
`false_entry_signals`, `false_exit_signals`, `false_indicators`.

This is strategy-agnostic and requires no code inspection. It catches `shift(-1)`, it catches
a centred rolling window, it catches a normalisation computed over the whole series, it
catches a merge on a mis-aligned index. It would catch bugs in code you did not write.

**`recursive.py` — recursive/warm-up instability detection.** Compute indicators with
different `startup_candle_count` values and compare *the last row* across runs:

```python
base_last_row = self.full_varHolder.indicators[pair].iloc[-1]
for part in self.partial_varHolder_array:
    part_last_row = part.indicators[pair].iloc[-1]
    compare_df = base_last_row.compare(part_last_row)
```

If an indicator's most recent value depends on how much history preceded it, then live
(bounded history) and backtest (full history) will disagree — silently, forever. EMAs, RSI,
and anything with an IIR component all do this to some degree; the tool quantifies how much
and at what warm-up length it converges.

Together these are the empirical answers to "prevent lookahead bias" and "backtest/live
parity", and they are non-negotiable in our design.

### FreqAI

`freqtrade/freqai/freqai_interface.py::start_backtesting` contains the key insight:

> "for backtesting, each pair enters and then gets trained for each window along the sliding
> window defined by `train_period_days` (training window) and `backtest_period_days`
> (backtest window, i.e. window immediately following the training window). FreqAI slides the
> window and sequentially builds the backtesting results."

**The ML backtest is itself the walk-forward retraining loop.** There is no mode in which a
model is fit once on all history and evaluated on that same history. The backtest measures the
same *process* that runs live: fit on window N, predict window N+1, slide, refit. Models are
keyed by `timestamp_model_id = int(tr_train.stopts)` — a model artifact is identified by the
end of its training window, which makes "which model made this prediction" answerable
after the fact.

`define_data_pipeline` / `define_label_pipeline` keep feature and label transforms as
`Pipeline` objects fitted on train and applied to test — the scaler cannot see the test
window. `check_if_feature_list_matches_strategy` refuses to load a model whose feature schema
does not match the strategy's current features, which is exactly the guard that stops a stale
artifact from silently producing garbage after a feature refactor.

`data_drawer.py` is the model registry and prediction store; `fit_live_predictions` maintains
live prediction distributions for drift monitoring. `inference_timer` and `train_timer`
instrument latency separately — inference latency is an execution-path concern, training
latency is a scheduling concern.

`track_current_candle` handles a subtle correctness issue: if the data drawer's latest candle
has advanced past FreqAI's, cached correlated dataframes are stale and must be refreshed.
Cache invalidation keyed to the data clock, not to wall time.

### Hyperoptimization

`freqtrade/optimize/hyperopt_loss/` ships thirteen objective functions. The list itself is the
argument: `sharpe`, `sortino`, `calmar`, `max_drawdown`, `max_drawdown_relative`,
`max_drawdown_per_pair`, `profit_drawdown`, `short_trade_dur`, `expectancy`, `multi_metric`,
and — pointedly — `onlyprofit`, which exists mainly as the thing not to use.

`hyperopt_loss_multi_metric.py` composes log-profit-factor, log-expectancy, log-winrate, a
drawdown penalty (`DRAWDOWN_MULT = 0.055`, "smaller numbers penalize drawdowns more severely"),
and a **trade-count penalty** below `TARGET_TRADE_AMOUNT = 50`. That last term is the honest
one: an optimizer left alone will find a parameter set with four trades and a spectacular
Sharpe. Penalising low trade counts is a direct defence against overfitting to noise.

`hyperopt_epoch_filters.py` and `backtest_caching.py` round this out; the caching layer hashes
the strategy + config into the result key.

### Dry-run — the correct paper-trading architecture

Dry-run is implemented **at the exchange adapter boundary**, not as a parallel code path.
`freqtrade/exchange/exchange.py::create_order` branches on `self._config["dry_run"]` at the
last possible moment and calls `create_dry_run_order` instead of the CCXT call. Everything
above that line — strategy, protections, wallets, persistence, RPC, telemetry — is byte-identical.

The simulation is not naive:

- `_dry_is_price_crossed` fetches the **real live L2 order book** and checks whether the limit
  price is actually crossed by the current best bid/ask.
- `get_dry_market_fill_price` **walks the real order book levels**, accumulating
  `filled_value` until the order size is consumed, and returns the volume-weighted average —
  then clamps to `worst_rate` as a slippage cap. Slippage comes from observed depth, not a
  constant.
- `add_dry_order_fee` applies `maker` or `taker` fees depending on how the fill occurred.
- Stop orders that would trigger immediately raise `InvalidOrderException`, mirroring the
  venue's own rejection.

**Paper trading is a simulated venue behind the same port as the live venue, fed by real live
market data.** That is the design, and it is right.

### Exchange integration: `_ft_has`

`freqtrade/exchange/exchange_types.py::FtHas` plus `_ft_has_default` is a second capability
layer stacked on top of CCXT's `has`. CCXT tells you *whether a method exists*. `_ft_has`
tells you *how the venue actually behaves*:

`ohlcv_partial_candle` (is the last candle still forming?), `ohlcv_volume_currency`
(`"base"` or `"quote"` — getting this wrong silently corrupts every volume-based signal),
`ohlcv_has_history`, `trades_pagination` (`"time"` vs `"id"`), `l2_limit_range`,
`stoploss_blocks_assets`, `stoploss_query_requires_stop_flag`, `order_props_in_contracts`,
`balance_includes_unrealized_pnl`, `marketOrderRequiresPrice`, `fetch_orders_limit_minutes`,
`ws_enabled`, and `exchange_has_overrides` — a dictionary that *overrides CCXT's own `has`*
where CCXT is wrong.

**The lesson: CCXT normalizes the API surface but not the semantics.** Any serious
multi-venue system needs its own quirks table on top. That table is where venue-specific
knowledge should live — declarative, reviewable, testable — rather than smeared through
adapter code.

### Risk controls: protections

`freqtrade/plugins/protections/` — `IProtection` ABC with `has_global_stop` /
`has_local_stop` flags, `global_stop()` and `stop_per_pair()` returning
`ProtectionReturn(lock: bool, until: datetime, reason: str, lock_side: str)`.

Implementations: `StoplossGuard` (N stoplosses in a window → lock), `MaxDrawdown`
(drawdown over a window → lock), `LowProfitPairs`, `CooldownPeriod`.

The output is a **time-boxed lock with a reason**, persisted through
`persistence/pairlock_middleware.py::PairLocks` (`lock_pair`, `is_pair_locked`,
`is_global_lock`, `unlock_reason`). This is much better than a boolean kill switch: the system
degrades for a bounded, auditable interval and recovers on its own.

`MaxDrawdown._max_drawdown` has an instructive detail — in `equity` mode it sums
`profit_before_window` from *all* closed trades before the window to reconstruct
`actual_starting_balance`, rather than computing drawdown on the windowed trades in isolation.
Windowed risk metrics need the pre-window state or they are wrong.

### Persistence and operations

SQLAlchemy models (`Trade`, `Order`, `PairLock`) with `LocalTrade` as an in-memory mirror used
by backtesting — the same query surface (`Trade.get_trades_proxy`) serves both the live DB and
the backtest, so protections written once run in both.

`freqtrade/commands/` provides the operational surface: `trade`, `backtesting`,
`backtesting-analysis`, `hyperopt`, `hyperopt-show`, `edge`, `download-data`, `list-pairs`,
`plot-dataframe`, `lookahead-analysis`, `recursive-analysis`, `webserver`,
`convert-data`, `show-trades`, `strategy-updater`. Operability is a first-class deliverable,
not an afterthought.

### What NOT to borrow

- **The pandas-DataFrame-as-strategy-API.** `populate_indicators(dataframe, metadata)` with
  string column conventions (`'enter_long'`, `'exit_short'`) is untyped, easy to get wrong,
  and it is the very thing that makes the lookahead analyser necessary. We take the analyser
  and reject the API that requires it.
- **`process_only_new_candles` semantics.** Candle-close-only evaluation is a real constraint
  that shapes the whole bot. We want event-driven evaluation with bar aggregation as one
  possible trigger among several.
- **Single-process, single-strategy deployment.** One bot instance runs one strategy against
  one exchange account.
- **`_ft_has` as a raw dict.** Right idea, weak typing. Ours should be a frozen dataclass with
  per-field provenance.

---

## 3. Hummingbot

`refs/hummingbot` — market-making and algorithmic execution framework, Python.

### Controller / Executor separation — the core idea

`hummingbot/strategy_v2/` splits strategy into two layers that never touch each other's
concerns:

**Controllers** (`controllers/controller_base.py`) decide *what should exist*. A controller's
entire output is a list of declarative `ExecutorAction` objects pushed onto an
`asyncio.Queue`:

```python
async def control_task(self):
    if self.market_data_provider.ready and self.executors_update_event.is_set():
        await self.update_processed_data()
        executor_actions = self.determine_executor_actions()
        if len(executor_actions) > 0:
            await self.send_actions(executor_actions)
```

**A controller never places an order.** It has no order API. `models/executor_actions.py`
defines the complete vocabulary: `CreateExecutorAction(executor_config)`,
`StopExecutorAction(executor_id, keep_position)`, `StoreExecutorAction(executor_id)`. Three
verbs. That is the entire controller→execution contract.

**Executors** (`executors/executor_base.py` and subclasses) decide *how*. Each executor owns
the full lifecycle of exactly one trading construct: `PositionExecutor`, `DCAExecutor`,
`GridExecutor`, `TWAPExecutor`, `ArbitrageExecutor`, `XEMMExecutor`, `OrderExecutor`,
`LPExecutor`.

This is the cleanest available answer to "AI proposes, deterministic systems execute" — and
notably it was designed for a purpose that has nothing to do with AI. The boundary is good
because it is a *good boundary*, and it happens to also be the right place to put an AI
containment wall.

### Position executor: barriers as an autonomous state machine

`executors/position_executor/position_executor.py::control_barriers` runs on every tick of the
executor's own loop, in strict priority order, with a re-check of status between each:

```python
def control_barriers(self):
    if self._open_order and self._open_order.is_filled and \
       self.open_filled_amount >= self.trading_rules.min_order_size and \
       self.open_filled_amount_quote >= self.trading_rules.min_notional_size:
        self.control_stop_loss()
        if self.status != RunnableStatus.RUNNING: return
        self.control_trailing_stop()
        if self.status != RunnableStatus.RUNNING: return
        self.control_take_profit()
        if self.status != RunnableStatus.RUNNING: return
    self.control_time_limit()
```

Two things matter. First, **the barriers belong to the position, not to the strategy.** If the
controller stalls, crashes, or is starved, the executor keeps enforcing its own stop loss.
Second, the guard clause: barriers only engage once the fill exceeds `min_order_size` *and*
`min_notional_size` — a dust position cannot be exited and must not be treated as if it can.

`RunnableStatus` (`NOT_STARTED → RUNNING → SHUTTING_DOWN → TERMINATED`) plus `CloseType`
(`TAKE_PROFIT`, `STOP_LOSS`, `TIME_LIMIT`, `TRAILING_STOP`, `EARLY_STOP`, `FAILED`,
`POSITION_HOLD`, `INSUFFICIENT_BALANCE`) means every position closure carries a machine-readable
cause. Attribution is free.

### Shutdown under deadline

`ExecutorBase.force_stop_with_position_hold` is the best-considered shutdown path in the audit:

> "This is the shutdown-deadline fallback. A normal shutdown lets the control loop finish its
> close/unwind asynchronously; when the orchestrator's budget expires the loop is about to
> lose its market registrations, so the only safe move is to stop synchronously and hand any
> residual exposure to the position store for recovery on the next start. Executors with
> nothing executed are closed as FAILED so the abnormal end stays visible."

Best-effort cancel (wrapped so that a cancel failure still permits the rest), snapshot residual
exposure via `_collect_held_position_orders` (explicitly synchronous — "no awaiting, no extra
control-loop ticks"), mark `POSITION_HOLD` if there is exposure and `FAILED` if there is not.

**Exposure survives the process; the abnormal termination stays visible.** Most systems get
exactly one of those two right.

`evaluate_max_retries` runs after *every* control task and terminates the executor as `FAILED`
past `_max_retries` — bounded retry as a loop invariant rather than as scattered try/except.

### Pre-trade validation with collateral locking

`hummingbot/connector/budget_checker.py` + `core/data_type/order_candidate.py`.
`OrderCandidate` computes the *full* balance-sheet impact of a hypothetical order: order
collateral, percent-fee collateral, fixed-fee collaterals, potential returns. Its class
docstring opens with "WARNING: Do not use this class for sizing. Instead, use the
`BudgetChecker`" — a separation-of-concerns warning written directly into the type.

`BudgetChecker.adjust_candidates` validates a *batch* and locks collateral incrementally:

```python
def adjust_candidate_and_lock_available_collateral(self, order_candidate, all_or_none=True):
    adjusted_candidate = self.adjust_candidate(order_candidate, all_or_none)
    self._lock_available_collateral(adjusted_candidate)
    return adjusted_candidate
```

Each approved candidate reduces the balance visible to the next. Without this, N orders that
each individually fit will be approved and collectively over-allocate. `all_or_none` chooses
between scaling an order down (`_scale_order`) and zeroing it — a policy decision made explicit
rather than assumed. Every batch risk check we write must lock incrementally.

### Exchange connectors

`hummingbot/connector/` — hand-written per-venue connectors with `web_utils`, `*_auth`,
`*_api_order_book_data_source`, `*_api_user_stream_data_source`, `*_order_book`. Far more code
per venue than CCXT, and correspondingly better latency and WS-semantics fidelity.
`InFlightOrder` tracks orders whose venue acknowledgement has not yet arrived.

The trade-off is stark and worth stating: **CCXT gives you 100+ venues at 80% semantic
fidelity; a hand-written connector gives you one venue at 99%.** These are different products.
A research and paper-trading platform wants breadth; a latency-sensitive market maker wants
depth. Our design uses CCXT breadth by default with a documented path to hand-written depth
for whichever one or two venues eventually carry real size.

### Paper trading

Hummingbot's paper trade mode is a wrapper connector over live market data with an internal
matching engine. Same conclusion as Freqtrade: the substitution happens at the connector port.

### AI / agent execution separation

Hummingbot's design *predates* the LLM era and nonetheless produces exactly the containment
we need. The queue-of-declarative-actions between decision and execution means an AI can be
dropped in as a controller with no new safety machinery: it can only emit the same three
verbs, and every verb is validated by the orchestrator and the executor's own trading rules
before touching a venue.

### What NOT to borrow

- **The v1 strategy framework.** Hummingbot carries both `strategy/` (v1, Cython, inheritance
  heavy) and `strategy_v2/`. Only v2 is interesting; v1 is what v2 was written to escape.
- **Cython in the hot path** unless profiling proves the need.
- **The global `AllConnectorSettings` singleton**, reached from inside domain models
  (`ConnectorPair.is_amm_connector`). Domain types should not consult global configuration.
- **`ExecutorFilter`'s breadth.** A filter object with `connector_names`, `trading_pairs`,
  `executor_types`, `sides`, `is_active`, `min_pnl_pct`, `max_pnl_pct`, `min_timestamp` is a
  query language growing inside a config object. Ours should be a real query over a real store.
- **Per-venue Gateway for DEX access** — a separate TypeScript service is a large operational
  commitment.

---

## 4. NautilusTrader

`refs/nautilus_trader` — Rust core with Python bindings; the most rigorously engineered system
in the audit, and the primary structural reference for our design.

### Stated design philosophy

`docs/concepts/architecture.md` names it explicitly: domain-driven design, event-driven
architecture, messaging patterns, ports and adapters, crash-only design. Quality attributes in
declared priority order:

> Reliability · Performance · Modularity · Testability · Maintainability · Deployability

**Reliability first, performance second.** For a system that moves money that ordering is
correct, and it is worth writing down because the default engineering instinct inverts it.

### Assurance-driven engineering

> "Identify high-impact components, including core domain types and risk and execution flows,
> and state their invariants in plain language. Codify those invariants as executable checks
> (unit tests, property tests, fuzzers, and static assertions) that run in CI."

Critically: *"This approach gives high-stakes flows additional scrutiny without applying the
same assurance cost to every path."* Assurance is a budget spent where it pays. We adopt the
tiering directly in `TESTING_STRATEGY.md`.

### Fail-fast and crash-only

> "NautilusTrader prioritizes data integrity over availability for trading operations."

Panics for: arithmetic overflow in timestamps/prices/quantities, NaN or infinity in
deserialized market data, negative values where only positive is valid, malformed price and
timestamp parsing. `Result`/`Option` for: network and I/O errors, business-logic validation
(order constraints, risk limits), user input.

The rationale is explicit about consequences: "one incorrect price, timestamp, or quantity can
propagate into incorrect position sizing... orders placed at incorrect prices... backtests
producing misleading results... silent financial losses."

Crash-only design: release builds set `panic = "abort"`; an external supervisor owns restart
policy; recovery runs through the *normal* startup path rather than a separate crash entry
point ("ordinary startup and focused recovery tests exercise the same initialization flow" —
so the recovery path cannot rot). And the sharpest line for our purposes:

> "Venue commands are not generally safe to retry blindly; execution reconciliation handles
> that boundary."

### The kernel and the containment structure

```
data_clients ──► DataEngine ──► Cache
                     └────────► MessageBus ──► Trader (actors, strategies, algorithms)
                                                  │
                                                  ▼
                                             RiskEngine ──► ExecutionEngine ◄──► exec_clients
                                                  ▲              │
                                             Portfolio ◄─────────┘ (events via bus)
```

The structural fact that matters: **the strategy emits trading commands onto the bus; the
RiskEngine is the only consumer of that endpoint; the ExecutionEngine only accepts commands
published by the RiskEngine.** Risk is not a function a well-behaved strategy calls. It is a
mandatory hop in the message topology. There is no reference a strategy could hold that would
let it skip the gate.

This is the single most important architectural decision we inherit.

### RiskEngine

`crates/risk/src/engine/mod.rs::handle_submit_order` — the ordered gate:

1. `config.bypass` short-circuit (test/backtest only, and it is explicit rather than implied)
2. Order must exist in cache
3. Reduce-only validation: `order.would_reduce_only(pos_side, pos_quantity)`, else
   `ReduceOnlyWouldIncreasePosition`; position must exist, else `PositionNotFound`
4. Instrument must exist, else `InstrumentNotFound`
5. `check_order` → price validity, quantity validity, precision
6. `check_orders_risk` → notional limits, account balance, `MAX_NOTIONAL_PER_ORDER`
7. `execution_gateway` → trading-state check and rate throttling

Every rejection path produces a typed `OrderDeniedReason` and a published `OrderDenied` event.
**Denial is an event, not a return code** — it is observable, persisted, and replayable.

`TradingState` is the kill-switch primitive, and it is three-valued:

- `Active` — normal
- `Reducing` — an order is denied if it would *increase* net exposure
  (`order.is_buy() && portfolio.is_net_long(instrument)` → deny `TradingStateReducing`)
- `Halted` — all submissions denied with `TradingHalted`

`Reducing` is the important one. A binary halt strands open positions with no way to close
them, which is often *more* dangerous than the condition that triggered the halt. A three-state
machine lets the system de-risk gracefully. We adopt this, and extend it.

Rate limits (`max_order_submit_rate`, `MAX_ORDER_MODIFY_RATE`) live in the risk engine rather
than the adapter, because throttling is a risk control before it is a networking concern — a
strategy in a hot loop is a risk event.

### Order state machine

`crates/model/src/orders/mod.rs` — "Orders are event sourced. `OrderCore::apply` validates the
status transition." The transition function is an exhaustive `(status, event) → status` match
returning `Result`, with `OrderError::InvalidStateTransition` for anything unlisted.

States: `Initialized, Denied, Emulated, Released, Submitted, Accepted, Rejected, Canceled,
Expired, Triggered, PendingUpdate, PendingCancel, PartiallyFilled, Filled`.

Two details reward attention. First, the table encodes *observed venue misbehaviour* rather
than idealised behaviour:

```rust
(Self::PendingUpdate, OrderEventAny::Submitted(_)) => Self::PendingUpdate,  // Real world possibility
(Self::PendingUpdate, OrderEventAny::PendingUpdate(_)) => Self::PendingUpdate,  // Allow multiple requests
(Self::PendingUpdate, OrderEventAny::ModifyRejected(_)) => Self::PendingUpdate,  // restore previous_status
```

Second, `Emulated` / `Released` model orders the *system* holds locally and releases to the
venue on a trigger — local stop orders that never expose intent to the venue.

### Execution reconciliation

`docs/concepts/reconciliation.md` is the most valuable single document in the audit for
operating against real venues.

> "Only the `LiveExecutionEngine` performs reconciliation, since backtesting controls both
> sides."

**Startup reconciliation** — three adapter calls produce an `ExecutionMassStatus`:
`generate_order_status_reports`, `generate_fill_reports`,
`generate_position_status_reports`. Then: deduplicate (log warnings) → order reconciliation
(generate events to move cached orders to reported state) → fill reconciliation (infer missing
`OrderFilled`, verify with tolerance-based price and commission comparison) → position
reconciliation (compare net position per instrument, generate synthetic
`strategy_id=EXTERNAL, tag=RECONCILIATION` orders to close any gap).

The synthetic-order price hierarchy is a model of careful degradation:
calculated reconciliation price (targets the correct average) → market mid → current position
average → `MARKET` order as last resort. LIMIT where a price can be determined, "to preserve
PnL accuracy."

**The mass-status history contract.** `lookback_start=None` means the adapter has *not*
declared a lower bound; `lookback_start=Some(ts)` means history excludes activity before `ts`;
`reports_complete=true` means every source completed. An adapter may return authoritative
active orders while marking the mass status incomplete, so the engine can recover the orders
without treating partial history as proof of position economics. **Adapters declare the
epistemic status of what they return.**

**Evidence-gated economics** — the invariant we care most about:

> "Incomplete or ambiguous bounded history therefore does not claim to reconstruct historical
> average entry price or realized PnL. It recovers the order record and leaves unsupported
> historical economics unapplied."

The system will recover *what it can prove* and explicitly decline to fabricate the rest. Most
systems silently guess.

**ID determinism** — "synthetic `trade_id` and `venue_order_id` values are deterministic
functions of the logical event, so replay deduplicates them across restarts." This is the
answer to duplicated events: make synthetic identity a pure function of content, and
duplication becomes idempotence.

**Runtime reconciliation** runs continuously after startup: in-flight timeout monitoring, open
order polling, position polling, own-order-book auditing against the venue's public book. The
in-flight timeout resolution table is explicit — `SUBMITTED` → `REJECTED`
("no acceptance was received before the retry limit"), `PENDING_UPDATE` → `CANCELED`,
`PENDING_CANCEL` → `CANCELED` — and it deliberately does *not* over-claim:

> "A missing open-order report does not by itself prove a pending modify or cancel outcome, so
> the consistency checks below leave those states unresolved until another check can determine
> the venue state."

`open_check_threshold_ms` guards against false positives from in-flight races.
`reconciliation_startup_delay_secs` gives the system time to stabilise before periodic checks
begin.

### Event sourcing

`docs/concepts/event_sourcing.md`:

> - The event store is the durable authority for state-affecting history.
> - The cache is a write-through projection, not the source of truth.
> - Market data stays in the data catalog; the event store records the messages that affect state.
> - External I/O becomes replayable only when Nautilus captures it as commands, raw reports, or
>   other state-affecting inputs.

Capture happens at the message-bus dispatch boundary, so the tap sees every state-affecting
message by construction rather than by remembering to log. Captured: execution commands, data
subscription commands, fired time events, generated order/position/account events, **raw venue
execution reports before reconciliation synthesizes derived events**, reconciliation outputs,
run lifecycle entries.

Capturing raw reports *and* derived events is what makes reconciliation auditable — you can
re-derive and compare. Run/`seq`/high-watermark/snapshot-anchor semantics support
snapshot-anchored recovery (restore snapshot, replay the tail) rather than replaying all
history.

`Cache` answers "what is true now"; the event store answers "how did we get here." Two
questions, two stores, no confusion between them.

### Deterministic simulation testing

`docs/concepts/dst.md`. Seed-controlled runtime via `madsim` substitution of `tokio`
primitives (`time`, `task`, `runtime`, `signal`) under a `simulation` cargo feature:

> "Two runs with the same seed, binary, configuration, and platform produce identical
> observable behavior. Record a failing seed to replay the same execution."

Targets: channel wakeup ordering, drain races during shutdown, startup sequencing,
**reconciliation ordering**, recovery-path correctness. Varying the seed explores
interleavings; reusing it replays one. Static checks reject banned patterns (`SystemTime::now`,
unseeded RNG) on the DST path rather than relying on reviewer attention. Every fallback to real
time or unseeded randomness is documented as out of scope.

And a governance note we should imitate: *"A change to this document is a contract change for
those consumers and should be reviewed as one."* Determinism is an API.

### Backtest fill models

`docs/concepts/backtesting/fill-models.md` opens with the honest premise:

> "Historical data cannot show how a simulated order would have interacted with other market
> participants."

So the assumption becomes a pluggable, seeded component: `DefaultFillModel`,
`BestPriceFillModel`, `OneTickSlippageFillModel`, `ProbabilisticFillModel`, `TwoTierFillModel`,
`ThreeTierFillModel`, `LimitOrderPartialFillModel`, `SizeAwareFillModel`,
`CompetitionAwareFillModel`, `VolumeSensitiveFillModel`, `MarketHoursFillModel`.

With L2/L3 the recorded book supplies levels and `prob_slippage` does not apply. With L1
(including books built from bars) `prob_fill_on_limit` and `prob_slippage` both apply and a
successful slippage draw moves the fill one tick against you. `random_seed` makes draws
reproducible.

The warning box is the part most backtests get wrong:

> "Historical order book data remains immutable after a fill. With
> `liquidity_consumption=False`, the same displayed size can support more than one simulated
> order in an iteration."

Without `liquidity_consumption=True`, a backtest can fill unlimited size against the same
displayed depth. **A backtest result is meaningless without its fill-model configuration
attached**, and a single fill model gives a point estimate where a distribution is required.

### Environment contexts and parity

- `Backtest` — historical data, simulated execution
- `Sandbox` — real-time data, simulated execution
- `Live` — real-time data, live venue connections

All three share the `NautilusKernel` — the same cache, portfolio, engines, trader, and
messaging. **Research/live parity is achieved by construction, not by discipline.** The `Clock`
abstraction (`TestClock` / `LiveClock`) is what makes it possible: strategy code never reads
wall time.

### What NOT to borrow

- **Rust + Cython + PyO3 for a first implementation.** The performance is real and the cost is
  real; a research and paper-trading platform does not start there.
- **`panic = "abort"` as a Python idiom.** The *intent* (never continue on corrupted state)
  transfers; the mechanism does not. Python needs an explicit supervisor and an explicit
  `HALT` transition.
- **The full adapter surface** (`generate_order_status_reports` +
  `generate_fill_reports` + `generate_position_status_reports` + instrument provider +
  data client + exec client + WS + REST per venue) for every venue on day one.
- **The complete order-type matrix** (trailing stop limit, market-if-touched,
  limit-if-touched, order lists, contingency types) before there is a strategy that needs it.

---

## 5. CCXT

`refs/ccxt` — unified exchange API across 100+ venues; TypeScript source transpiled to
Python/PHP/C#/Go.

### The `has` capability map

`ts/src/base/Exchange.ts` around line 2821 — several hundred boolean-ish flags per exchange.
The vocabulary is **four-valued**, and the distinctions are load-bearing:

- `true` — implemented and supported
- `false` — explicitly not supported by this venue
- `undefined` — unknown / not implemented in the adapter
- `'emulated'` — **synthesized client-side**, e.g. `editOrder` implemented as cancel + create

`'emulated'` is the one to internalise. An emulated `editOrder` is *not atomic*: between the
cancel and the create, the order does not exist and the market can move. A caller that treats
`has['editOrder']` as a boolean will write code that is correct on venues with native amend and
subtly wrong everywhere else. Capability flags must carry semantics, not just availability.

The `*Ws` parallel namespace (`createOrderWs`, `cancelOrderWs`, `fetchBalanceWs`, ...) is a
second axis: REST and WS support are independent per method.

### Market and order normalization

`ts/src/base/types.ts`. `MarketInterface` normalizes: `id`/`symbol` (venue-native vs unified),
`base`/`quote`/`settle` with `*Id` counterparts, type flags (`spot`/`margin`/`swap`/`future`/
`option`/`contract`/`linear`/`inverse`), `contractSize`, `expiry`, `strike`, `optionType`,
`taker`/`maker`, `precision`, and `limits: {amount, cost, leverage, price, market}` as
`MinMax` pairs.

`precision` and `limits` are the two that must reach the risk engine. An order that violates
`limits.amount.min` or `precision.price` is rejected by the venue; discovering that at submit
time wastes a round trip and pollutes the order log with avoidable rejections.

Every normalized structure carries `info: any` — "the original decoded JSON as is."
**Normalization never destroys the source.** When the normalization is wrong (and it will be),
the raw payload is still there to re-derive from. We make this mandatory on every ingested
record.

The `Order` interface exposes a deliberate weakness: `status: 'open' | 'closed' | 'canceled'`.
Three states. Compare Nautilus's fourteen. CCXT flattens the lifecycle to the lowest common
denominator across 100+ venues, which is the right call for CCXT and the wrong call for us —
it cannot distinguish "submitted but unacknowledged" from "accepted", or "rejected" from
"canceled". Our adapter layer must *re-lift* CCXT's coarse status into a rich internal state
machine using `filled`, `remaining`, `lastTradeTimestamp`, and adapter-specific knowledge from
`info`.

`OrderBook` carries a `nonce` — the venue's sequence number, and the basis for gap detection.

### Error hierarchy

`ts/src/base/errorHierarchy.ts` splits at the top level into the distinction that governs
retry safety:

```
BaseError
├── ExchangeError            ← request understood and REFUSED (deterministic)
│   ├── AuthenticationError → PermissionDenied → AccountNotEnabled
│   │                       AccountSuspended
│   ├── ArgumentsRequired
│   ├── BadRequest → BadSymbol
│   ├── OperationRejected → NoChange → MarginModeAlreadySet
│   │                     MarketClosed, ManualInteractionNeeded, RestrictedLocation
│   ├── InsufficientFunds
│   ├── InvalidOrder → OrderNotFound, OrderNotCached, OrderImmediatelyFillable,
│   │                  OrderNotFillable, DuplicateOrderId, ContractUnavailable
│   └── NotSupported
└── OperationFailed          ← outcome UNKNOWN (non-deterministic)
    ├── NetworkError → DDoSProtection, RateLimitExceeded,
    │                  ExchangeNotAvailable → OnMaintenance,
    │                  InvalidNonce → ChecksumError, RequestTimeout
    ├── BadResponse → NullResponse
    └── CancelPending
```

**`ExchangeError` means the venue understood you and said no — retrying identically will fail
identically.** **`OperationFailed` means you do not know what happened** — the order may or may
not exist at the venue.

This single distinction determines the entire retry and reconciliation policy. An
`OperationFailed` on a submit must never be blind-retried; it must trigger a reconciliation
query. `DuplicateOrderId` under `InvalidOrder` is the tell that this happens constantly in
practice — it is the venue telling you your blind retry worked the first time.

### Rate limiting

`ts/src/base/functions/throttle.ts` — a `Throttler` with two algorithms:

- **Leaky bucket**: `tokens`, `capacity`, `refillRate`, per-request `cost`. Requests queue;
  the loop refills by elapsed time and releases when tokens are available.
- **Rolling window**: keeps `{timestamp, cost}` entries, expires beyond `windowSize`, and
  releases when `totalCost + cost <= maxWeight`; otherwise sleeps precisely until the oldest
  entry expires.

Two properties to carry forward: **per-request weighted cost** (venues price endpoints
differently — an order book fetch is not a ticker fetch) and **client-side queueing rather than
reactive backoff**. Waiting for a token is cheap; getting rate-limited is expensive and on many
venues escalates to a temporary ban.

### WebSocket layer

`ts/src/base/ws/` — `Client`, `WsClient`, `Future`, `OrderBook`, `OrderBookSide`, `Cache`.

`OrderBook` implements nonce-gated snapshot/delta reconciliation: buffer incoming deltas in
`cache` while the REST snapshot is in flight, then discard deltas with
`nonce <= snapshot.nonce` and apply the remainder; a gap triggers resubscription. This is the
canonical solution to "websocket reconnects" and "duplicated events" for order books.

`Cache.ts` provides `ArrayCache` (bounded ring with a `hashmap` for id-based dedup),
`ArrayCacheByTimestamp` (bar caches — an update to the still-forming candle replaces rather
than appends), `ArrayCacheBySymbolById` (latest-per-key). **Deduplication is a property of the
cache structure, not of the consumer.** Consumers written against a deduplicating cache cannot
forget to deduplicate.

### What NOT to borrow

- **The transpilation architecture.** CCXT is authored in a restricted TypeScript subset and
  machine-translated to four other languages. It is why the code has `//@ts-nocheck`, no
  language-idiomatic constructs, and unusual style. Extraordinary for CCXT's mission,
  catastrophic as a model for a single-language codebase.
- **`Order.status`'s three states.** Consume it, do not adopt it.
- **Implicit method generation** from endpoint config — powerful, and it defeats static
  analysis and IDE navigation.
- **Trusting normalization over `info`.** When they disagree, `info` is the fact and the
  normalization is an opinion.
- **Uniform treatment of venues.** Freqtrade's `_ft_has` and its `exchange_has_overrides` exist
  precisely because CCXT's `has` is sometimes wrong. Budget for a quirks layer from day one.

---

## 6. VectorBT

`refs/vectorbt` — vectorized backtesting and portfolio analytics on NumPy/Numba/pandas.

### Vectorized simulation

`vectorbt/portfolio/base.py` offers four entry points at increasing generality:
`from_holding` (baseline), `from_signals` (entry/exit boolean arrays), `from_orders` (explicit
size array), `from_order_func` (Numba callback per element — the escape hatch).

`from_signals` takes ~45 parameters, and **every one broadcasts**. That is the whole design:
a parameter sweep is not a loop, it is an extra array dimension. Sweeping 1,000 parameter
combinations across 50 assets is one simulation over a wider array.

### Friction is a first-class parameter, not an afterthought

The parameter list is a checklist of everything a naive backtest omits:

`fees`, `fixed_fees`, `slippage`, `min_size`, `max_size`, `size_granularity`, `lock_cash`,
`allow_partial`, **`reject_prob`**, `raise_reject`, `log`, `accumulate`, `val_price`.

Two deserve calling out.

**`reject_prob`** — a per-element probability that an order is rejected. A vectorized backtest
that models stochastic order rejection is rarer than it should be, and it directly answers
"account for rejected orders."

**`val_price`** — the valuation price, *separate from the execution price*. This is a lookahead
control hiding in plain sight. If you value the portfolio at the close and also execute at the
close, you have sized a position using information available only at the moment you traded. The
parameter exists so you can value at the previous close (or the open) and execute at the close,
which is what actually happens.

`size_granularity` (lot sizes) and `min_size` produce the residual-position problem that
Hummingbot's `min_notional_size` barrier guard handles — the same reality surfacing in two
systems.

### Explicit resolution of ambiguity

`vectorbt/portfolio/enums.py` refuses to let ambiguous situations resolve by accident:

- `ConflictMode` — entry and exit on the same bar: `Ignore / Entry / Exit / Adjacent / Opposite`
- `DirectionConflictMode` — long and short entry on the same bar
- `CallSeqType` — order of execution across assets within one bar:
  `Default (left→right) / Reversed / Random / Auto (by order value)`

`CallSeqType` is a genuinely underappreciated source of backtest irreproducibility. When cash
is constrained and several assets signal on the same bar, *which one gets filled first changes
the result*. Most frameworks pick an arbitrary column order and never mention it. Making it an
explicit parameter — and being able to randomize it across runs to measure sensitivity — turns
a hidden bias into a measurable one.

### The log record — the audit shape to copy

`log_dt` (`portfolio/enums.py`) is a complete before/during/after snapshot per order decision:

- **pre-state**: `cash`, `position`, `debt`, `free_cash`, `val_price`, `value`
- **request**: `req_size`, `req_price`, `req_size_type`, `req_direction`, `req_fees`,
  `req_fixed_fees`, `req_slippage`, `req_min_size`, `req_max_size`, `req_size_granularity`,
  `req_reject_prob`, `req_lock_cash`, `req_allow_partial`, `req_raise_reject`, `req_log`
- **post-state**: `new_cash`, `new_position`, `new_debt`, `new_free_cash`, `new_val_price`,
  `new_value`
- **result**: `res_size`, `res_price`, `res_fees`, `res_side`, `res_status`,
  `res_status_info`

Given one log row you can answer: what did the strategy ask for, what state was the portfolio
in, what did the simulator do, why, and what changed. `res_status_info` carries the *reason*
for a partial fill or rejection.

**This is the record shape for "every trade must be explainable."** We adopt it directly and
extend it with decision provenance (which signal, which model version, which features).

### Walk-forward and cross-validation

`vectorbt/generic/splitters.py`:

- `RangeSplitter` — explicit ranges
- `RollingSplitter` — fixed-width window rolled forward
- `ExpandingSplitter` — anchored window that grows

`split_ranges_into_sets(start_idxs, end_idxs, set_lens, left_to_right)` splits each range into
train/validation/test with fractional or absolute lengths, and `left_to_right` controls whether
`set_lens` is resolved from the start or the end of the range.

Because splitters produce *index ranges*, and simulation is vectorized over an extra dimension,
walk-forward optimization becomes: generate ranges → run the whole grid over all ranges at once
→ select per-range by out-of-sample metric. No nested loop.

### Metrics and robustness

`vectorbt/returns/` (Sharpe, Sortino, Calmar, Omega, tail ratio, value at risk, conditional
value at risk, alpha/beta), `vectorbt/generic/drawdowns.py` (drawdown records with duration,
recovery, and depth), `vectorbt/records/` (orders, trades, positions, logs as queryable record
arrays), `stats_builder.py` / `plots_builder.py` (uniform `.stats()` / `.plots()` across every
object).

The speed is what enables robustness testing at all: bootstrap resampling, randomized entry
timing, parameter-neighbourhood stability, and Monte Carlo over trade sequences are only
practical when a single backtest costs milliseconds.

### What NOT to borrow

- **Vectorized simulation as the *only* engine.** It cannot express path-dependent execution:
  an order that rests, partially fills, gets amended, and is finally cancelled. It is a
  research instrument, not an execution model. Use it for search; confirm on the event-driven
  engine.
- **The accessor/metaclass machinery** (`root_accessors.py`, `decorators.py`, `dispatch.py`,
  `templates/`). Deeply clever, and it makes control flow very hard to follow.
- **The ~45-parameter function signature.** The *capabilities* are right; the ergonomics are
  not. These belong in a composed, validated config object.
- **Numba as a hard dependency of the core domain.** Confine it to the simulation kernel.
- **Its licence.** Apache 2.0 **with Commons Clause** (see the header of every source file).
  That is not OSI open source and it restricts selling the software. This is a legal
  constraint on *code reuse*, not on learning from the design. We take the ideas and write our
  own code; we do not vendor the source.

---

## 7. FinRL

`refs/FinRL` — deep reinforcement learning for finance.

### The environment as the risk boundary

`finrl/meta/env_stock_trading/env_stocktrading.py` — a Gym environment where `step(actions)`
takes a raw action vector and does *not* trust it:

```python
def _do_sell_normal():
    if self.state[index + 2*self.stock_dim + 1] != True:   # tradeable?
        if self.state[index + self.stock_dim + 1] > 0:      # do we hold any?
            sell_num_shares = min(abs(action), self.state[index + self.stock_dim + 1])
            sell_amount = price * sell_num_shares * (1 - self.sell_cost_pct[index])
```

The agent's action is **clipped to what is actually holdable and affordable**, transaction
costs are applied unconditionally, and the executed size — not the requested size — updates
state. The buy path is symmetric (bounded by available cash after costs).

**The RL agent cannot express an illegal trade, because the environment re-derives what
actually executed.** This is the third independent arrival at "AI proposes, deterministic
system disposes" — after TradingAgents' verification snapshot and Hummingbot's action queue.
Three systems, three domains, same conclusion. That is about as strong a signal as
architecture research produces.

### Turbulence: a systemic override

The `turbulence_threshold` gate wraps the entire action path:

```python
if self.turbulence_threshold is not None:
    if self.turbulence >= self.turbulence_threshold:
        # if turbulence goes over threshold, just clear out all positions
        sell_num_shares = self.state[index + self.stock_dim + 1]   # sell everything
```

A market-regime measure that **overrides the policy entirely** and forces liquidation. The
learned policy has no vote. This is a circuit breaker living below the intelligence, and it is
exactly the relationship we want between our risk engine and our AI plane.

The threshold is calibrated correctly, too: in `run_ensemble_strategy` it is
`np.quantile(insample_turbulence.turbulence.values, 0.90)` — the 90th percentile of
**in-sample** turbulence only. No leakage from the evaluation period into the risk parameter.

### Train / test / trade separation

`finrl/train.py`, `finrl/test.py`, `finrl/trade.py` — three top-level entry points over one
`DataProcessor` pipeline (`download_data` → `clean_data` → `add_technical_indicator` →
`add_vix` → `df_to_array`). The environment is constructed with `if_train: True/False`, which
switches behaviours that must differ between training and evaluation (episode termination,
randomization, memory recording).

Making the three phases *separate programs over a shared pipeline* — rather than a boolean flag
in one program — makes it hard to accidentally evaluate on training data.

### Agent abstraction and ensemble selection

`finrl/agents/{stablebaselines3,elegantrl,rllib,portfolio_optimization}/` — one `DRLAgent`
facade per RL library, uniform `get_model` / `train_model` / `DRL_prediction`. The trading
system depends on the facade, not on any library.

`DRLEnsembleAgent.run_ensemble_strategy` is the pattern worth taking:

```
for each rebalance window:
    train A2C, PPO, DDPG, SAC, TD3 on the training window
    evaluate each on the VALIDATION window → validation Sharpe
    select the best-by-validation-Sharpe model
    run that model on the TRADE window
    carry final state forward as the next window's initial state
```

Three disjoint windows — train, validate, trade — and **model selection uses only the
validation window**. The trade window is never seen before it is traded. `get_validation_sharpe`
even handles the degenerate case where the agent made no transactions (`daily_return.var() == 0`).

Carrying `last_state_ensemble` forward means the portfolio is continuous across model switches
— a model handover does not silently liquidate and re-enter.

This is the reference design for continuous learning with model selection, and it is directly
transferable to non-RL models.

### Environment family

`env_stock_trading/`, `env_portfolio_allocation/`, `env_portfolio_optimization/`,
`env_cryptocurrency_trading/`, plus specialised variants (`_cashpenalty`, `_stoploss`, `_np`).
Different problem formulations (discrete share trading vs. continuous weight allocation) need
different environments; the observation and action spaces are genuinely different problems.

### What NOT to borrow

- **The environment god-class.** `StockTradingEnv` is simultaneously market simulator, risk
  manager, portfolio accountant, transaction-cost model, reward function, logger, and plotter.
  The *concept* — environment as enforcement boundary — is right. The *implementation* is a
  warning.
- **Array-index state addressing.** `self.state[index + 2 * self.stock_dim + 1]` is the
  tradeable flag. This is unreadable, untestable, and one off-by-one from silent catastrophe.
  State must be a typed structure.
- **Reward as raw PnL.** `self.reward = end_total_asset - begin_total_asset` optimizes return,
  not risk-adjusted return. An agent trained on this learns to take unbounded risk. Any reward
  we use must be risk-adjusted and drawdown-penalised — Freqtrade's `MultiMetricHyperOptLoss`
  is the better template.
- **CSV files as the results interface.** `get_validation_sharpe` reads
  `results/account_value_validation_{model}_{iter}.csv`. Inter-component communication through
  the filesystem, keyed by string formatting.
- **RL as the primary decision-maker.** Sample-inefficient, brittle under distribution shift,
  and near-impossible to explain per-trade. Useful as one advisory signal among several; not
  as the thing that decides.

---

## 8. Backtrader

`refs/backtrader` — mature single-process Python backtesting and live-trading framework.

### Component decomposition — the enduring contribution

`Cerebro` composes six orthogonal, independently pluggable component types:

| Component | Responsibility | Base class |
|---|---|---|
| Data feed | supply bars | `feed.py` |
| Strategy | signal logic | `strategy.py` |
| **Sizer** | **how much to trade** | `sizer.py` |
| Broker | fills, cash, positions | `broker.py` |
| **Analyzer** | metrics | `analyzer.py` |
| Observer | recorded series | `observer.py` |

Two of these are the reason to study Backtrader.

**Sizer** (`sizer.py`) makes position sizing a first-class, swappable component:

```python
def getsizing(self, data, isbuy):
    comminfo = self.broker.getcommissioninfo(data)
    return self._getsizing(comminfo, self.broker.getcash(), data, isbuy)
```

The strategy says *whether and which way*; the Sizer says *how much*, with access to
commission structure, cash, and current position. **Signal generation and position sizing are
different problems with different failure modes and should be tested, versioned, and swapped
independently.** A strategy with a good edge and bad sizing loses money; you cannot debug that
if they are the same function. Ships with `FixedSize`, `PercentSizer`, `AllInSizer`.

**Analyzer** (`analyzer.py`) computes metrics by *observing* — it receives the same
`notify_trade` / `notify_order` / `notify_cashvalue` / `notify_fund` callbacks as the strategy
and the same `next` lifecycle, and exposes `get_analysis()`. Metrics are never computed by the
thing being measured. Analyzers nest (`analyzers/` includes `SharpeRatio`, `DrawDown`,
`TradeAnalyzer`, `SQN`, `VWR`, `TimeReturn`, `PyFolio`).

### Commission and fill realism

`comminfo.py::CommInfoBase` models `COMM_PERC` and `COMM_FIXED`, with `margin`, `mult`
(futures multiplier), `percabs`, `stocklike`, `interest` for shorts, `leverage`, and
`get_margin` / `getvaluesize` / `_getcommission`. It handles the genuinely different economics
of stock-like instruments (cash outlay = size × price) and futures-like instruments
(cash outlay = margin; PnL = size × Δprice × mult). Crypto perpetuals are futures-like with
funding, so this distinction matters to us directly.

`fillers.py` models partial fills against bar volume:

- `FixedSize` — cap fill at a fixed size
- `FixedBarPerc` — fill at most a percentage of the bar's volume
- `BarPointPerc` — distribute bar volume uniformly across the high–low range in `minmov`
  increments, and allow only `perc` of the volume allocated to the execution price

`BarPointPerc` is a thoughtful approximation of "how much volume actually traded at *my*
price," rather than at any price during the bar. **You cannot buy the whole bar.** Most
bar-based backtests assume you can, and it is a large part of why they overstate results.

Also `add_order_history` — replay a known order sequence through the broker to verify the
accounting independently of the strategy. A useful conformance-testing trick.

### Lifecycle

`prenext` (insufficient data for all indicators) → `nextstart` (first bar with sufficient data,
once) → `next` (normal). This makes indicator warm-up explicit, which is the same concern as
Freqtrade's `startup_candle_count`. Broker events arrive via `notify_order` / `notify_trade`,
so the strategy is event-driven within the bar loop.

### What NOT to borrow

- **The metaclass system.** `MetaParams`, `MetaLineSeries`, `with_metaclass`, `MetaAnalyzer`.
  Parameters are declared as tuples-of-tuples and injected at class creation; no type checker
  can follow it, no IDE can complete it, and errors surface far from their cause.
- **The `lines` data structure.** `self.data.close[0]` is the current bar and `[-1]` is the
  previous — inverted from every other Python indexing convention, and the source of a whole
  genre of off-by-one bugs. Dynamic attributes like `self.dataX_Y` and `self.data_name` are
  synthesised at runtime.
- **Single-threaded, single-process design.** Adequate for daily bars; not for streaming
  multi-venue crypto.
- **Its live trading.** The store/broker live integrations are thin and largely unmaintained.
  Use Backtrader for its abstractions, not its connectivity.

---

## 9. Lumibot

`refs/lumibot` — multi-broker trading framework with a unified backtest/live path.

### The Broker port

`lumibot/brokers/broker.py` is an ABC with a deliberately small required surface — roughly a
dozen `@abstractmethod`s:

*Orders*: `_submit_order`, `_modify_order`, `cancel_order`
*Account*: `_get_balances_at_broker`, `get_historical_account_value`
*Streaming*: `_get_stream_object`, `_register_stream_events`, `_run_stream`
*Positions*: `_pull_positions`, `_pull_position`
*Orders (venue)*: `_parse_broker_order`, `_pull_broker_order`, `_pull_broker_all_orders`

Implementations: `alpaca`, `ccxt`, `interactive_brokers`, `interactive_brokers_rest`, `tradier`,
`schwab`, `tradovate`, `projectx`, `bitunix`, `polymarket`, plus `example_broker` as a
documented template.

And, crucially, `lumibot/backtesting/backtesting_broker.py::BacktestingBroker(Broker)` — **the
backtest engine is just another Broker implementation.** It even validates the pairing:

```python
if not (isinstance(self.data_source, DataSourceBacktesting) or
        (hasattr(self.data_source, 'IS_BACKTESTING_DATA_SOURCE') and
         self.data_source.IS_BACKTESTING_DATA_SOURCE)):
    raise ValueError("Must provide a backtesting data_source to run with a BacktestingBroker")
```

A live data source paired with a backtesting broker (or vice versa) fails loudly at
construction rather than producing plausible nonsense. **Environment coherence is checked at
wiring time.**

The value here is the *size* of the port. Nautilus's adapter surface is richer and more correct
and takes far longer to implement; Lumibot's is small enough that a new venue is a day's work.
For a platform whose main risk is never shipping, a tractable port matters.

`sync_positions` / `refresh_positions(ttl_seconds)` / `_process_broker_synced_order` provide a
lightweight reconciliation — far less rigorous than Nautilus's, but present, which is more than
most frameworks manage.

### Strategy lifecycle and crash hooks

`lumibot/strategies/strategy_executor.py` — `initialize` → `before_market_opens` →
`before_starting_trading` → `on_trading_iteration` (the main loop) → `before_market_closes` →
`after_market_closes` → `on_strategy_end`, plus order events `on_new_order`,
`on_partially_filled_order`, `on_filled_order`, `on_canceled_order`.

Two hooks no other audited system exposes:

- **`_on_bot_crash(error)`** — "Use this lifecycle event to execute code when the bot crashes"
- **`_on_abrupt_closing(error)`** — the same for abrupt termination

The strategy gets a chance to react to its own death: flatten, alert, persist. Combined with a
`@lifecycle_method` decorator that wraps every hook with `_before_lifecycle_method` /
`_after_lifecycle_method` and a `trace_stats` decorator that snapshots state per iteration, this
gives uniform instrumentation without per-hook boilerplate.

There is also a capability-restriction primitive worth noting — the executor can
"block supported broker order mutation APIs for a preparation-only lifecycle." During phases
where trading is not permitted, the order APIs are *physically unavailable* rather than merely
discouraged. Enforcement beats convention.

### Data source abstraction

`lumibot/data_sources/` with `lumibot/backtesting/` providing per-vendor backtesting sources
(Polygon, Yahoo, Alpaca, ThetaData, DataBento, CCXT, Alpha Vantage, Polymarket, and a
`routed_backtesting` that dispatches across them). `entities/` carries `Asset`, `Bars`,
`Order`, `Position`, `Data`, `TradingFee`, `Chains` — a small, explicit domain vocabulary.

### What NOT to borrow

- **The `Broker` god-class.** Alongside its dozen abstract methods, the base class carries
  runtime telemetry, cash-event recording, corporate-action recording, market-calendar
  initialization, LRU session caches, tracking-list cleanup policies with age-based eviction,
  stream lifecycle, symbol normalization, and order parsing. The *port* is excellent; the
  *base class* has absorbed half the system. Keep the interface; push the machinery into
  collaborators.
- **The backtesting-class explosion.** Fifteen modules in `backtesting/`, several of which are
  `_pandas` / `_polars` variants of the same vendor. Data-source variation should be a
  parameter, not a class.
- **Equity/options-centric market-hours logic** as the default execution cadence. Crypto
  trades continuously; `before_market_opens` has no meaning, and building the loop around
  sessions is an impedance mismatch.
- **`credentials.py` reading broker secrets from module-level environment access at import
  time.** Configuration should be injected, not imported.

---

## Cross-repository convergences

Where several independent systems arrive at the same answer, that answer is load-bearing.

**1. Capability tables beat conditionals at integration boundaries.**
CCXT `has` · Freqtrade `_ft_has` · TradingAgents `capabilities.py`. Three domains
(exchanges, exchange quirks, LLM providers), one shape: a declarative, per-target table
consulted by generic code. Freqtrade's `exchange_has_overrides` — a table that overrides
another table — shows the pattern composing under pressure.

**2. The decision-maker must not hold the execution handle.**
Nautilus (RiskEngine is a mandatory bus hop) · Hummingbot (controllers emit actions to a
queue) · FinRL (the environment re-derives the executed trade) · TradingAgents (deterministic
verification snapshot grounds numeric claims). Four systems, none of which set out to contain
an LLM, all of which independently built the containment we need.

**3. Paper trading belongs at the venue port, not in a parallel code path.**
Freqtrade (`create_dry_run_order` inside the exchange class) · Lumibot (`BacktestingBroker` is
a `Broker`) · Nautilus (`Backtest`/`Sandbox`/`Live` share one kernel) · Hummingbot (paper trade
connector). Nobody who has operated one of these systems keeps a separate simulation path,
because a separate path diverges and the divergence is discovered in production.

**4. Never discard the raw payload.**
CCXT `info: any` on every structure · Nautilus captures "raw venue execution reports before
reconciliation synthesizes derived events" · Freqtrade keeps CCXT's dict alongside its own
`Order`. Your normalization *will* be wrong about something; the raw record is what lets you
fix it retroactively instead of losing the data.

**5. Reject the LLM-parses-LLM anti-pattern.**
TradingAgents removed an entire LLM call from `signal_processing.py` once structured output
made the rating deterministically parseable. If you control the schema, parse the schema.

**6. Warm-up length is a correctness parameter, not a performance one.**
Freqtrade `startup_candle_count` + `recursive-analysis` · Backtrader `prenext`/`nextstart` ·
FreqAI feature-list validation. Indicator warm-up is the most common cause of silent
backtest/live divergence, and only Freqtrade actually measures it.

**7. Time-boxed degradation beats binary halts.**
Freqtrade `PairLocks` (locked until `T`, with a reason) · Nautilus `TradingState::Reducing` ·
Hummingbot `CloseType.POSITION_HOLD`. A binary kill switch strands open positions; graduated
states let a system de-risk and recover without human intervention.
