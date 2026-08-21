# CryptoAITradeAgent — System Architecture

**Phase:** design. No production trading code is specified for implementation in this phase.

**Status:** proposed architecture, derived from the source audit of nine reference systems
recorded in [`REPOSITORY_RESEARCH.md`](REPOSITORY_RESEARCH.md).

---

## 0. Statement of intent and non-claims

This document specifies an exchange-agnostic platform for crypto trading **research**,
**paper trading**, and — subject to explicit gates — **live trading**.

**Non-claims.** Nothing in this document asserts or implies that any strategy, model, signal,
or configuration is or will be profitable. The platform is optimized for **robustness and
risk-adjusted behaviour under adverse conditions**, not for backtest return. A backtest is a
measurement made under assumptions, and the platform's job is to make those assumptions
explicit, to falsify them where possible, and to report uncertainty rather than a point
estimate. A design that produces a smaller, better-understood, more survivable result set is
preferred over one that produces a larger, more fragile one.

**The system's actual purpose** is to make the following answerable at any moment, for any
trade, months later, without guessing:

- What did we believe, and on what evidence?
- What did we ask for, and what did the venue actually do?
- Which model version, which feature vector, which data vintage?
- Which risk checks ran, what did they return, and why was this permitted?

---

## 1. Design principles

These are constraints, not aspirations. Each one is enforced by a structural property of the
system, named in the right-hand column; a principle enforced only by convention is a principle
that will be violated.

| # | Principle | Enforced by |
|---|---|---|
| 1 | **Deterministic execution.** Same inputs, same seed, same config → same outputs, bit for bit | `Clock` port; no wall-clock or unseeded RNG reachable from domain code; static lint on banned symbols; seeded simulation harness |
| 2 | **AI proposes; deterministic systems validate and execute** | The AI plane's output type is `AdvisoryPacket`. There is no code path from an `AdvisoryPacket` to a venue that does not pass through the strategy compiler and the risk engine |
| 3 | **No LLM may bypass a risk control** | The AI plane cannot construct a `TradingCommand`. The type is not exported to it, and the bus endpoint that carries it rejects unregistered publishers |
| 4 | **No AI model may submit an arbitrary exchange order** | Venue adapters accept only `TradingCommand` published by the `RiskEngine`'s endpoint. There is one writer |
| 5 | **Every order passes risk validation** | The `RiskEngine` is a mandatory hop in the message topology, not a function a strategy calls. `bypass` exists only for unit tests and is a construction-time flag that is refused in `Live` |
| 6 | **Every trade is explainable** | `DecisionRecord` carries the full causal chain: data vintage → feature vector → model version → signal → intent → risk verdict → command → fills |
| 7 | **Every decision is logged** | Capture is at the message-bus dispatch boundary, so it is structural rather than remembered |
| 8 | **Every model prediction carries timestamp and model version** | `Prediction` cannot be constructed without `model_id`, `model_version`, `ts_event`, `ts_inference`, `input_hash` |
| 9 | **All market data is timestamped** | Every record carries `ts_event` (venue) and `ts_init` (our ingestion). Bitemporal by construction |
| 10 | **No lookahead bias** | Point-in-time feature store; `ts_available` ≥ `ts_event`; empirical lookahead audit in CI |
| 11 | **No data leakage** | Transforms fit on train and applied to test; walk-forward is the only ML evaluation mode; selection metrics computed on a window disjoint from both training and trading |
| 12 | **Survivorship bias controlled** | The instrument universe is point-in-time: delisted, halted, and renamed instruments are retained with their delisting timestamps and are eligible for selection at any historical date at which they were live |
| 13 | **Fees, slippage, latency, partial fills, rejections modeled** | Explicit, configurable, seeded models; results reported as a distribution across model configurations |
| 14 | **Failures are expected, not exceptional** | Outages, stale data, duplicate events, reconnects, clock drift, model failure, API failure, and corrupted state each have a named handling path in §9 |
| 15 | **The venue is the source of truth** | Local state is a projection to be reconciled against venue reports, never the authority |
| 16 | **Fail fast on invalid domain values; fail safe on external failures** | Invalid `Price`/`Quantity`/timestamp → construction error. Network failure → degrade, reconcile, and possibly halt — never guess |

---

## 2. The containment model

The organizing idea. Concentric rings; **intent flows inward through gates that can only
remove permission; facts flow outward**. A component in ring *N* cannot name a type owned by
ring *N−1* except through that ring's published event types.

```
┌──────────────────────────────────────────────────────────────────────────┐
│  RING 4 — AI / ML ADVISORY PLANE                                          │
│  Research agents · LLM debate · ML models · RL policies · strategy         │
│  synthesis · reflection                                                   │
│  MAY emit: AdvisoryPacket, StrategySpec (both are proposals)              │
│  MAY NOT: name TradeIntent, TradingCommand, or any venue type             │
│  Runs OFF the execution path, on its own cadence, with its own budget     │
└────────────────────────────────┬─────────────────────────────────────────┘
                    AdvisoryPacket │ StrategySpec        (proposals only)
                                   ▼
                        ╔══════════════════════╗
                        ║  GATE A              ║   Schema validation · bounds ·
                        ║  Strategy Compiler   ║   TTL/staleness · provenance ·
                        ║  & Advisory Gate     ║   confidence floor · ablation check
                        ╚══════════╤═══════════╝   REJECT → logged, strategy uses
                                   │                        its deterministic baseline
┌──────────────────────────────────▼───────────────────────────────────────┐
│  RING 3 — DETERMINISTIC STRATEGY RUNTIME                                  │
│  Strategy (pure) · Sizer · signal aggregation · portfolio construction    │
│  Consumes: FeatureVector, MarketState, validated AdvisoryPacket           │
│  MAY emit: TradeIntent                                                    │
│  MUST be able to run with the AI plane entirely absent                    │
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │ TradeIntent
                                 ▼
                        ╔══════════════════════╗   Ordered check pipeline (§ RISK)
                        ║  GATE B              ║   Instrument · precision · limits ·
                        ║  Risk Engine         ║   notional · exposure · leverage ·
                        ║  (MANDATORY HOP)     ║   collateral (locking) · protections ·
                        ╚══════════╤═══════════╝   TradingState · rate limit
                                   │               DENY → OrderDenied event (never silent)
┌──────────────────────────────────▼───────────────────────────────────────┐
│  RING 2 — EXECUTION CONTROL                                               │
│  ExecutionEngine · Executors (barriers) · ExecutionAlgorithms ·           │
│  OrderStateMachine · ReconciliationService                                │
│  MAY emit: VenueRequest                                                   │
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │ VenueRequest
                                 ▼
                        ╔══════════════════════╗   Throttle · idempotency key ·
                        ║  GATE C              ║   precision/limit conformance ·
                        ║  Venue Port          ║   capability check · timeout ·
                        ╚══════════╤═══════════╝   error classification
┌──────────────────────────────────▼───────────────────────────────────────┐
│  RING 1 — VENUE ADAPTERS (CCXT / native / SimulatedVenue)                 │
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │
┌────────────────────────────────▼─────────────────────────────────────────┐
│  RING 0 — EXTERNAL WORLD (untrusted: exchanges, data vendors, news)       │
└──────────────────────────────────────────────────────────────────────────┘

        Facts flow outward ▲ : market data, fills, account state, venue reports
```

### Why three gates and not one

An LLM output crosses **two independent validators with different failure modes** before it can
influence an order, and a third before it reaches a venue.

- **Gate A** validates *shape and provenance*: is this a well-formed proposal, is it fresh
  enough, does it cite the data it claims to cite, is its confidence above the floor? Gate A
  does not know about money.
- **Gate B** validates *consequence*: given the actual portfolio, does this intent breach any
  limit? Gate B does not know or care where the intent came from — an intent from a
  hand-written strategy and an intent influenced by an LLM are indistinguishable at Gate B, by
  design. Risk is not lenient toward things it trusts.
- **Gate C** validates *venue conformance*: precision, limits, capabilities, rate budget,
  idempotency.

A single combined gate would have to hold all three concerns, would be the largest and most
frequently modified component in the system, and would fail in ways that are hard to attribute.
Three narrow gates are individually testable and individually auditable.

### The ablation invariant

> **Removing the entire AI plane must leave a functioning, safe, tradeable system.**

This is a hard architectural constraint and a CI test, not a design sentiment. Every strategy
declares a deterministic baseline that runs when the advisory packet is absent, stale, or
rejected. If a strategy cannot state what it does without AI input, it does not ship.

The property this buys: AI failure is a **degradation**, never an **outage**, and never a
source of unbounded risk.

---

## 3. Environment contexts

Three contexts, **one kernel**. This is the parity mechanism, taken from NautilusTrader.

| Context | Data source | Execution | Clock | Purpose |
|---|---|---|---|---|
| `RESEARCH` | Historical catalog | `SimulatedVenue` | `TestClock` (driven by data) | Backtest, walk-forward, sweeps, robustness |
| `PAPER` | Live WS/REST | `SimulatedVenue` fed by **real live book depth** | `LiveClock` | Forward validation; the promotion gate to live |
| `LIVE` | Live WS/REST | Real venue adapters | `LiveClock` | Real capital |

Everything above the venue port — strategies, features, risk, executors, portfolio,
persistence, observability — is **identical object code across all three**. The only
substitutions are the venue adapter, the data source, and the clock implementation.

Two consequences worth stating explicitly:

1. **A `PAPER` session and a `LIVE` session differ by exactly one constructor argument.** There
   is no "paper mode" branch inside strategy or risk code to drift out of sync.
2. **Environment coherence is checked at wiring time** (from Lumibot): a historical data source
   paired with a live venue, or a `TestClock` paired with a live adapter, raises at
   construction. Incoherent wiring fails loudly instead of producing plausible nonsense.

### Promotion gates

A strategy moves rightward only by passing the gate:

```
RESEARCH ──► PAPER ──► LIVE(capped) ──► LIVE(full)
     │           │            │
     │           │            └── ≥30d paper with zero unreconciled state;
     │           │                live PnL within the paper-predicted distribution;
     │           │                explicit human authorization; capped notional
     │           │
     │           └── bias audit clean; ≥8 walk-forward folds;
     │               robustness distribution reported (not a point estimate);
     │               ablation test passes
     │
     └── deterministic replay reproduces bit-identically
```

No automated process moves a strategy to `LIVE`. That transition requires a human, and the
human is shown the robustness distribution, not the headline number.

---

## 4. Component map

### 4.1 Platform core

| Component | Responsibility |
|---|---|
| `Kernel` | Owns lifecycle, wiring, and the environment context. One kernel per trading instance |
| `MessageBus` | Typed pub/sub, request/response, and command endpoints. Registered publishers per endpoint — this is what makes Gate B unbypassable |
| `EventStore` | Append-only durable authority for state-affecting messages. Per-run sequence, high-watermark, snapshot anchors |
| `Cache` | In-memory write-through projection: "what is true now". Never the source of truth |
| `Clock` | `TestClock` / `LiveClock`. Timers, alerts, `now()`. Domain code never reads wall time |
| `IdGenerator` | Deterministic client order IDs and synthetic event IDs — content-derived, so replay deduplicates |
| `ConfigRegistry` | Versioned, hashed, immutable-at-runtime configuration |

### 4.2 Data plane

| Component | Responsibility |
|---|---|
| `MarketDataAdapter` | Venue port for data: subscribe/fetch bars, trades, book, funding, OI, instruments |
| `IngestionService` | WS + REST reconciliation, sequence-gap detection, dedup, clock-drift measurement, backfill |
| `DataCatalog` | Bitemporal append-only store, partitioned by venue/instrument/date. Raw payload retained |
| `MarketState` | The `Cache`'s market view: instruments, books, quotes, bars, funding, with per-field staleness deadlines |
| `FeatureStore` | Point-in-time-correct feature computation and cache. Every feature declares `warmup_bars`, `causality`, `version` |
| `UniverseService` | Point-in-time instrument universe including delisted and renamed instruments |

### 4.3 Analysis plane

| Component | Responsibility |
|---|---|
| `TechnicalFeatureSet` | Price/volume-derived features |
| `MicrostructureFeatureSet` | Spread, depth imbalance, trade-flow imbalance, realized volatility |
| `CryptoNativeFeatureSet` | Funding rate, perpetual basis, open interest, liquidations, term structure |
| `MacroFeatureSet` | Rates, DXY, correlated-risk assets, on-chain aggregates (where available and timestamped) |
| `NewsSentimentFeatureSet` | Event-timestamped news and sentiment with explicit publication-lag accounting |

All emit `FeatureVector(instrument, ts_event, ts_available, feature_set_version, values, quality)`.

### 4.4 AI plane (Ring 4)

| Component | Responsibility |
|---|---|
| `ResearchGraph` | Multi-agent analysis and structured debate. Bounded rounds, typed hand-offs |
| `ModelRegistry` | Immutable model artifacts keyed by training-window end; feature-schema hash; git SHA |
| `InferenceService` | Runs models, emits `Prediction` records; enforces the inference latency budget |
| `StrategySynthesizer` | Emits `StrategySpec` — declarative, validated, versioned. **Never code** |
| `DecisionJournal` | Two-phase pending → outcome-resolved memory; only resolved entries re-injected |
| `DriftMonitor` | Feature drift, prediction drift, calibration decay |
| `LLMProviderLayer` | Provider adapters behind a declarative capability table |

### 4.5 Strategy plane (Ring 3)

| Component | Responsibility |
|---|---|
| `Strategy` | Pure function of `(MarketState, FeatureVector, AdvisoryPacket?) → TradeIntent[]`. Deterministic |
| `StrategySpec` | Declarative, hashable, versioned strategy definition — the artifact AI generates |
| `SignalAggregator` | Combines multiple signal sources with declared weights and conflict resolution |
| `Sizer` | Position sizing, separate from signal generation |
| `PortfolioConstructor` | Target-weight construction across instruments |

### 4.6 Risk plane (Ring 2) — see [`RISK_ARCHITECTURE.md`](RISK_ARCHITECTURE.md)

| Component | Responsibility |
|---|---|
| `RiskEngine` | The mandatory gate. Ordered check pipeline. Emits `OrderDenied` on refusal |
| `TradingStateMachine` | `ACTIVE / REDUCING / FLATTENING / HALTED` |
| `ProtectionRegistry` | Time-boxed lockouts with reasons |
| `ExposureTracker` | Live gross/net/per-instrument/per-venue/correlation-cluster exposure |
| `CollateralValidator` | Batch validation with incremental locking |
| `KillSwitch` | Manual and automatic triggers; graduated responses |

### 4.7 Execution plane — see [`EXECUTION_ARCHITECTURE.md`](EXECUTION_ARCHITECTURE.md)

| Component | Responsibility |
|---|---|
| `ExecutionEngine` | Command routing, order state ownership, event generation |
| `OrderStateMachine` | Exhaustive `(status, event) → status` transitions, `Result`-returning |
| `Executor` | Per-position lifecycle with autonomous barriers |
| `ExecutionAlgorithm` | TWAP / iceberg / passive-then-aggressive slicing |
| `ReconciliationService` | Startup and continuous reconciliation against venue reports |
| `VenuePort` + adapters | CCXT adapter, native adapters, `SimulatedVenue` |
| `Portfolio` | Derived positions, balances, margin, realized/unrealized PnL |

### 4.8 Research plane (offline)

| Component | Responsibility |
|---|---|
| `BacktestRunner` | Drives the kernel in `RESEARCH` context |
| `WalkForwardHarness` | Rolling/expanding train-validate-trade fold generation and orchestration |
| `RobustnessSuite` | Monte Carlo, fill-model sweeps, latency sweeps, bootstrap, parameter-neighbourhood stability |
| `BiasAuditor` | Empirical lookahead detection and recursive/warm-up stability detection |
| `ParameterSweep` | Vectorized candidate search; survivors re-confirmed on the event engine |
| `PerformanceReporter` | Risk-adjusted metrics with uncertainty intervals |

### 4.9 Observability

| Component | Responsibility |
|---|---|
| `StructuredLogger` | Correlation-ID-propagating structured logs |
| `MetricsRegistry` | Counters, gauges, histograms across every ring |
| `HealthMonitor` | Per-component liveness, staleness, and drift checks |
| `AlertManager` | Severity-routed alerting with runbook links |
| `DecisionExplorer` | Query interface over the decision→order→fill chain |

---

## 5. Core data flow

### 5.1 Ingestion → market state

```
Venue WS ──┐
           ├─► IngestionService ──► normalize ──► validate ──► dedup ──► sequence-check
Venue REST ┘         │                                                        │
                     │                                                        ▼
                     │                                              gap detected?
                     │                                        ┌────────┴────────┐
                     │                                       yes                no
                     │                                        │                 │
                     │                          REST snapshot resync            │
                     │                                        └────────┬────────┘
                     ▼                                                 ▼
              DataCatalog (append-only, bitemporal, raw retained) ◄─────┤
                     │                                                 ▼
                     └──────────────────────────────────────────► MarketState (Cache)
                                                                       │
                                                                       ▼
                                                             MessageBus (typed events)
```

Every record carries `ts_event` (venue-assigned), `ts_init` (our receipt), `sequence` where the
venue provides one, `source`, and the raw payload. A record missing `ts_event` is stamped with
`ts_init` **and flagged** — it is never silently treated as if the venue timestamped it.

### 5.2 Decision → execution

```
MarketState + FeatureStore
        │
        ├──────────────────────────────► AI plane (async, off-path, own cadence)
        │                                        │
        │                                  AdvisoryPacket
        │                                        │
        │                                   ╔════▼════╗
        │                                   ║ GATE A  ║ ──reject──► logged; baseline used
        │                                   ╚════╤════╝
        ▼                                        ▼
     Strategy ◄───────────────────── validated AdvisoryPacket (or absent)
        │
        │ TradeIntent (instrument, direction, target, urgency, constraints, provenance)
        ▼
      Sizer ──► sized TradeIntent
        │
   ╔════▼════╗
   ║ GATE B  ║  ordered checks → deny → OrderDenied event (persisted, alerted, attributed)
   ╚════╤════╝
        │ TradingCommand
        ▼
  ExecutionEngine ──► Executor ──► ExecutionAlgorithm ──► VenueRequest
        │                                                      │
        │                                                 ╔════▼════╗
        │                                                 ║ GATE C  ║
        │                                                 ╚════╤════╝
        │                                                      ▼
        │                                              Venue adapter ──► venue
        │                                                      │
        └──────────── OrderEvent ◄──── classify ◄──── response / WS user stream
                          │
                          ├──► OrderStateMachine (validated transition)
                          ├──► Portfolio (derived state)
                          ├──► EventStore (durable)
                          ├──► RiskEngine (exposure update, protection evaluation)
                          └──► DecisionJournal (outcome attribution)
```

---

## 6. Key domain types

Sketches, not implementation. Every type is immutable and validates on construction.

```
Instrument
  instrument_id, venue, symbol, base, quote, settle
  kind: SPOT | PERPETUAL | FUTURE | OPTION
  price_precision, size_precision, min_size, max_size, min_notional
  contract_size, is_linear, is_inverse
  maker_fee, taker_fee, funding_interval
  listed_at, delisted_at            # point-in-time universe
  raw: dict                          # never discard the source

MarketDataRecord (base of all data)
  ts_event: UnixNanos                # venue-assigned
  ts_init: UnixNanos                 # our receipt
  sequence: int | None
  source: DataSource
  quality: DataQuality               # OK | ESTIMATED | STALE | GAP_FILLED | SUSPECT
  raw: dict

FeatureVector
  instrument_id, ts_event, ts_available    # ts_available >= ts_event, ALWAYS
  feature_set_id, feature_set_version
  values: Mapping[str, float]
  warmup_satisfied: bool
  quality: DataQuality

Prediction                           # cannot be constructed without provenance
  model_id, model_version
  ts_event, ts_inference
  input_hash                         # hash of the exact FeatureVector consumed
  output, confidence
  training_window: TimeRange

AdvisoryPacket                       # the ONLY thing Ring 4 may emit toward Ring 3
  advisory_id, produced_by, produced_at, valid_until      # explicit TTL
  instrument_id
  view: DirectionalView              # bounded enum
  conviction: float                  # [0, 1]
  rationale: str                     # human-readable, NOT machine-parsed
  citations: list[EvidenceRef]       # must resolve to real records
  predictions: list[Prediction]
  # NOTE: carries no size, no price, no order type, no venue.
  # It cannot express an order even in principle.

TradeIntent                          # Ring 3 → Gate B
  intent_id, strategy_id, strategy_version
  instrument_id, direction, target_exposure
  urgency: Urgency
  constraints: ExecutionConstraints  # max slippage, TIF, post-only, reduce-only
  provenance: DecisionProvenance     # feature vector ids, advisory ids, signal ids
  ts_created

RiskVerdict
  intent_id, decision: ALLOW | ALLOW_REDUCED | DENY
  checks_run: list[CheckResult]      # every check, its input, its result
  adjusted_quantity: Quantity | None
  deny_reason: DenyReason | None
  ts_evaluated

DecisionRecord                       # the audit row — shape adapted from vectorbt log_dt
  # PRE-STATE
  ts_decision, portfolio_snapshot, market_snapshot
  # INPUTS
  feature_vector_ids, advisory_ids, prediction_ids, data_vintage
  # REQUEST
  intent, sizer_id, sizer_version
  # VALIDATION
  risk_verdict (every check, every input, every result)
  # EXECUTION
  commands, venue_requests, order_events, fills
  # POST-STATE
  resulting_position, realized_costs (fees, slippage, funding), latency_profile
  # OUTCOME  (resolved later — see DecisionJournal, §AI)
  outcome: Outcome | PENDING
```

Note what `AdvisoryPacket` deliberately lacks: quantity, price, order type, venue, time in
force. **The AI plane's vocabulary cannot express an order.** Containment is a property of the
type system before it is a property of the runtime.

---

## 7. Time, determinism, and clock discipline

Time is the most common source of both nondeterminism and lookahead. It gets its own layer.

**Three distinct clocks, never conflated:**

| Clock | Meaning | Authority |
|---|---|---|
| **Event time** (`ts_event`) | When the thing happened, per the venue | The venue |
| **Ingestion time** (`ts_init`) | When we learned about it | Us |
| **Decision time** | When the strategy evaluated | The `Clock` port |

**Rules:**

1. Domain code obtains time **only** from the injected `Clock`. `datetime.now()`,
   `time.time()`, and `SystemTime::now` are lint-banned outside the clock implementation.
2. A feature computed from data with event time `t` has `ts_available = t + publication_lag`,
   where the lag is declared per source. A strategy evaluating at time `T` may read only
   features with `ts_available <= T`. This is the mechanical prevention of lookahead.
3. In `RESEARCH`, `TestClock` is advanced by the data stream. Timers fire in deterministic
   order relative to data events, with ties broken by a stable, documented rule.
4. In `PAPER`/`LIVE`, clock drift against the venue's server time is measured continuously.
   Drift beyond `warn_ms` alerts; beyond `halt_ms` transitions the system to `HALTED` — a
   system that does not know what time it is cannot safely evaluate a time-boxed order.
5. Every ordering decision is total and documented. Where two events share a timestamp, the
   tiebreak is `(ts_event, sequence, source_priority, content_hash)` — deterministic, and never
   dependent on arrival order or dict iteration order.

**Determinism budget.** A `RESEARCH` run is reproducible from `(data_vintage_hash, config_hash,
code_sha, seed)`. Every source of nondeterminism is either eliminated or seeded, and any
remaining exception is documented in the run manifest. Adapted from NautilusTrader's DST
contract, including its governance rule: *a change to the determinism contract is a breaking
change and is reviewed as one.*

---

## 8. Persistence and state model

Three stores with three different jobs. Confusing them is how systems lose their audit trail.

| Store | Question it answers | Properties |
|---|---|---|
| **EventStore** | "How did we get here?" | Append-only, ordered, durable, per-run sequenced. **The authority** |
| **Cache** | "What is true now?" | In-memory write-through projection. Rebuildable from EventStore + snapshot |
| **DataCatalog** | "What did the market do?" | Bitemporal, append-only, columnar, partitioned. Raw payload retained |

**Recovery** is snapshot-anchored: restore the most recent cache snapshot, replay the event
tail from its high-watermark, then reconcile against the venue. Recovery runs through the
*normal* startup path — there is no separate crash-recovery entry point to rot (NautilusTrader's
rule, and it is the right one: a recovery path that is only exercised during a crash is a
recovery path that does not work).

**Corrupted state** is not repaired in place. On detection of an invariant violation the system
transitions to `HALTED`, snapshots the corrupt state for forensics, and requires an explicit
reconcile-and-resume. Continuing on state known to be wrong is how a bug becomes a loss.

---

## 9. Failure model

Every failure named in the requirements, with its detection and its response. Details in
[`RISK_ARCHITECTURE.md`](RISK_ARCHITECTURE.md) §6 and
[`EXECUTION_ARCHITECTURE.md`](EXECUTION_ARCHITECTURE.md) §7.

| Failure | Detection | Response |
|---|---|---|
| **Stale data** | Per-field staleness deadline exceeded | Mark `STALE`; strategies consuming it are suppressed; sustained staleness → `REDUCING` |
| **Duplicate events** | Content-derived deterministic IDs; dedup at the cache structure | Idempotent apply. Duplicates are counted, not errors |
| **WS reconnect** | Heartbeat timeout, socket close | Reconnect with jittered backoff; REST snapshot resync; nonce-gated delta replay; gap → full resubscribe |
| **Sequence gap** | `sequence != expected + 1` | Buffer, request snapshot, replay buffered deltas past the snapshot nonce; unrecoverable → mark instrument `SUSPECT` |
| **Clock drift** | Continuous comparison to venue server time | Warn, then `HALTED` past threshold |
| **Exchange outage** | Consecutive `OperationFailed`, or venue status endpoint | Stop new intents for that venue; keep reconciling; existing barriers still enforced locally; `REDUCING` if sustained |
| **API failure — deterministic** (`ExchangeError`) | Error classification at Gate C | Do **not** retry. Surface as a typed rejection, attribute to the intent |
| **API failure — unknown outcome** (`OperationFailed`) | Error classification at Gate C | **Never blind-retry.** Mark order in-flight, query venue state, resolve by reconciliation |
| **Partial fill** | `filled < amount` | First-class state. Executor barriers operate on filled quantity; residual below `min_notional` cannot be exited and is tracked as dust |
| **Rejected order** | Venue rejection | Typed rejection; attributed to intent; repeated rejections on one instrument trigger a protection lock |
| **Latency** | Per-hop measurement, decision → ack → fill | Budgeted per urgency class; breach cancels or downgrades; modeled explicitly in backtest |
| **Model failure** | Inference exception, timeout, schema mismatch, drift breach | Advisory packet absent → strategy falls back to its deterministic baseline. Never blocks |
| **LLM failure** | Timeout, malformed output, schema violation, budget breach | Same. Bounded retries, then absent. AI failure is degradation, never outage |
| **Corrupted state** | Invariant violation, reconciliation mismatch beyond tolerance | `HALTED` + forensic snapshot + explicit human resume |
| **Position mismatch** | Continuous position reconciliation vs. venue reports | Generate reconciliation events within evidence limits; unexplainable mismatch → `HALTED` |
| **Runaway strategy** | Order submission rate limit at the risk engine | Throttle, then protection lock, then `HALTED` |

---

## 10. Companion documents

| Document | Covers |
|---|---|
| [`REPOSITORY_RESEARCH.md`](REPOSITORY_RESEARCH.md) | Source-level findings for all nine reference systems |
| [`REPO_MATRIX.md`](REPO_MATRIX.md) | Decision matrix: borrow / avoid / risk / complexity / priority |
| [`ENGINEERING_DECISIONS.md`](ENGINEERING_DECISIONS.md) | ADRs with rationale, alternatives, and consequences |
| [`DATA_ARCHITECTURE.md`](DATA_ARCHITECTURE.md) | Ingestion, bitemporality, features, bias prevention |
| [`AI_ARCHITECTURE.md`](AI_ARCHITECTURE.md) | Multi-agent research, ML lifecycle, memory, containment |
| [`RISK_ARCHITECTURE.md`](RISK_ARCHITECTURE.md) | Risk engine, sizing, protections, kill switch |
| [`EXECUTION_ARCHITECTURE.md`](EXECUTION_ARCHITECTURE.md) | Orders, executors, venues, reconciliation, paper/live |
| [`TESTING_STRATEGY.md`](TESTING_STRATEGY.md) | Test tiers, bias audits, robustness, determinism |

---

# RECOMMENDED FINAL ARCHITECTURE

This section states exactly which concept is taken from which repository, and why. It is the
normative output of the audit.

## The one-paragraph statement

Build a **NautilusTrader-shaped event-driven kernel** — one kernel serving research, paper, and
live, with an event store as the durable authority, a cache as a write-through projection, and
a **risk engine that is a mandatory hop in the message topology rather than a function anyone
calls**. Behind it, put **Hummingbot's controller/executor split** so the deciding layer's
entire vocabulary is three declarative verbs and per-position barriers survive the death of
whatever decided to open the position. Reach venues through **CCXT's unified abstraction**,
wrapped in **Freqtrade's `_ft_has` quirks layer**, because CCXT normalizes the API surface and
not the semantics. Make paper trading **Freqtrade's dry-run**: a simulated venue behind the same
port, filling against real live book depth. Prove strategies with **Freqtrade's empirical
lookahead and recursive-bias auditors** and **VectorBT's walk-forward splitters and friction
parameters**, reporting a **distribution across fill and latency models** rather than a number.
Put every AI capability — **TradingAgents' multi-agent debate and two-phase reflective memory**,
**FreqAI's sliding-window retraining**, **FinRL's ensemble-selection-by-validation** — in an
outer advisory ring whose output type cannot express an order, and enforce **FinRL's
environment-clipping discipline** so the engine re-derives what actually executed rather than
trusting what was requested. Decompose the strategy layer with **Backtrader's Sizer/Analyzer
orthogonality**, and keep the venue port as small as **Lumibot's Broker ABC** so a new exchange
is a day's work.

## Adoption table

### From NautilusTrader — the skeleton

| Concept | Why | Rejected alternative |
|---|---|---|
| **RiskEngine as a mandatory topology hop** | The strategy layer holds no reference that reaches execution. Principles 3, 4, and 5 become structural facts rather than review checklist items. This is the single most important decision in the design | Risk as a library the strategy calls — one forgotten call, or one code path added under deadline, and the guarantee is gone |
| **One kernel across Backtest/Sandbox/Live** | Research/live parity by construction. A divergence bug cannot hide in a mode-specific branch because there are no mode-specific branches above the port | Separate backtest and live engines — universally regretted; they always drift, and the drift is found in production |
| **Event store as durable authority; cache as projection** | Satisfies "every decision logged" structurally. Capture at the bus dispatch boundary cannot be forgotten. Recovery is snapshot + replay + reconcile | Logging as a cross-cutting concern added later — always incomplete exactly where it matters |
| **Exhaustive order state machine, `Result`-returning** | An unlisted `(status, event)` pair is an error, not a silent state corruption. Nautilus's table encodes *observed venue misbehaviour* ("Real world possibility"), which is what a real state machine must do | Status as a mutable string field set by whichever handler ran last |
| **`TradingState {Active, Reducing, Halted}`** — we extend to four | `Reducing` is the insight: a binary halt strands open positions, which is often more dangerous than the triggering condition. Graduated states let the system de-risk without a human | A boolean `enabled` flag |
| **Execution reconciliation with evidence-gated economics** | The venue is the source of truth. Recover what can be proven; explicitly decline to fabricate PnL that cannot be. Deterministic synthetic IDs make replay idempotent, which is the real answer to duplicate events | Trusting local state; or worse, guessing at unprovable history to make the numbers look complete |
| **`Clock` port (`TestClock`/`LiveClock`)** | Prerequisite for determinism and for parity. Impossible to retrofit | `datetime.now()` in domain code |
| **Fail-fast on invalid domain values** | "One incorrect price, timestamp, or quantity" propagates into sizing, orders, and backtests. Reject at construction | Permissive parsing with downstream `if` guards |
| **Assurance tiering** | Concentrate property tests, fuzzing, and formal invariants on risk and execution paths; do not pay that cost everywhere | Uniform coverage targets, which under-test the paths that matter |
| **Seeded deterministic simulation of concurrency** | The only practical way to test reconciliation orderings, shutdown drains, and startup races. Record the failing seed, replay the failure | Hoping CI flakes are flakes |

**Explicitly not adopted:** Rust/Cython/PyO3 for v1; `panic="abort"` as a Python idiom; the
full three-report adapter surface for every venue at the start; the complete order-type matrix.

### From Hummingbot — the decision/execution boundary

| Concept | Why |
|---|---|
| **Controller emits declarative actions onto a queue; never places an order** | The AI containment boundary, arrived at for reasons unrelated to AI. A three-verb vocabulary (`Create`/`Stop`/`Store`) is small enough to validate exhaustively |
| **Per-position executor owning its own barriers** | Stop-loss, trailing stop, take-profit, and time limit run on the *executor's* loop, in priority order, with status re-checks between each. If the decision layer stalls or crashes, positions are still protected. This is a fail-safe property, not a convenience |
| **Barrier guard on `min_order_size` / `min_notional_size`** | A dust position cannot be exited. Pretending otherwise produces an infinite retry loop against a venue that will always reject |
| **`BudgetChecker` with incremental collateral locking** | Batch validation where each approval reduces the balance the next candidate sees. Without it, N individually-affordable orders are approved and collectively over-allocate |
| **`force_stop_with_position_hold`** | Under a shutdown deadline: best-effort cancel, synchronously snapshot residual exposure, hand it to the position store, mark `POSITION_HOLD` (or `FAILED` if nothing executed). Exposure survives the process *and* the abnormal end stays visible |
| **`evaluate_max_retries` after every control task** | Bounded retry as a loop invariant rather than scattered try/except |
| **`CloseType` on every closure** | Machine-readable attribution for free |

**Explicitly not adopted:** v1 Cython framework; global settings singletons inside domain
models; `ExecutorFilter` as an embedded query language; hand-written connectors as the default
path; the Gateway service.

### From CCXT — the venue abstraction

| Concept | Why |
|---|---|
| **Unified exchange interface** | 100+ venues for the cost of one integration. For a research and paper-trading platform, breadth beats the last 20% of semantic fidelity |
| **`ExchangeError` vs `OperationFailed`** | *The* distinction that governs retry safety. Deterministic refusal → never retry, surface it. Unknown outcome → never blind-retry, reconcile instead. `DuplicateOrderId` existing as a named error is the industry telling us how often this is gotten wrong |
| **Four-valued capability map incl. `'emulated'`** | `'emulated'` warns that `editOrder` is cancel-then-create and therefore **not atomic**. A boolean capability flag would hide a real correctness hazard |
| **`info` — the raw payload on every record** | Our normalization will be wrong about something. The raw record is what makes that recoverable instead of lost |
| **`precision` and `limits` surfaced to the risk engine** | Reject unfillable orders before the round trip, and keep the order log free of avoidable rejections |
| **Weighted leaky-bucket + rolling-window throttling** | Endpoints have different costs; client-side queueing is cheap and a rate-limit ban is an outage |
| **Nonce-gated snapshot/delta book reconciliation** | The canonical, correct solution to reconnects and duplicate deltas |
| **Deduplicating cache structures** | Dedup as a property of the structure, so consumers cannot forget it |

**Explicitly not adopted:** the transpilation authoring model; `Order.status`'s three states as
our internal model (we re-lift into the Nautilus-style machine); implicit method generation;
trusting normalization over `info`.

### From Freqtrade — validation, operations, and paper trading

| Concept | Why |
|---|---|
| **Empirical lookahead analysis** | Re-run the backtest with data truncated before each signal; if the signal disappears, the strategy read the future. Strategy-agnostic, needs no code inspection, and catches bugs in code you did not write. This is the only *empirical* answer to principle 10 found in the entire audit |
| **Recursive / warm-up stability analysis** | Vary `startup_candle_count` and compare the last indicator row. If it moves, live and backtest will silently disagree forever. The most common cause of backtest/live divergence, and the only tool that measures it |
| **Dry-run inside the exchange adapter** | Paper trading substitutes at the port. `create_order` branches at the last possible moment; everything above is byte-identical. Fills walk the **real live L2 book** and clamp to a worst rate, so slippage comes from observed depth, not a constant |
| **`_ft_has` venue-quirks table** | CCXT normalizes the API but not the semantics. `ohlcv_partial_candle`, `ohlcv_volume_currency` (base vs quote — silently corrupts every volume signal if wrong), `trades_pagination`, `stoploss_blocks_assets`, and `exchange_has_overrides` (a table that overrides CCXT's own `has`). Venue knowledge belongs in a reviewable table |
| **`IProtection` → time-boxed `(lock, until, reason)`** | Graduated, self-recovering, auditable degradation. Far better than a boolean stop |
| **Windowed drawdown computed against pre-window state** | Their `MaxDrawdown` reconstructs `actual_starting_balance` from all prior closed trades. Windowed risk metrics computed in isolation are simply wrong |
| **FreqAI: the ML backtest *is* the sliding retrain loop** | There is no mode where a model is fit once on all history. The backtest measures the process that runs live. Models keyed by training-window end; feature-schema validated on load so a stale artifact cannot silently produce garbage after a refactor |
| **Multi-objective loss with a low-trade-count penalty** | An optimizer left alone finds four trades with a spectacular Sharpe. Penalising low trade counts is a direct structural defence against overfitting to noise |
| **Declarative attributes with imperative escape hatches** | Zero code for the common case; a hook for the exception. Copy the graduation exactly |
| **Operational commands as a first-class deliverable** | `backtesting-analysis`, `lookahead-analysis`, `recursive-analysis`, `hyperopt-show`, `show-trades`. Operability is not an afterthought |

**Explicitly not adopted:** the DataFrame-plus-string-columns strategy API (it is *why* the
bias auditor is necessary — we take the auditor and reject the API that requires it);
candle-close-only cadence; single-strategy-per-process.

### From TradingAgents — the AI plane

| Concept | Why |
|---|---|
| **Two-phase decision journal (pending → outcome-resolved)** | Decisions logged `pending` at t0; resolved with realized outcome and reflection at t1; **only resolved entries are ever re-injected into a prompt**. A leakage-free feedback loop. The single most transferable idea in that repository |
| **Bounded, budgeted reflections** | "2-4 sentences... every word must earn its place." Memory that grows without bound destroys the context it exists to enrich |
| **Split context injection** | Full detail for same-instrument history; reflections only for cross-instrument lessons |
| **Typed structured output at every hand-off, with `render_*` back to a stable shape** | Prose is for humans; types are for machines. Downstream consumers read one shape regardless of provider |
| **Never LLM-parses-LLM** | They deleted an entire LLM call once structured output made the rating deterministically parseable. If you control the schema, parse the schema |
| **Tool-differentiated roles** | Role separation enforced by *capability*, not by prompt. An analyst that cannot reach a data source cannot misuse it |
| **Hard-counter debate termination** | A model asked "are we done?" will sometimes say no forever |
| **Deterministic ground-truth snapshots anchoring numeric claims** | Their `market_data_validator` exists because analysts confabulated exact numbers. Note their own defensive re-filtering: a verification path that trusts its inputs is not a verification path |
| **Cache keys that fold in computation *shape*** | Their checkpoint `signature` includes analyst selection and debate depth. Generalizes to every cache we build: the key must cover the shape of the computation, not just its inputs |
| **Declarative model-capability table** | Same shape as CCXT `has` and Freqtrade `_ft_has`. Three domains, one answer |
| **Two-tier model routing** | Cheap models for breadth, expensive models where a decision is actually made |
| **Total routing tables for model-influenced control flow** | Their issue #1088: an LLM-influenced label used as a routing key with a partial map is a latent mid-run crash |

**Explicitly not adopted:** prose blobs as the inter-agent contract; equity-market assumptions;
serial analyst execution; regex-parsed markdown as the memory substrate.

### From VectorBT — research tooling

| Concept | Why |
|---|---|
| **The `log_dt` record shape** | Pre-state + request + post-state + result + `res_status_info`. One row answers what was asked, what state we were in, what happened, why, and what changed. This is the audit shape for principle 6; we extend it with decision provenance |
| **`val_price` separate from execution price** | A lookahead control hiding in plain sight. Valuing and executing at the same price means sizing with information you only had at the moment you traded |
| **`reject_prob` as a simulation parameter** | Stochastic order rejection modeled in the backtest, not discovered in production |
| **`min_size` / `size_granularity` / `allow_partial` / `lock_cash`** | Friction as first-class parameters rather than an afterthought |
| **`ConflictMode` / `DirectionConflictMode` / `CallSeqType`** | Bar-level ambiguity made explicit. `CallSeqType` in particular — when cash is constrained and several assets signal on one bar, *fill order changes the result*, and most frameworks pick an arbitrary column order and never mention it. Making it a parameter turns a hidden bias into a measurable one |
| **`RollingSplitter` / `ExpandingSplitter` producing index ranges** | Walk-forward becomes a dimension rather than a nested loop |
| **Vectorized sweeps for candidate search** | Millisecond backtests are what make bootstrap, neighbourhood-stability, and Monte Carlo practical at all |
| **Risk-adjusted metric library** | Sharpe, Sortino, Calmar, Omega, tail ratio, VaR, CVaR, drawdown records with duration and recovery |

**Explicitly not adopted:** vectorized simulation as the *only* engine (it cannot express
resting, partially-filled, amended orders — survivors must be re-confirmed on the event
engine); accessor/metaclass machinery; 45-parameter signatures; Numba in the core domain.
**And: no source is vendored** — VectorBT is Apache 2.0 *with Commons Clause*, which is not OSI
open source. We learn from the design and write our own code.

### From FinRL — the containment discipline and the learning loop

| Concept | Why |
|---|---|
| **The engine re-derives what actually executed** | The agent's action is clipped to what is holdable and affordable; costs applied unconditionally; executed — not requested — size updates state. The RL agent cannot express an illegal trade. Third independent arrival at "AI proposes, deterministic system disposes" |
| **A systemic regime override that ignores the model** | Turbulence above threshold liquidates regardless of what the policy wants. A circuit breaker living *below* the intelligence. Exactly the relationship we want between risk and AI |
| **Risk thresholds calibrated on in-sample data only** | Their turbulence threshold is the 90th percentile of *training* turbulence. Calibrating a risk parameter on the evaluation window is leakage that looks like prudence |
| **Train / validate / trade as three disjoint windows** | Model selection uses only validation; the trade window is never seen before it is traded |
| **Ensemble selection by out-of-sample validation metric** | Train N candidates, select by validation performance, deploy for one window, carry portfolio state across handovers so a model switch does not silently liquidate. Directly transferable to non-RL models |
| **Library-agnostic agent facade** | The trading system depends on the facade, never on a specific ML library |

**Explicitly not adopted:** the environment god-class; array-index state addressing; **reward as
raw PnL** (trains for unbounded risk — any reward must be risk-adjusted and drawdown-penalised);
CSV files as an interface; and RL as the primary decision-maker at all — it is
sample-inefficient, brittle under distribution shift, and near-impossible to explain per trade.
It may be one advisory signal among several.

### From Backtrader — decomposition

| Concept | Why |
|---|---|
| **`Sizer` as a first-class, swappable component** | Signal generation and position sizing are different problems with different failure modes. A strategy with a good edge and bad sizing loses money, and you cannot debug that if they are one function |
| **`Analyzer` computing metrics by observing** | Metrics are never computed by the thing being measured. Analyzers subscribe to the same notifications and expose `get_analysis()` |
| **`CommInfoBase` — stock-like vs futures-like economics** | Cash outlay = size × price versus margin + multiplier. Crypto perpetuals are futures-like *with funding*, so this distinction is directly load-bearing for us |
| **Volume-capped fillers (`BarPointPerc`)** | You cannot buy the whole bar. Distributing bar volume across the high–low range approximates how much traded *at your price*. Most bar backtests assume unlimited fill at the touch, and it is a large part of why they overstate |
| **Explicit warm-up (`prenext`/`nextstart`)** | Indicator warm-up made visible; the same concern as `startup_candle_count` |
| **`add_order_history`** | Replay a known order sequence to verify accounting independently of the strategy |

**Explicitly not adopted:** the metaclass system; the `lines` structure with `[0]` = now and
`[-1]` = previous plus runtime-synthesised attributes; single-process design; its live trading.

### From Lumibot — port sizing and lifecycle

| Concept | Why |
|---|---|
| **A Broker port small enough to actually implement (~12 methods)** | Nautilus's adapter surface is richer and more correct and takes far longer. For a platform whose main risk is never shipping, a tractable port matters. We start at Lumibot's size and grow toward Nautilus's rigour per venue as it earns it |
| **`BacktestingBroker(Broker)`** | The backtest engine is just another implementation of the same port. Independent confirmation of the parity pattern |
| **Wiring-time environment coherence validation** | A live data source paired with a backtesting broker raises at construction. Incoherent wiring fails loudly rather than producing plausible nonsense |
| **`on_bot_crash` / `on_abrupt_closing`** | The strategy gets a chance to react to its own death: flatten, alert, persist |
| **Capability restriction by lifecycle phase** | Order-mutation APIs *physically blocked* during phases where trading is not permitted. Enforcement beats convention |
| **Uniform lifecycle instrumentation via decorator** | Every hook wrapped, without per-hook boilerplate |
| **A small explicit domain vocabulary** | `Asset`, `Bars`, `Order`, `Position`, `TradingFee` |

**Explicitly not adopted:** the `Broker` god-class (keep the interface, push telemetry, cash
events, corporate actions, calendars, caches, cleanup, and parsing into collaborators); the
15-module backtesting-class explosion; equity market-hours cadence as the default;
import-time credential loading.

## What is deliberately *not* built

Stating non-goals is part of the design.

- **No HFT / latency-arbitrage capability.** Python, CCXT, and a research-first design are
  wrong for sub-millisecond. Attempting it would compromise every other property.
- **No LLM in the order path.** Not on a fast model, not with a timeout, not "just for
  confirmation." The AI plane is off-path, always.
- **No automated promotion to live.** A human authorizes, and is shown the robustness
  distribution rather than a headline number.
- **No profitability claims.** Not in documentation, not in reports, not in metric names.
  Reports show risk-adjusted distributions with uncertainty intervals.
- **No strategy code generated by an LLM and executed.** AI emits `StrategySpec` — declarative,
  schema-validated, bounded. Generated code that executes is a remote-code-execution surface
  with a trading account attached.
- **No vendored source from any reference repository.** Ideas are re-implemented. (VectorBT's
  Commons Clause makes this a legal requirement as well as a hygiene one.)
- **No unified "one true strategy."** The platform is infrastructure for evaluating many
  strategies honestly, most of which will not survive the gates. That is the system working.
