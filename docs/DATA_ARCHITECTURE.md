# Data Architecture

Covers requirements 1 (data ingestion), 2 (market state), 3 (feature engineering),
4 (technical analysis), 5 (fundamental/macro), 6 (news/sentiment), and the bias-prevention
principles (10, 11, 12).

Design sources: NautilusTrader (cache/catalog split, timestamp discipline), CCXT (normalization,
`info` retention, nonce-gated book reconciliation, deduplicating caches), Freqtrade (`_ft_has`
quirks, warm-up as a correctness parameter), VectorBT (point-in-time splitting), TradingAgents
(deterministic verification snapshots).

---

## 1. The governing rule

> **Every record must answer: when did this happen, when did we learn it, where did it come
> from, and how much do we trust it?**

Four fields, mandatory, on every ingested record, enforced at construction:

| Field | Meaning | Source of truth |
|---|---|---|
| `ts_event` | When the event occurred, per the venue | The venue |
| `ts_init` | When we received it | Us |
| `source` | Venue, endpoint, transport (WS or REST) | Us |
| `quality` | `OK` / `ESTIMATED` / `STALE` / `GAP_FILLED` / `SUSPECT` / `BACKFILLED` | Our validators |

Plus `raw` — the undecoded source payload, always (CCXT's `info` rule).

A record without a venue-supplied `ts_event` is stamped with `ts_init` **and flagged
`ESTIMATED`**. It is never silently promoted to look venue-timestamped. This one rule prevents a
large family of subtle backtest errors, because an estimated timestamp is exactly the kind of
thing that quietly becomes a lookahead when someone later sorts by it.

---

## 2. Ingestion

### 2.1 Transport model

Two transports with different roles, never treated as interchangeable:

- **WebSocket** — the primary stream. Low latency, ordered per-channel, lossy across reconnects.
- **REST** — the authority for backfill, snapshots, and reconciliation. Higher latency, rate
  limited, but requestable for a specific range.

WS is what we *watch*; REST is what we *verify against*. Anything derived only from WS and never
verified against REST is a single point of silent failure.

### 2.2 The ingestion pipeline

```
  raw frame
      │
      ▼
 [1] DECODE ─────── malformed → quarantine + counter + alert (never dropped silently)
      │
      ▼
 [2] NORMALIZE ──── to internal type; RETAIN `raw` verbatim
      │
      ▼
 [3] VALIDATE ───── NaN / infinity / negative price / negative size /
      │             timestamp outside plausible bounds → reject + quarantine
      │             (fail-fast on invalid domain values — principle 16)
      ▼
 [4] DEDUPLICATE ── content-derived key; duplicates counted, not errors
      │
      ▼
 [5] SEQUENCE ───── venue sequence/nonce continuity check
      │                     │
      │              gap detected
      │                     ▼
      │             buffer deltas → REST snapshot → discard deltas at or
      │             below snapshot nonce → apply remainder
      │             (unrecoverable → mark instrument SUSPECT, alert)
      ▼
 [6] TIMESTAMP ──── assign ts_init; measure venue-vs-local drift
      │
      ├──────────► DataCatalog   (durable, bitemporal, append-only)
      ├──────────► MarketState   (in-memory projection, staleness-tracked)
      └──────────► MessageBus    (typed events to subscribers)
```

Each stage emits counters. Stage 1 and 3 rejections are **quarantined**, not discarded — a
malformed frame is evidence about a venue change, and discarding it destroys the only clue.

### 2.3 Deduplication

Deduplication is a property of the storage structure, not of the consumer (CCXT's `Cache.ts`
rule — consumers written against a deduplicating structure cannot forget to deduplicate).

| Data type | Dedup key | Structure |
|---|---|---|
| Trades | `(venue, instrument, trade_id)` | Bounded ring + hashmap |
| Bars | `(venue, instrument, timeframe, ts_open)` | Keyed by open time; the still-forming bar **replaces**, never appends |
| Book deltas | `(venue, instrument, nonce)` | Nonce-gated; monotonic |
| Order events | `(venue, order_id, event_type, ts_event)` | Content hash |
| Fills | `(venue, trade_id)` | Content hash |
| Funding | `(venue, instrument, funding_time)` | Keyed |

The bar rule matters and is easy to get wrong. A venue streaming a partial candle sends the
same `ts_open` repeatedly with growing volume. Appending produces duplicate bars; replacing
produces one correct bar. Freqtrade's `ohlcv_partial_candle` flag tells us per-venue whether the
last bar is still forming — and **a still-forming bar must never be treated as closed**, because
that is lookahead of the most direct kind.

### 2.4 Order book maintenance

Standard nonce-gated reconstruction, from CCXT's `ws/OrderBook.ts`:

```
subscribe → buffer deltas
request REST snapshot (with nonce)
discard buffered deltas where delta.nonce <= snapshot.nonce
apply remaining buffered deltas in nonce order
stream live deltas, asserting nonce == last + 1
   on gap → clear, resubscribe, repeat from the top
```

Books carry `checksum` verification where the venue provides it. A checksum failure is a
**resubscribe**, never a repair — a book you have patched over a checksum failure is a book you
cannot trust, and it silently poisons every downstream depth calculation.

### 2.5 Clock drift

Venue server time is sampled on a schedule and on every REST round trip (using the round-trip
midpoint to estimate offset).

| Drift | Action |
|---|---|
| `< warn_ms` | Recorded as a metric |
| `warn_ms .. halt_ms` | Alert; time-sensitive order types (short TIF, time-limit barriers) disabled |
| `> halt_ms` | `TradingState → HALTED` |

A system that does not know what time it is cannot evaluate a time-boxed order, cannot decide
whether data is stale, and cannot honour a time-limit barrier. Halting is correct.

### 2.6 Backfill and gap repair

Gaps are detected by continuity checks against the expected bar cadence, and repaired from REST
history. Repaired records are marked `GAP_FILLED` and **carry both the original gap boundary and
the repair timestamp**. A backtest can then be run with `GAP_FILLED` data included or excluded,
and the difference is itself a robustness measurement.

Repaired data is never marked `OK`. Laundering a repair into a clean record destroys the ability
to ask "how much of this result depends on data we invented?"

---

## 3. Storage

### 3.1 Three stores, three questions

| Store | Question | Shape | Authority |
|---|---|---|---|
| `DataCatalog` | "What did the market do?" | Columnar (Parquet), partitioned `venue/instrument/type/date` | Yes, for market data |
| `EventStore` | "How did we get here?" | Append-only ordered log, per-run sequenced | Yes, for system state |
| `MarketState` (Cache) | "What is true now?" | In-memory typed projection | **No** — rebuildable |

Keeping these separate is what makes the audit trail survive. Market data volume is enormous and
its access pattern is analytic; system state volume is small and its access pattern is ordered
replay. Storing them together forces one of the two to be inefficient and tends to result in the
system-state log being trimmed — exactly the data you need after an incident.

### 3.2 Bitemporality

Every catalog row is keyed by both `ts_event` and `ts_init`. This supports the query that
matters for honest research:

> *"Reconstruct the market state as we knew it at wall-clock time T"* —
> `SELECT ... WHERE ts_event <= T AND ts_init <= T`

Not merely `ts_event <= T`. The difference is the entire class of bugs where a backtest uses a
correction, a late-arriving trade, or a revised fundamental value that did not exist yet at the
decision moment. A revision that arrived on Tuesday is not available to a decision made on
Monday, even though it describes Monday.

### 3.3 Data vintages

A **vintage** is an immutable, content-hashed snapshot of the catalog used by a research run.
Every backtest records its vintage hash. Re-running against the same vintage reproduces exactly;
re-running against a newer vintage may not, and the difference is attributable to data revision
rather than to code.

Without vintages, "the backtest changed and I don't know why" is unanswerable, and it is the
single most common cause of lost confidence in a research pipeline.

### 3.4 Point-in-time universe (survivorship bias)

`UniverseService` stores every instrument ever seen, with `listed_at`, `delisted_at`,
`renamed_from`, `renamed_to`, and status history.

`universe_at(T)` returns instruments live at `T`. Delisted instruments remain fully queryable
with their delisting timestamp and, where recoverable, their final price and delisting
circumstances (voluntary, insolvency, regulatory, migration).

Crypto-specific hazards this addresses:

- Tokens that went to zero and were delisted — invisible if you build a universe from today's
  listings, and they are exactly the instruments that would have hurt.
- Tokens that migrated contracts or renamed (a rename treated as a delisting plus a new listing
  fabricates a gap; a rename treated as continuity fabricates a history).
- Exchanges that themselves failed, taking their instrument history with them. Where an exchange
  is gone, its data is marked `SUSPECT` and the exchange's failure date is recorded, so a study
  can choose to exclude it.

The default for any research run is the point-in-time universe. Using today's listings requires
an explicit flag and is recorded in the run manifest.

---

## 4. Market state

`MarketState` is the live projection. Every field carries `ts_event`, `ts_init`, and a
**staleness deadline** appropriate to its type.

| Field | Typical deadline | On breach |
|---|---|---|
| Best bid/ask | seconds | Mark `STALE`; suppress dependent strategies |
| Order book | seconds | Mark `STALE`; depth-dependent sizing disabled |
| Last trade | tens of seconds | Mark `STALE` |
| Bars | 1.5 × timeframe | Mark `STALE` |
| Funding rate | funding interval | Mark `STALE` |
| Instrument definitions | hours | Refresh; if refresh fails, halt new positions on that instrument |
| Account / balances | tens of seconds | Force reconciliation |

**Stale data is a first-class state, not an absence.** A strategy reading a stale field gets a
value flagged `STALE` and is suppressed by policy; it does not get a `None` to mishandle, and it
does not get a stale value that looks fresh. Sustained staleness across an instrument set
escalates to `REDUCING`.

`MarketState` is rebuilt from `DataCatalog` + `EventStore` on restart and then reconciled
against the venue. It is never the authority for anything.

---

## 5. Feature engineering

### 5.1 The feature contract

Every feature declares, as data:

```
FeatureDefinition
  feature_id, version
  inputs: list[DataRequirement]      # what data, what timeframe, what venue
  warmup_bars: int                   # MANDATORY — see §5.3
  publication_lag: Duration          # for non-market data (news, on-chain, macro)
  causality: STRICTLY_CAUSAL | REQUIRES_AUDIT
  computation: pure function
  output_range: (min, max) | None
  null_policy: PROPAGATE | ZERO | FORWARD_FILL(max_gap)
```

`causality: STRICTLY_CAUSAL` is a claim that the feature at time `t` reads only data with
`ts_available <= t`. It is **verified**, not trusted: the bias auditor (see
[`TESTING_STRATEGY.md`](TESTING_STRATEGY.md)) recomputes the feature on truncated data and
compares. A feature that cannot pass this check is marked `REQUIRES_AUDIT` and cannot be used by
a strategy promoted past `RESEARCH`.

### 5.2 Point-in-time correctness

The mechanical rule:

> A strategy evaluating at decision time `T` may read a `FeatureVector` only if
> `ts_available <= T`.

`ts_available = ts_event + publication_lag`, where the lag is declared per source:

| Source | Typical lag | Why |
|---|---|---|
| Venue OHLCV (closed bar) | bar duration | The bar is not knowable until it closes |
| Venue trades | ~0 | Streamed as they occur |
| Funding rate (settled) | settlement time | The realized rate is not known until settlement |
| Funding rate (predicted) | ~0 | But it is a *prediction* and must be labelled as one |
| On-chain aggregates | block confirmation + indexer lag | Indexers lag, sometimes by hours |
| News | publication timestamp + our ingestion lag | The publication timestamp is the venue's claim, not ours |
| Macro releases | scheduled release time | Never the "as-of" period the figure describes |

The macro row is the one that catches people. A figure describing January is released in
February. Keying it to January is a month of lookahead, and it looks completely reasonable in a
dataframe.

### 5.3 Warm-up as a correctness parameter

Every feature declares `warmup_bars`. A `FeatureVector` computed with insufficient history has
`warmup_satisfied = False` and **strategies must not consume it**.

This is enforced *and measured*. Freqtrade's recursive analysis is run in CI on every feature:
compute with increasing warm-up lengths, compare the final value, and require convergence within
tolerance at the declared `warmup_bars`. A feature whose value is still moving at its declared
warm-up has a wrong declaration, and it will behave differently live (bounded history) than in
backtest (full history) — silently, forever.

This is the most common cause of backtest/live divergence in the entire problem domain, and it
is cheap to detect and nearly impossible to notice without the tool.

### 5.4 The four analysis families

All four emit the same `FeatureVector` type. The distinction is in their inputs and their lag
characteristics, not in their interface — a strategy consumes macro features exactly the way it
consumes technical ones.

**Technical** (requirement 4) — price and volume derived. Trend, momentum, mean reversion,
volatility, volume profile. Lowest lag, highest availability, most prone to warm-up instability
(anything with an IIR component: EMA, RSI, MACD, ATR).

**Microstructure** — spread, depth imbalance, trade-flow imbalance, realized volatility,
effective vs quoted spread. Requires book and trade data; the most sensitive to gaps and stale
data, and the most likely to be wrong if the book reconstruction is wrong.

**Crypto-native macro/fundamental** (requirement 5) — the crypto analogue of fundamentals, and
the one place where borrowing equity-market thinking from TradingAgents would be a mistake:

| Feature family | Notes |
|---|---|
| Funding rate & funding basis | Perpetual-specific; both realized and predicted, labelled distinctly |
| Perpetual/spot basis; futures term structure | Requires synchronized cross-venue snapshots |
| Open interest, OI change | Venue-reported; definitions differ across venues (contracts vs notional) |
| Liquidation volume | Venue-reported and frequently incomplete; treat as `ESTIMATED` |
| Aggregate on-chain metrics | Heavy indexer lag; lag must be declared honestly |
| Exchange netflows, stablecoin supply | Attribution is noisy; useful as regime context, weak as a signal |
| Cross-asset macro (rates, DXY, equity risk proxies) | Scheduled release lag; never key to the described period |

Note that "fundamental analysis" for a crypto asset is a much weaker concept than for an equity
— there is no balance sheet, no cash flow statement, no earnings. Treating funding, basis, and
OI as the fundamental layer is the honest mapping, and the design says so rather than pretending
otherwise.

**News and sentiment** (requirement 6):

- Every item carries a **publication timestamp** and an **ingestion timestamp**, and the two are
  never conflated. Backdated or corrected items are appended, not overwritten.
- Sentiment scoring is versioned. A re-scored corpus is a **new feature version**, not a
  rewrite. Otherwise a backtest run today against a corpus re-scored last week is
  irreproducible, and nobody will notice.
- Deduplication across syndicated sources by content similarity — otherwise a single wire story
  republished by forty outlets reads as forty independent signals, which is precisely backwards.
- Source reliability is tracked and exposed as a feature input, not silently baked into a score.
- **Explicit non-goal:** the platform does not attempt to detect coordinated promotion, paid
  content, or market manipulation in social feeds. It records source and reach and lets
  downstream consumers weight accordingly.

### 5.5 Feature store

- **Offline** — materialized, versioned, keyed by `(feature_set_version, data_vintage,
  instrument, ts_event)`. Cached with a key that folds in the *computation shape*, not just the
  inputs — TradingAgents' checkpoint-signature rule generalized. A cache that ignores the shape
  of the computation will serve a stale result after a refactor, and nothing will look wrong.
- **Online** — the same code path, computed incrementally from `MarketState`.

**Parity test:** offline and online computation of the same feature over the same window must
agree within tolerance. This runs in CI. It is the mechanism that keeps training-time and
serving-time features from drifting apart — the classic ML production failure, and one that
produces a model that is subtly wrong in a way no offline metric will reveal.

---

## 6. Bias prevention summary

| Bias | Mechanism | Verification |
|---|---|---|
| **Lookahead** | `ts_available` gating; `TestClock` driven by data; no wall-clock in domain code | Empirical lookahead audit: re-run truncated, compare signals |
| **Warm-up / recursive** | `warmup_bars` declared and enforced | Recursive analysis in CI; require convergence at the declared length |
| **Data leakage (ML)** | Transforms fit on train only; walk-forward as the sole evaluation mode; selection on a disjoint validation window | Fold-boundary assertions; feature-schema hash checked at model load |
| **Revision leakage** | Bitemporal storage; `ts_init <= T` in every research query | Query linting; vintage hashes in the run manifest |
| **Survivorship** | Point-in-time universe with delisted instruments retained | Universe-composition report per run; today's-listings mode requires an explicit flag |
| **Selection bias in reporting** | All runs recorded, including failures | Run registry; report the count of configurations tried alongside any result |
| **Partial-bar leakage** | `ohlcv_partial_candle` per venue; forming bars never treated as closed | Ingestion assertion; bar-closure conformance test per venue |
| **Cross-venue timestamp skew** | Per-venue drift measurement; skew-aware cross-venue joins | Skew report; joins outside tolerance fail rather than silently mis-align |

---

## 7. Data quality monitoring

Continuously computed, alertable, and — importantly — **recorded into the run manifest** so a
research result carries the quality of the data that produced it:

- Gap count and total gap duration, per instrument per day
- Duplicate rate per stream
- WS reconnect count and mean reconnect duration
- Sequence-gap count and unrecovered-gap count
- Clock drift distribution per venue
- Staleness-breach count per field
- Quarantine rate (malformed frames), with a per-venue breakdown
- Cross-source disagreement rate (where two sources cover the same instrument)
- Book checksum failure rate

A backtest whose underlying data had a 3% gap rate is a different claim from one with 0.01%, and
the report must say which one it is.
