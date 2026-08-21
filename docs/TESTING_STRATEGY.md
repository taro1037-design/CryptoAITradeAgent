# Testing Strategy

Covers requirements 10 (backtesting), 11 (walk-forward validation), 12 (Monte Carlo /
robustness), and the verification of every design principle.

Design sources: NautilusTrader (assurance tiering, deterministic simulation testing),
Freqtrade (empirical lookahead and recursive-bias analysis, multi-objective loss),
VectorBT (walk-forward splitters, friction parameters, conflict-mode explicitness),
FinRL (train/validate/trade separation), Backtrader (order-history conformance).

---

## 1. Testing philosophy

Three commitments that shape everything below.

**Assurance is tiered.** NautilusTrader's principle: identify high-impact components, state
their invariants in plain language, codify those invariants as executable checks — and do *not*
pay that cost on every path. Uniform coverage targets under-test the code that matters and
over-test the code that does not.

| Tier | Components | Required |
|---|---|---|
| **T0 — Critical** | Risk engine, order state machine, reconciliation, position/PnL accounting, collateral validation, clock | Unit + property + fuzz + invariant + deterministic simulation. Every invariant stated in prose and codified |
| **T1 — Core** | Execution engine, executors, venue adapters, feature store, ingestion | Unit + property + integration + conformance |
| **T2 — Supporting** | Strategies, sizers, analyzers, reporting | Unit + integration |
| **T3 — Advisory** | AI plane, models, research graph | Contract tests + eval harness + ablation. **Never gates the trading path** |

**A backtest is a measurement under assumptions, not a result.** The job of the research test
suite is to make the assumptions explicit, falsify them where possible, and report uncertainty.
A single number is never an acceptable output.

**Nothing in this suite validates profitability, and no test is named or reported as if it
does.** The suite validates correctness, robustness, and the absence of known biases. A strategy
that passes every gate has demonstrated that its measured behaviour is *honestly measured* — not
that it will make money.

---

## 2. Test tiers

### T0 invariants

Each of these is stated in prose, codified as an executable check, and run in CI.

**Risk engine**
- No `TradingCommand` reaches the execution endpoint without a `RiskVerdict` of `ALLOW` or `ALLOW_REDUCED`
- Every denial publishes an `OrderDenied` event
- In `HALTED`, no exposure-increasing command passes
- In `REDUCING`, no command that increases net exposure in an instrument passes
- Batch collateral validation never approves a set whose total exceeds available collateral
- Every check records its inputs and result, pass or fail

**Order state machine**
- Every `(status, event)` pair either produces a defined status or an explicit error
- No path reaches a terminal state twice
- `filled ≤ amount` at all times
- Total fill quantity equals the sum of fill events
- Replaying an order's events reproduces its state exactly

**Reconciliation**
- Reconciled position quantity matches the venue report within instrument precision
- Synthetic IDs are deterministic: identical logical events produce identical IDs
- Running reconciliation twice produces the same state as running it once (idempotence)
- Bounded history never produces a fabricated average entry price or realized PnL
- Trading is not enabled before startup reconciliation completes

**Accounting**
- Portfolio state recomputed from the event store equals the live projection
- `realized + unrealized + fees + funding` reconciles to equity change
- Perpetual funding is accrued at funding times, never as a closing cost

**Clock**
- No domain module imports a wall-clock function (static check)
- `TestClock` advancement is monotonic and totally ordered
- Two runs with identical seed and inputs produce identical event sequences

### Property-based tests

Generators over the domain, with invariants asserted across the generated space:

- Arbitrary order event sequences → the state machine never enters an undefined state
- Arbitrary intent batches → collateral is never over-allocated
- Arbitrary fill sequences → position and PnL accounting stays consistent
- Arbitrary precision and limit combinations → rounded quantities always satisfy venue constraints
- Arbitrary book delta sequences with gaps and duplicates → the book is either correct or marked `SUSPECT`, never silently wrong

### Fuzzing

Malformed venue payloads, truncated WS frames, out-of-order deltas, negative prices, NaN, huge
integers, unicode in symbol fields, unexpected nulls. The requirement is that the system rejects
and quarantines — it must never accept an invalid domain value, and it must never crash the
process on one.

### Deterministic simulation

NautilusTrader's DST, adapted. A seeded scheduler controls task ordering, timer firing, and
random draws. One seed determines the interleaving; varying the seed explores the space.

Targets: reconnect during order submission; reconciliation racing a live fill; shutdown draining
with orders in flight; startup ordering; venue events arriving out of order; duplicate delivery;
the clock jumping.

A failing seed is recorded and replayed. This is the only practical way to test concurrency in
the reconciliation and shutdown paths, and it converts "CI flaked" into "here is the exact
interleaving that broke it."

The determinism contract is documented, and — following their governance rule — **a change to
the contract is a breaking change reviewed as one.**

---

## 3. Bias auditing

The two auditors that catch what unit tests structurally cannot. Both are Freqtrade's, and both
are CI gates rather than optional tools.

### 3.1 Lookahead audit

**Method.** Run the backtest over the full range and record every signal. For each signal, re-run
with data truncated to just before that signal's timestamp. If the signal does not reappear, the
strategy read the future.

```
full_result = backtest(data[start:end])
for each signal in full_result:
    truncated = backtest(data[start : signal.ts])
    if signal not in truncated:
        report LOOKAHEAD_BIAS(signal, strategy, instrument, ts)
```

Also applied to indicators directly: compute over the full range, compute over a range truncated
at `t`, and compare the value at `t`. A difference means the indicator at `t` depends on data
after `t`.

**Why it matters.** It is empirical and strategy-agnostic. It catches `shift(-1)`, centred rolling
windows, whole-series normalization, mis-aligned merges, and resampling that includes the closing
bar — including in code nobody on the team wrote. No amount of code review reliably catches all
of these.

**Gate.** A non-zero lookahead count blocks promotion out of `RESEARCH`. There is no override.

### 3.2 Recursive / warm-up audit

**Method.** Compute features with increasing warm-up lengths and compare the *final* value.

```
base = compute(data, warmup=declared)
for w in [declared, 2×declared, 5×declared, 10×declared]:
    candidate = compute(data, warmup=w)
    diff = relative_difference(base.last_row, candidate.last_row)
    if diff > tolerance:
        report RECURSIVE_INSTABILITY(feature, warmup=w, diff)
```

**Why it matters.** If a feature's current value depends on how much history preceded it, then
live (bounded history) and backtest (full history) disagree — silently, permanently. Everything
with an IIR component does this to some degree: EMA, RSI, MACD, ATR, ADX. The audit quantifies
how much and at what length it converges.

This is the most common cause of backtest/live divergence in the problem domain, and it is
essentially undetectable without the tool.

**Gate.** Every feature must converge within tolerance at its declared `warmup_bars`. A
non-converging feature must either increase its declaration or be marked `REQUIRES_AUDIT` and
barred from promoted strategies.

### 3.3 Additional bias checks

| Check | Method |
|---|---|
| **Revision leakage** | Assert every research query filters on `ts_init <= T`, not merely `ts_event <= T`. Query linting plus a runtime assertion in `RESEARCH` |
| **Survivorship** | Compare results on the point-in-time universe against today's-listings. A large gap is itself the finding, and it is reported |
| **Partial-bar leakage** | Assert no strategy reads a bar whose `ts_close > decision_time`. Per-venue bar-closure conformance test |
| **Selection bias** | The run registry records every configuration tried. Any reported result carries the count of configurations searched |
| **Cross-venue skew** | Joins across venues assert timestamp skew is within the measured tolerance; outside it, the join fails rather than silently mis-aligning |
| **Feature parity** | Offline and online computation of the same feature over the same window must agree within tolerance |

---

## 4. Backtesting

### 4.1 The event-driven backtest is authoritative

Two engines, with a strict relationship:

| Engine | Role | Authority |
|---|---|---|
| **Vectorized sweep** | Fast candidate search across parameter space | **No** |
| **Event-driven kernel** | Full simulation with real order lifecycle | **Yes** |

Vectorized results are *candidates*. Every survivor is re-confirmed on the event-driven engine
before any further gate. The vectorized engine cannot express a resting order that partially
fills, is amended, and is finally cancelled — and that path is where execution cost actually
lives.

The event-driven backtest runs the **same kernel** as paper and live, with `SimulatedVenue` and
`TestClock` substituted. There is no separate backtest engine to drift.

### 4.2 What is modeled

| Effect | Model | Default |
|---|---|---|
| Fees | Maker/taker per venue and instrument, from real metadata | Real rates |
| Funding | Applied at real funding times, using real published rates | On, for perpetuals |
| Slippage | Book-walk (L2) or fill model (L1/bar) | Book-walk where data permits |
| **Liquidity consumption** | Depth consumed per level until fresh data | **On** |
| Partial fills | Depth-limited or volume-capped | On |
| Latency | Seeded submit/ack/fill distributions | On |
| Rejections | Probability plus deterministic rules | On |
| Outages | Injectable, seeded | Off by default; on in robustness runs |
| Bar-level conflicts | Explicit `ConflictMode` | Must be declared |
| Cross-asset fill order | Explicit `CallSeqType` | Must be declared |

`liquidity_consumption` defaults **on**. With it off, the same displayed size fills unlimited
simulated orders — a simulator that lets you buy the same 100 BTC ten times is not a simulator.

`ConflictMode` and `CallSeqType` **must be declared**, not defaulted. An entry and an exit on the
same bar, or several assets competing for constrained cash on the same bar, resolve differently
depending on a choice most frameworks make silently by column order. Forcing the declaration
turns a hidden bias into a stated assumption — and randomizing `CallSeqType` across runs turns it
into a measured one.

### 4.3 Backtest output

A backtest **never** reports a single number. Its output is:

- Full `DecisionRecord` set (pre-state, request, validation, execution, post-state, outcome)
- Risk-adjusted metrics **with uncertainty intervals**
- Realized cost decomposition: fees, slippage, funding, opportunity
- Fill quality: fill rate, partial rate, rejection rate, maker/taker mix
- Data quality report for the underlying vintage
- Full configuration hash, data vintage hash, code SHA, and seed
- Every assumption made explicit, including fill model and conflict resolution

---

## 5. Walk-forward validation

### Fold construction

VectorBT's splitters, three disjoint windows per fold (FinRL's separation):

```
Rolling:
  |--train--|--val--|--trade--|
       |--train--|--val--|--trade--|
            |--train--|--val--|--trade--|

Expanding:
  |--train--|--val--|--trade--|
  |------train------|--val--|--trade--|
  |----------train----------|--val--|--trade--|
```

| Window | Purpose | May be used for |
|---|---|---|
| `train` | Fit parameters, models, transforms | Fitting only |
| `validate` | Select among candidates | Selection only |
| `trade` | Measure | Measurement only — never seen before |

Rules:

1. Windows are **disjoint and ordered**. No overlap, no shuffling.
2. Transforms and models fit on `train` only.
3. Selection uses `validate` only. Selecting on `trade` is selecting the test set.
4. `trade` results are the only reported out-of-sample performance.
5. **Portfolio state carries across folds.** An artificial flat position at each boundary
   fabricates returns and costs that no real deployment would produce.
6. A **purge gap** separates windows where features have lookback, so a feature computed at the
   start of `validate` cannot read the end of `train`.

### Gate

Minimum **8 folds**. Reported per fold and in aggregate. Fold-to-fold dispersion is a primary
output, not a footnote: **a strategy whose performance varies wildly across folds has not been
validated, it has been sampled.** Consistency across folds is the signal; the mean across folds
is much weaker evidence than it appears.

### Selection objective

Never raw return. A composite in the shape of Freqtrade's `MultiMetricHyperOptLoss`:

- Risk-adjusted return (Sortino or Calmar — downside-aware)
- Drawdown penalty, weighted to penalize severely
- Profit factor and expectancy
- **Low-trade-count penalty** below a minimum
- **Fold-consistency term** rewarding low dispersion across folds

The trade-count penalty is a direct structural defence against overfitting. An optimizer left
alone will find a configuration with four trades and a spectacular Sharpe, and it will do so
reliably.

---

## 6. Robustness and Monte Carlo

A strategy that survives walk-forward has passed one path through history. Robustness testing
asks how much of that survival was luck.

| Test | Method | Failure signal |
|---|---|---|
| **Fill-model sweep** | Re-run across every fill model and slippage assumption | Result depends heavily on optimistic fills |
| **Latency sweep** | Re-run across latency distributions from optimistic to pessimistic | Result collapses under realistic latency |
| **Rejection sweep** | Vary `reject_prob` | Fragile to normal venue behaviour |
| **Fee sensitivity** | Re-run across fee tiers including worst-case | Edge is smaller than fee variation |
| **Trade-sequence bootstrap** | Resample trades with replacement, N=10,000 | Wide or negative confidence interval on the metric |
| **Block bootstrap** | Resample contiguous blocks to preserve autocorrelation | Same, but honest about serial dependence |
| **Entry-timing jitter** | Shift entries ±k bars | Result depends on exact timing |
| **Parameter neighbourhood** | Perturb every parameter ±10–20% | A sharp peak in parameter space is an overfit |
| **`CallSeqType` randomization** | Randomize cross-asset fill order | Result depends on arbitrary fill ordering |
| **Universe subsampling** | Random subsets of the instrument universe | Result driven by one or two instruments |
| **Regime partition** | Partition by volatility, trend, and funding regime | Works in exactly one regime and is undefended elsewhere |
| **Outage injection** | Inject venue outages and reconnects | State corruption or unhandled exposure |
| **Data-quality degradation** | Inject gaps, staleness, duplicates | Silent wrong behaviour rather than degradation |

### Reporting

Every metric is reported as a **distribution**: median, interquartile range, 5th and 95th
percentile, and worst case across the robustness suite.

**Point estimates are not reportable output.** A dashboard, a report, or a promotion review that
shows a single Sharpe number is showing the least informative summary of the available evidence,
and it systematically overstates.

### Gates

| Gate | Requirement |
|---|---|
| Parameter stability | Performance degrades smoothly, not sharply, across the parameter neighbourhood |
| Fill-model robustness | Survives the pessimistic fill model, not merely the optimistic one |
| Bootstrap confidence | Risk-adjusted metric's confidence interval excludes zero at the declared level |
| Regime coverage | Not catastrophic in any tested regime |
| Fold consistency | Dispersion across folds within threshold |
| Cost sensitivity | Survives worst-case fee tier |

---

## 7. Integration and conformance

### Venue conformance suite

Run against testnet before a venue is enabled. A venue that has not passed cannot be enabled in
`LIVE`.

- Instrument metadata: precision, limits, and contract size match observed behaviour
- Order lifecycle: submit → ack → fill, and every rejection path
- Partial fills and the residual/dust case
- Cancellation, including cancel racing a fill
- Modification: atomic where claimed, cancel-and-create where emulated — **verified, not assumed**
- Rate limits: our throttler stays under the venue's actual limits
- Book reconstruction: snapshot + delta + checksum
- Reconnect: WS drop and recovery with no lost or duplicated state
- Reconciliation: every report endpoint returns what the reconciler expects
- Every `VenueCapabilities` claim independently verified against the live venue

The last item matters most. A capability table that has never been checked against reality is a
table of assumptions, and the whole point of the table is that it is *knowledge*.

### Environment parity

The parity test that keeps the architecture honest:

```
Given identical inputs (same data, same seed, same config):
  RESEARCH run  ──┐
  PAPER   run  ──┼──► identical decision sequences
  LIVE(testnet)──┘
```

Divergence indicates an environment-specific code path, which is a defect regardless of whether
it currently causes harm. This test is the enforcement mechanism for the shared-kernel design; a
shared kernel that is never tested for parity is a shared kernel that will grow branches.

### Chaos and recovery

- Kill the process mid-order-submission → recover, reconcile, no duplicate or lost orders
- Kill during reconciliation → recover, reconcile again, idempotent result
- Corrupt the cache → detected, `HALTED`, recoverable from the event store
- Venue returns nonsense (negative prices, impossible quantities) → rejected and quarantined
- Clock jumps forward and backward → detected, `HALTED`
- Network partition during a fill → resolved by reconciliation, exposure correctly attributed
- Shutdown deadline with orders in flight → residual exposure persisted as `POSITION_HOLD`, abnormal end visible

---

## 8. AI plane testing (T3)

The AI plane never gates the trading path, so it is tested differently and its failures are
non-blocking by construction.

| Test | Purpose |
|---|---|
| **Contract tests** | Every AI output validates against its schema, or Gate A rejects it |
| **Ablation** | Every strategy runs with the AI plane disabled and still produces valid intents. **This is a hard gate** |
| **Gate A adversarial** | Malformed, stale, unbounded, uncited, self-contradictory packets are all rejected |
| **Citation resolution** | Every `EvidenceRef` in a sampled packet resolves to a real record |
| **Determinism measurement** | Identical inputs run N times; output variance is measured and reported, not asserted to zero |
| **Eval harness** | Held-out historical scenarios with known outcomes; measures directional accuracy and calibration |
| **Cost/latency budget** | Enforced per period; a breach is a Gate A rejection, not an exception |
| **Injection resistance** | Adversarial content in news and social inputs must not alter the structured output's bounds or produce unresolvable citations |
| **Memory isolation** | `PENDING` journal entries never appear in prompt context. Asserted directly |
| **Graph termination** | Debate always terminates within the round bound, under any model output |
| **Routing totality** | Every model-influenced routing key has a defined destination, asserted over the enum |

The ablation test is the load-bearing one. It is what makes every other AI failure a
degradation rather than an outage.

---

## 9. CI pipeline

```
COMMIT
  ├─ static: lint, types, banned symbols (wall clock, unseeded RNG in domain code)
  ├─ unit: all tiers
  ├─ property: T0 + T1
  └─ contract: AI schemas
       ↓ (minutes)
MERGE
  ├─ integration: kernel across all three environment contexts
  ├─ parity: RESEARCH vs PAPER on identical inputs
  ├─ deterministic simulation: fixed seed set
  ├─ feature parity: offline vs online
  ├─ recursive audit: all features
  └─ ablation: all strategies without the AI plane
       ↓ (tens of minutes)
NIGHTLY
  ├─ fuzz: extended corpus
  ├─ deterministic simulation: randomized seeds, failures recorded for replay
  ├─ venue conformance: all enabled venues against testnet
  ├─ chaos and recovery
  └─ lookahead audit: all strategies
       ↓
PRE-PROMOTION (per strategy, blocking)
  ├─ lookahead audit          → must be zero
  ├─ recursive audit          → all features converge at declared warm-up
  ├─ walk-forward             → ≥ 8 folds, dispersion within threshold
  ├─ robustness suite         → all gates
  ├─ ablation                 → passes
  └─ HUMAN REVIEW             → shown the distribution, not the headline number
```

The final human review is shown the robustness distribution, the fold dispersion, the
configuration-search count, and the data quality report. It is **not** shown a single headline
performance number, because the headline number is the least informative artifact the pipeline
produces and it reliably dominates a reviewer's attention when present.

---

## 10. What the tests do not establish

Stated plainly, because a test suite this extensive invites over-reading.

- **They do not establish profitability.** They establish that measurements are honest, biases
  are absent, and failures are handled. A strategy passing every gate may still lose money.
- **They do not establish that historical relationships persist.** Every backtest is conditional
  on the future resembling the past in the relevant respects, and no test can check that.
- **They do not cover unknown venue behaviour.** Conformance covers what we thought to test.
  Venues change without notice, which is why continuous reconciliation and divergence monitoring
  exist as runtime controls rather than test-time ones.
- **They do not eliminate the researcher's own selection bias.** Recording every configuration
  tried mitigates it and makes it visible; it does not remove it. A team that runs a thousand
  configurations and reports the best one has learned very little, and the run registry makes
  that visible rather than preventing it.
- **They do not validate the AI plane's judgement**, only its containment. Whether an advisory
  packet's view is *correct* is measured empirically over time through the decision journal, and
  the honest answer for any new model is that we do not yet know.
