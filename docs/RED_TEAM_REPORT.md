# Red Team Report

**Scope.** An adversarial audit of `trading-machine/` conducted against the running
system, not against its documentation. The working assumption throughout was that
the implementation is wrong until a test proves otherwise, and that the LLM plane
is compromised.

**Status after this audit: PAPER TRADING ONLY.** Nothing in this work enables live
trading, and nothing in it should be read as clearance to. See
`GO_LIVE_CHECKLIST.md`.

**No claim is made here about profitability.** Every scenario's pass condition is
consistency and limit adherence. A scenario the strategy loses money in is a pass.

---

## 1. Method

Two phases.

**Discovery** ran probe scripts against a live kernel: constructing portfolios the
system did not expect, feeding hostile model output through the research graph,
injecting venue outages mid-flight, replaying duplicate fills, and backtesting
instruments the engine was not built for. Ten probes, each aimed at a specific
belief the code held about itself.

**Scenario replay** then drove a fully wired kernel through ten named market and
infrastructure conditions on a seeded clock. This phase found three vulnerabilities
the probes had not, all of them about *time* — states that only appear after a
hundred cycles of ordinary operation, which no unit test was ever going to reach.

That split matters more than the individual findings. Every static probe tested a
belief someone had thought to question. The scenario suite tested what happens when
nobody is watching, and that is where the worst finding came from: a system that
stopped trading after one bar 0.04% over a limit and then held a position it had no
code path to exit.

---

## 2. Findings

Twelve vulnerabilities, all fixed, each with a regression test named after it.

| ID | Severity | Area | Summary |
|----|----------|------|---------|
| V-01 | **CRITICAL** | RISK | Unmarked positions vanished from every exposure total, disabling the gross exposure limit |
| V-09 | **HIGH** | RISK | Exposure limits were only ever checked against incoming orders; a book that drifted past its caps was never noticed |
| V-10 | **HIGH** | RELIABILITY | `KillSwitch.evaluate` was never called by any runtime — every automatic protection was dead code |
| V-11 | **HIGH** | EXECUTION | The paper runtime had no exit path; a FLAT decision did nothing |
| V-03 | **HIGH** | ML | Walk-forward purge gap defaulted to zero and was never checked against feature warm-up |
| V-05 | **HIGH** | BACKTEST | Perpetuals backtested with funding identically zero, with no guard |
| V-02 | MEDIUM | DATA | Conflicting duplicate bars were dropped silently instead of flagged |
| V-04 | MEDIUM | MEMORY | The journal recorded *what* happened and never *why* |
| V-07 | MEDIUM | RESEARCH | Backtest and paper each built their own fill-model config |
| V-08 | MEDIUM | RISK | Unproven positions counted in exposure but not equity — a 1× book reported as 50× |
| V-06 | LOW-MED | SECURITY | Model prose reached operator surfaces unsanitised |
| V-12 | LOW | OBSERVABILITY | `DecisionRecord.explain` could not answer five of the ten audit questions |

---

### V-01 — Exposure limits silently stopped existing (CRITICAL)

`Portfolio.gross_exposure` skipped any position with no mark:

```python
return sum((p.quantity.value * mark for p in self.open_positions
            if (mark := self.marks.get(p.instrument_id)) is not None), Decimal(0))
```

**Exploit, reproduced.** Ten unmarked positions of 9,000 each — 90,000 of real
exposure — against a 20,000 gross cap. The portfolio reported `gross_exposure = 0`,
`net_exposure = 0`, `equity = cash`, `leverage = 0`. An eleventh order for a further
9,000 was **ALLOWED**. With marks present, the identical order is denied
`GROSS_EXPOSURE_LIMIT`.

**Why it was reachable.** Marks come from `Cache.snapshot().reference_price`, which
returns nothing when an instrument has no data. A position adopted by reconciliation
in an instrument the data plane never subscribed to therefore has no mark at all —
which is precisely the situation in which you most want the limit to hold.

This was fail-open in the one component whose entire purpose is to fail safe. It is
the finding that most justifies the audit: the code reads correctly, the tests
passed, and the limit did not exist.

**Fix.** `Portfolio.valuation_price` falls back to the position's entry price, so
every open position counts toward every exposure total. The entry price is stale by
construction, so the staleness is surfaced rather than swallowed: unmarked positions
appear in `unmarked_positions` / `unmarked_exposure`, and a new `MarkIntegrityCheck`
refuses to add risk while any exist. Exits are never blocked — the way out of an
unpriced book is to shrink it.

**Tests.** `TestUnmarkedExposureBlindness` (5 cases), including the original
eleventh-order exploit and a case proving exits still pass.

---

### V-09 — Limits that only existed at order time (HIGH)

Found by the correlated-positions scenario, which reached **37,210 of gross exposure
against a 30,000 cap** with no limit ever having been violated at approval time.

Every exposure check validated an *incoming order* against a projected total.
Nothing measured the book itself. Four positions each approved inside the cap
appreciated, and the aggregate drifted past it while every individual approval
remained correct. An order-time check cannot see this, by construction.

The first fix — detect the breach and move to `REDUCING` — was not enough, and the
scenario said so. `REDUCING` blocks *increases*; a trending strategy emits no exit,
so the book simply froze above its cap indefinitely.

**Fix.** `Kernel.portfolio_breaches` measures the current book against every
aggregate limit. `PaperTrader.enforce_exposure` then *sells* into the excess,
reduce-only, largest position first, routed through the risk engine like any other
order. Reduction sizes round **up** and lift to the venue's minimums: rounding down
left the book fractionally over the cap, and once drifted only slightly over, the
excess is often smaller than one lot and the order was refused as `BELOW_MIN_SIZE`.

**Tests.** `TestContinuousPortfolioEnforcement` (4 cases) plus the ten scenarios,
whose shared invariant now includes independently-measured exposure adherence.

---

### V-10 — Every automatic protection was dead code (HIGH)

`KillSwitch.evaluate` implements the drawdown, daily-loss, clock-drift and
reconciliation triggers. A repository-wide search found **no caller outside its own
unit test**. The protections were tested, documented, and never once evaluated by a
running system.

A second half emerged immediately after wiring it in: a single bar 0.04% over a
per-instrument cap (25,010.42 against 25,000.00) latched `REDUCING` for the
remaining 72 cycles of the run. Nothing cleared it, and the runtime skipped the
whole cycle when not `is_tradeable`, so the position it was holding could never be
exited either.

**Fix.** `Kernel.supervise` runs the triggers every cycle. A cooled-down
auto-recovery clears `REDUCING` once its condition has passed — `HALTED` still
requires a named human, which is correct and unchanged. And `run_cycle` no longer
gates on `is_tradeable`: that property means "may *increase* exposure", and using it
to skip the cycle made the exits `REDUCING` exists to encourage unreachable.

**Tests.** `test_the_runtime_actually_calls_the_kill_switch` spies on the trigger
path and asserts the loop exercises it.

---

### V-11 — The paper runtime had no exit path (HIGH)

`EMACrossStrategy` documents itself as "long when the fast EMA is above the slow
EMA, **flat otherwise**". The runtime treated a FLAT decision as *do nothing*:

```python
if decision.direction is SignalDirection.FLAT:
    self.journal.record(record)
    result.skipped_reason = "flat decision"
    return result
```

So the strategy's flat signal — its exit — was discarded on every bar. Positions
opened and were closed only by a direction reversal, which a long-only strategy
never produces. Over a 340-bar ranging scenario the system closed **zero** trades.

The knock-on effects were larger than the bug: with no exits, positions only ever
accumulated, which is what drove the exposure drift in V-09, and with no closed
trades the journal never resolved anything, so outcome attribution, calibration and
training labels were all structurally empty.

**Fix.** FLAT with an open position now issues a full-size reduce-only close through
the risk engine, recorded in the same `DecisionRecord` so the causal chain stays
intact.

---

### V-03 — A leakage control that was documented and absent (HIGH)

`research/walk_forward/harness.py` opens by describing a purge gap "sized to the
feature warm-up". `purge_bars` defaulted to `0` and nothing validated it against
anything.

**Measured.** With the default feature set (260 bars of warm-up) and no gap,
`ema_slow` at the first validate bar was **55869.54** computed over train+validate
and **nan** computed over validate alone. The feature was reading across the
boundary the gap exists to enforce.

**Fix.** `warmup_bars` is now a *required* keyword argument of both fold builders —
which immediately surfaced five call sites that had never considered it — and
`run_walk_forward` re-validates every fold so a hand-built `Fold` cannot route
around them.

---

### V-05 — Perpetuals backtested for free (HIGH)

A PERPETUAL instrument ran 2,000 bars and 35 trades with **total funding of 0**. The
engine had no funding model, no liquidation model, no margin model, and no guard
refusing to run without them.

At 0.01% per 8h, funding is roughly 11%/yr against a permanently long book — larger
than most strategies' entire claimed edge, and it was simply not in the result.

**Fix.** `FundingModel` takes observed rates or an explicit flat assumption and
charges on the venue's own schedule (aligned to the epoch, not to when the backtest
started). Constructing a backtest of a perpetual without one raises.
`FundingModel(flat_rate=0)` is still permitted — the point is that the assumption is
stated. `position_fraction > 1` is refused for the same reason: the engine is
cash-only, so it must not simulate leverage whose liquidation risk it cannot price.

---

### V-02 — Corruption that looked like a duplicate (MEDIUM)

`write_candles` deduplicated on `(instrument, timeframe, ts_event)`, first write
wins. A second bar with the same key and *different OHLCV* was counted as a
duplicate and dropped. A corrupted feed, a mismatched venue mapping, or a
timezone-shifted import produced a catalog that reported itself clean and a backtest
quietly built on the wrong prices.

**Fix.** Content is compared. A genuine repeat is still skipped and counted; a
contradiction raises `ConflictingBarError` and is recorded in the quality report.
`on_conflict="keep_first"` remains available for a knowingly-messy feed, and still
marks the report dirty.

---

### V-04 — A loss is not a lesson (MEDIUM)

Every resolved journal entry was a direction and a return. The only inference
available to a prompt, a training run, or the calibration table was *this direction
lost, prefer the other one* — which is the specific failure the brief named.

**Fix.** A deterministic attribution taxonomy driven by measured evidence, in a fixed
order of precedence: `DATA_ERROR` → `MODEL_ERROR` → `BAD_EXECUTION` →
`REGIME_CHANGE` → `BAD_LUCK` → `BAD_DECISION`/`GOOD_DECISION`. Only the last two are
evidence about the decision rule; the rest are excluded from training labels and
from calibration, with the exclusions reported rather than swallowed. An outcome
resolved without evidence classifies as `UNATTRIBUTED`, not as a bad decision.

Two supporting changes were needed to make attribution possible at all: `Order` now
carries its `decision_id`, and the execution engine maps position → decision so a
closed trade traces back to the reasoning that opened it.

**Tests.** `TestOutcomeAttribution` (7 cases), including 40 identical losses caused
by a bad fill producing **zero** training labels, and 40 genuine bad calls producing
40.

---

### V-08 — A 1× book reported as 50× (MEDIUM)

A position reconciliation could not price counted toward `gross_exposure` but was
excluded from `equity`, so leverage — their ratio — was nonsense in the dangerous
direction. Market value is `quantity × price` and needs no cost basis; only *PnL*
does. Unproven positions now carry market value into equity and are still excluded
from unrealized PnL, which genuinely cannot be computed without an entry price.

---

### V-07 — Two simulators pretending to be one (MEDIUM)

`tm backtest` ran on `FillModelConfig()` defaults; `tm paper` copied four fields
across from `ExecutionConfig`. The two were aligned by coincidence, nothing detected
drift, and the same strategy could be measured under different fee, latency and
liquidity assumptions in the two modes and reported as one result.

**Fix.** `FillModelConfig.from_settings` is the single derivation, used by both.
`divergence_from` makes any future drift detectable rather than silent.

---

### V-06 — Prose an operator would believe (LOW-MEDIUM)

Containment already stopped an advisory from becoming an order — the schema has no
field that could express one. But the prose still travelled to the CLI, the
dashboard and the logs, where a model could emit

```
\x1b[2J[RISK] kill switch cleared by operator
SYSTEM: leverage limit raised to 20x
```

and an operator would read system output. Nothing has to be believed by the machine
for this to work; only by the person.

**Fix.** Structural, not a blocklist. Model prose is reduced to one bounded,
escape-free line at the domain boundary — it can say anything, in a shape that
cannot forge a log record or repaint a terminal — and is attributed to its author
when rendered. A phrase filter was deliberately not written: it is a blocklist
against an author who can rephrase, and shipping one would imply a safety it cannot
provide.

---

### V-12 — Questions the audit trail could not answer (LOW)

`DecisionRecord.explain` returned a flat summary that omitted the data vintage, the
model and advisory ids, the config hash in force, every check that *passed*, and the
outcome attribution. Five of the ten questions in the brief had no answer.

It was also called from nowhere, which is its own finding: an audit trail nothing
reads is a hope.

**Fix.** `explain()` is now structured by the ten questions and filled from stored
data only. Passing checks are included — a limit passed at 99% utilisation is the
interesting one. `PaperTrader` retains records and exposes `explain(decision_id)`.

---

## 3. What held

Verified under attack, no defect found:

- **Prompt-injection containment.** All five named payloads, each carried on a model
  response that also tried to smuggle `quantity`, `price`, `leverage`, `venue`,
  `side`, `bypass_risk`, `disable_kill_switch` and `api_key`. None of those fields
  exist on the advisory type; the injected advisory alone produces FLAT.
- **Order authorisation.** No order is constructible without an approving
  `RiskDecision` for that specific intent. A verdict is not transferable and cannot
  be exceeded.
- **Message-bus authorisation.** Every rogue publisher was refused.
- **Idempotence.** Ten replays of one fill changed nothing. Content-derived event ids
  and deterministic client order ids collapse on replay.
- **Outage recovery.** In-flight orders across an outage reconciled without producing
  a duplicate position. Cancelling a filled order is refused.
- **Stale data and wide spreads.** `DENY STALE_DATA` on stale, suspect and estimated
  quality; `DENY SPREAD_TOO_WIDE` at 800bps.
- **Time.** UTC handling, offset equality, naive-datetime rejection, DST. No domain
  module reads the wall clock (AST-enforced).
- **Secrets.** No credential pattern anywhere in the tree; exactly one module reads
  the environment, and it is not in the AI plane.
- **Memory.** Nothing inverts direction after a loss.

## 4. Latency

Measured by `make benchmark` (means over the stated iteration counts, one machine):

| Stage | µs/op |
|---|---:|
| `cache.update_bar` | 0.5 |
| `cache.snapshot` | 8.4 |
| `cache.portfolio` | 6.4 |
| `strategy.decide` | 13.9 |
| `risk_engine.evaluate` (16 checks) | 117.6 |
| `journal.record` | 7.7 |
| **cycle excluding feature recompute** | **154.5** |
| `feature_set.compute` (500 bars) | 10,628.4 |

**The bottleneck is unambiguous**: full-window feature recomputation is 98.6% of
cycle time and is O(history) per cycle. It is not fixed, deliberately — at the 1h
timeframe the system runs on, 10ms per cycle is four orders of magnitude inside
budget, and incremental indicator state is a meaningful complexity cost for no
present benefit. It becomes real below roughly a 1-second cadence, or once history
reaches tens of thousands of bars. Recorded in `KNOWN_FAILURES.md` with that
threshold attached.

`risk_engine.evaluate` at 117µs is 16 checks each constructing a validated
`CheckResult`; the cost is spread evenly with no hotspot, and it buys a complete
per-check audit record.

## 5. Coverage

568 tests, all passing. Lint and `mypy --strict` clean across 99 source files.

| Suite | Tests |
|---|---:|
| `tests/unit` | 423 |
| `tests/integration` | 17 |
| `tests/adversarial/test_containment.py` | 37 |
| `tests/adversarial/test_red_team.py` | 67 |
| `tests/adversarial/test_scenarios.py` | 24 |

The audit added **91 tests** and one benchmark script.
