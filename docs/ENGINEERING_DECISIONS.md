# Engineering Decisions

Architecture decision records. Each states the decision, the reasoning, the alternatives that
were rejected and why, and the consequences we are accepting — including the bad ones.

Evidence for these decisions is in [`REPOSITORY_RESEARCH.md`](REPOSITORY_RESEARCH.md).

Status values: **Accepted** (decided for this phase) · **Provisional** (decided, expected to be
revisited at a named trigger) · **Deferred** (deliberately not decided yet).

---

## ADR-001 — Risk validation is a topology constraint, not an API call

**Status:** Accepted

**Decision.** The risk engine is a mandatory hop in the message topology. Strategies publish
`TradeIntent` to an endpoint the risk engine alone consumes; the execution engine accepts
`TradingCommand` only from the endpoint the risk engine alone publishes to. Publisher
registration is checked at wiring time.

**Why.** Principles 3, 4, and 5 must be *facts*, not review checklist items. A risk library that
strategies are expected to call is one forgotten call, one new code path added under deadline, or
one refactor away from being bypassed — and the bypass will not be noticed until it costs money.
NautilusTrader makes it structural, and that is the reason its guarantee holds.

**Rejected alternatives.**

- *Risk as a library the strategy calls.* Rejected: unenforceable, and its failure mode is silent.
- *Risk as a decorator on order submission.* Rejected: decorators are removable and composable in
  unexpected ways; it also puts risk logic at the wrong layer, after sizing decisions are already
  baked in.
- *Risk checks inside the venue adapter.* Rejected: too late. Portfolio-level checks (exposure,
  correlation, loss budget) need portfolio state the adapter does not and should not have.

**Consequences.**
- Every order path is auditable at one place, and the audit is complete by construction.
- Strategy code cannot be unit-tested against a real execution client, which is a *feature*.
- The risk engine is on the critical path and must be fast; it becomes a natural bottleneck under
  load, and that bottleneck is deliberate — a runaway strategy hits it.
- `bypass` exists for isolated execution-engine tests and is refused at construction outside
  `RESEARCH`.

---

## ADR-002 — One kernel across research, paper, and live

**Status:** Accepted

**Decision.** `RESEARCH`, `PAPER`, and `LIVE` are environment contexts of a single kernel.
Everything above the venue port is identical object code. The only substitutions are the venue
adapter, the data source, and the clock implementation.

**Why.** Every system in the audit that separates backtest and live engines has a documented
history of divergence, and the divergence is always found in production. NautilusTrader's shared
kernel and Lumibot's `BacktestingBroker(Broker)` both demonstrate the alternative. A parity bug
cannot hide in a mode-specific branch if there are no mode-specific branches.

**Rejected alternatives.**

- *A dedicated fast backtest engine plus a separate live engine.* Rejected: this is the single
  most commonly regretted decision in the domain.
- *A backtest that replays through the live engine via a mock HTTP layer.* Rejected: it puts the
  simulation boundary at the wrong place, forces the whole system to run at HTTP granularity,
  and makes determinism much harder.

**Consequences.**
- Backtests are slower than a purpose-built vectorized engine. Accepted, and mitigated by
  ADR-009 (a separate vectorized *search* engine whose results are not authoritative).
- Every component must be environment-agnostic, which forces the `Clock` port (ADR-003) and
  proper dependency injection throughout. This is a real up-front cost.
- Environment coherence is validated at wiring time (Lumibot's rule): incoherent combinations
  raise at construction rather than producing plausible nonsense.

---

## ADR-003 — All time comes from an injected clock

**Status:** Accepted

**Decision.** Domain code obtains time only from an injected `Clock` (`TestClock` / `LiveClock`).
Wall-clock functions are lint-banned outside the clock implementation. All ordering is total and
documented: `(ts_event, sequence, source_priority, content_hash)`.

**Why.** Determinism (principle 1), backtest/live parity (ADR-002), and lookahead prevention
(principle 10) all depend on it. It is also the single hardest thing to retrofit — a
`datetime.now()` buried in a feature computation is invisible until a backtest is irreproducible,
and by then it is everywhere.

**Rejected alternatives.**

- *Pass timestamps as parameters everywhere.* Rejected: unenforceable, and it does not cover
  timers or scheduled callbacks.
- *Monkey-patch time in tests.* Rejected: works in unit tests, fails for concurrency, and does
  nothing for production determinism.

**Consequences.**
- Every component that needs time takes a `Clock` dependency. Verbose, and worth it.
- Timers, schedules, and timeouts all route through the clock, so they are deterministic in
  `RESEARCH` for free.
- The lint rule needs a small allow-list (logging, metrics, the clock itself), and that
  allow-list must be reviewed rather than grown casually.

---

## ADR-004 — Event store is the authority; cache is a projection

**Status:** Accepted

**Decision.** State-affecting messages are captured at the message-bus dispatch boundary into an
append-only, per-run-sequenced event store. The cache is an in-memory write-through projection,
rebuildable from a snapshot plus the event tail. Raw venue reports are captured *alongside* the
derived events.

**Why.** Satisfies "every decision logged" (principle 7) structurally rather than by discipline —
capture at the dispatch boundary cannot be forgotten, because it is not a thing anyone does.
Enables snapshot-anchored recovery, deterministic replay, and post-hoc analysis. Capturing raw
reports as well as derived events is what makes reconciliation auditable: you can re-derive and
compare.

**Rejected alternatives.**

- *Log to files and parse later.* Rejected: unstructured, incomplete precisely where it matters,
  and unqueryable during an incident.
- *Database as source of truth with an update-in-place model.* Rejected: loses history, so "how
  did we get here" becomes unanswerable.
- *Capture inside each component.* Rejected: each component must remember to capture, and one
  that forgets creates a gap nobody notices until they need it.

**Consequences.**
- Storage grows monotonically; retention policy and snapshot cadence must be designed rather than
  discovered.
- Every state-affecting message must be serializable, which constrains domain type design.
- Recovery runs through the *normal* startup path — no separate crash-recovery entry point to rot
  (NautilusTrader's rule, and a recovery path exercised only during crashes is a recovery path
  that does not work).

---

## ADR-005 — CCXT for breadth, with our own venue-quirks layer

**Status:** Accepted (revisit trigger named below)

**Decision.** `CCXTAdapter` is the default venue implementation. Above it sits our own
`VenueCapabilities` — a frozen, per-venue dataclass that records *behavioural* quirks CCXT does
not normalize, including a `capability_overrides` map for cases where CCXT's `has` is wrong.
Every venue passes a conformance suite against testnet before it is enabled.

**Why.** CCXT gives us 100+ venues for one integration, which is the right trade for a research
and paper-trading platform. But — as Freqtrade's `_ft_has` proves after years of production use —
**CCXT normalizes the API surface and not the semantics.** `ohlcv_partial_candle`,
`ohlcv_volume_currency` (base vs quote — silently corrupts every volume signal if wrong),
`trades_pagination`, `stoploss_blocks_assets`: none of these are visible through the unified
interface, and all of them change correctness.

**Rejected alternatives.**

- *Hand-written connectors per venue (Hummingbot's approach).* Rejected for v1: better fidelity
  and latency, but the per-venue cost is prohibitive when we do not yet know which venues matter.
- *CCXT with no quirks layer.* Rejected: this is the failure mode Freqtrade's `_ft_has` was
  written to escape, and they wrote it after hitting the problems.

**Revisit trigger.** When a single venue carries meaningful size in `LIVE`, write a native adapter
for it. The port is designed so this is a swap, not a rewrite.

**Consequences.**
- Latency is bounded by CCXT's overhead. Acceptable — we are explicitly not building HFT (ADR-014).
- The quirks table is ongoing maintenance and must be kept truthful; a stale entry is worse than
  no entry because it is trusted.
- `'emulated'` capabilities (notably non-atomic `editOrder`) must be surfaced to execution
  algorithms as `supports_atomic_amend`, because the correct behaviour genuinely differs.

---

## ADR-006 — Retry policy is determined by error class, never by error site

**Status:** Accepted

**Decision.** Every venue error is classified as `DeterministicRefusal` (the venue understood and
refused) or `UnknownOutcome` (we do not know what happened). Deterministic refusals are never
retried. Unknown outcomes on **reads** are retried with bounded jittered backoff. Unknown outcomes
on **writes** are *never* blind-retried — the order is marked in-flight and resolved by
reconciliation. All submissions carry deterministic client order IDs.

**Why.** CCXT's error hierarchy encodes the distinction that governs the entire retry surface. A
blind retry on a timed-out submit is how you get two positions where you wanted one. The existence
of `DuplicateOrderId` as a named error across many venues is the industry telling us how often
this is gotten wrong.

**Rejected alternatives.**

- *Uniform retry-with-backoff.* Rejected: retries deterministic refusals pointlessly and unknown
  writes dangerously.
- *Never retry anything.* Rejected: read failures are common, transient, and safely retryable;
  refusing to retry them makes the system fragile for no safety benefit.

**Consequences.**
- Every adapter must map venue errors into the taxonomy, and unmapped errors default to
  `UnknownOutcome` — the safe direction.
- Deterministic client order IDs must fit each venue's charset and length, which
  `VenueCapabilities` records.
- The in-flight resolution path is genuinely complex, and it is where reconciliation earns its
  cost.

---

## ADR-007 — Paper trading is a simulated venue behind the live port

**Status:** Accepted

**Decision.** `SimulatedVenue` implements `VenuePort`. In `PAPER` it consumes the **real live
order book** and fills by walking real depth. Substituting it is one constructor argument. There
is no "paper mode" branch anywhere above the port.

**Why.** Freqtrade's dry-run and Lumibot's `BacktestingBroker` independently arrive here. A
separate paper-trading code path diverges from live, and the divergence is discovered when paper
results fail to predict live results — at which point every paper result ever produced is
retroactively suspect.

**Rejected alternatives.**

- *A paper-trading mode flag checked throughout the system.* Rejected: exactly the divergence
  we are avoiding.
- *Paper trading via a venue's own testnet.* Rejected as the *primary* mechanism: testnet
  liquidity and matching behaviour do not resemble production. Useful for conformance testing,
  not for forward validation.

**Consequences.**
- `SimulatedVenue` must be as carefully engineered as a live adapter, because promotion decisions
  depend on it.
- Fill realism is bounded by the book data we actually receive.
- Live-vs-paper divergence monitoring (`EXECUTION_ARCHITECTURE.md` §9) becomes essential — it is
  the feedback loop that corrects the simulator's assumptions with evidence rather than opinion.

---

## ADR-008 — Trading state is graduated, not binary

**Status:** Accepted

**Decision.** `ACTIVE / REDUCING / FLATTENING / HALTED`. In `REDUCING`, orders that would increase
net exposure are denied and reducing orders are permitted. Executor barriers continue to run in
every state, including `HALTED`. `HALTED → ACTIVE` requires clean reconciliation plus explicit
human authorization; `REDUCING → ACTIVE` may be automatic.

**Why.** NautilusTrader's three-state design, extended. A binary halt strands open positions with
no way to close them, which is frequently *more* dangerous than the condition that triggered the
halt. Graduated states let the system de-risk itself without a human and recover automatically
when the condition clears.

**Rejected alternatives.**

- *Boolean `trading_enabled`.* Rejected: the stranded-position failure mode.
- *Halt plus a manual flatten procedure.* Rejected: requires a human at the worst possible moment.

**Consequences.**
- Every risk check must be state-aware, and the state semantics must be tested per check.
- Barrier orders must be permitted in `HALTED`, which means "halted" is a nuanced condition
  rather than a simple one — and that nuance must be documented for operators, or they will
  misread the state.
- Automatic `REDUCING → ACTIVE` needs a cooldown to prevent oscillation around a threshold.

---

## ADR-009 — Two backtest engines with a strict authority relationship

**Status:** Accepted

**Decision.** A vectorized engine for fast parameter search, and the event-driven kernel for
authoritative simulation. **Vectorized results are candidates only.** Every survivor is
re-confirmed on the event-driven engine before any promotion gate.

**Why.** VectorBT's speed is what makes robustness testing practical at all — bootstrap,
neighbourhood stability, and Monte Carlo require thousands of runs. But a vectorized engine cannot
express a resting order that partially fills, is amended, and is finally cancelled, and that path
is where execution cost actually lives.

**Rejected alternatives.**

- *Vectorized only.* Rejected: cannot model the order lifecycle, so its cost estimates are
  structurally optimistic.
- *Event-driven only.* Rejected: too slow for the robustness suite, which means the robustness
  suite would not be run, which is the actual failure.

**Consequences.**
- Two simulation implementations to keep consistent. Mitigated by a **cross-engine agreement
  test**: on simple strategies with simple fills, both engines must agree within tolerance.
  Disagreement is a defect in one of them.
- Researchers must understand that a vectorized number is not a result. This is a documentation
  and culture problem as much as a technical one, and it is worth stating in the tooling itself —
  vectorized output is labelled as candidate output.

---

## ADR-010 — The AI plane cannot express an order

**Status:** Accepted

**Decision.** The AI plane emits only `AdvisoryPacket`, `StrategySpec`, and `Prediction`.
`AdvisoryPacket` carries no quantity, price, order type, venue, or time in force. Gate A validates
schema, freshness, provenance, citations, bounds, and budget. Every strategy declares a
deterministic baseline used when the advisory is absent, stale, or rejected. Removing the AI plane
entirely must leave a functioning system — asserted by a CI test.

**Why.** Principles 2, 3, and 4. Containment must be a property of the type system, not of
runtime checks that could be misconfigured. Four systems in the audit — TradingAgents, Hummingbot,
FinRL, NautilusTrader — independently built this boundary for reasons unrelated to LLMs, which is
strong evidence it is a good boundary on its own merits.

**Rejected alternatives.**

- *LLM emits orders which the risk engine validates.* Rejected: the risk engine cannot catch a
  well-formed order that is simply a bad idea, and one gate is not enough for a nondeterministic
  producer.
- *LLM adjusts risk parameters.* Rejected outright: this inverts the containment relationship.
  Risk parameters bound the AI; the AI must not bound the risk parameters.
- *LLM generates strategy code that is executed.* Rejected: remote code execution with a trading
  account attached.

**Consequences.**
- The AI plane's influence is bounded and, by design, modest. Some people will find this
  frustrating, and the frustration is the point.
- Every strategy needs a deterministic baseline, which is additional work and also additional
  clarity — a strategy that cannot state what it does without AI input did not have a thesis.
- The ablation test is a hard CI gate, so a strategy that grows an AI dependency fails the build
  rather than failing in production.

---

## ADR-011 — AI generates specifications, never code

**Status:** Accepted

**Decision.** `StrategySynthesizer` emits `StrategySpec` — a declarative, schema-validated,
hashable definition drawn from a bounded vocabulary of audited features and operators. Generated
code is never executed. `risk_overrides` in a spec may only *tighten*, never loosen.

**Why.** A spec is validatable against a schema; code is not validatable without understanding it.
A spec is inert; code is an execution surface. A spec is structurally comparable across versions;
code diffs are not. And a generated spec can be rejected mechanically, which means rejection is
cheap and therefore actually happens.

**Rejected alternatives.**

- *Generated code in a sandbox.* Rejected: sandboxes leak, and the sandbox becomes a security
  surface requiring its own ongoing attention.
- *Generated code with human review before execution.* Rejected: review does not scale to the
  candidate volume the generator produces, and reviewer attention degrades quickly on the
  hundredth similar diff.

**Consequences.**
- Expressiveness is bounded by the vocabulary, and the vocabulary must be extended deliberately
  as genuine needs appear.
- Every generated spec runs the full research gauntlet with no shortcut. Most are rejected. That
  is the system working, not a sign of a weak generator.
- Vocabulary extension is a design decision with a review, which is the correct friction.

---

## ADR-012 — Memory is two-phase, and only resolved entries feed back

**Status:** Accepted

**Decision.** Decisions are journaled `PENDING` at decision time with no outcome. When the outcome
is knowable, the entry transitions atomically to `RESOLVED` with outcome and a bounded reflection.
**Only `RESOLVED` entries are ever re-injected into a prompt or used as a training label.**

**Why.** TradingAgents' `get_past_context` filters to non-pending entries, and that filter is the
entire mechanism that makes their feedback loop leakage-free. The naive version — feed the agent
its recent decisions — feeds it decisions whose outcomes are still unfolding, so the agent's own
recent activity becomes its evidence.

**Rejected alternatives.**

- *Vector-store memory over all past decisions.* Rejected: retrieval by similarity has no notion
  of outcome resolution, so unresolved decisions leak in.
- *Immediate reflection at decision time.* Rejected: there is no outcome yet, so the "reflection"
  is just restated reasoning — which sounds like a lesson and is not one.

**Consequences.**
- Memory is empty at cold start and fills only as outcomes resolve. Correct, and it must be
  communicated so it is not mistaken for a bug.
- Outcome horizons vary by strategy, so resolution timing is per-decision rather than global.
- Reflections are budget-capped, because memory that grows without bound consumes the context it
  exists to enrich.
- The journal serves the whole system, not only the AI plane — it is the substrate for
  attribution, labelling, calibration, and drift monitoring.

---

## ADR-013 — Every backtest reports a distribution, never a number

**Status:** Accepted

**Decision.** Backtest and validation output is a distribution across the robustness suite:
median, IQR, 5th and 95th percentile, worst case. Point estimates are not reportable output.
Human promotion review is shown the distribution, the fold dispersion, the configuration-search
count, and the data quality report — **not** a headline performance figure.

**Why.** Principle: optimize for robustness, not for backtest return. A single Sharpe number is
the least informative summary of the available evidence and it systematically overstates. When a
headline number is present it dominates a reviewer's attention regardless of what else is on the
page, so the correct fix is to not produce one.

**Rejected alternatives.**

- *Report the point estimate with the distribution alongside.* Rejected: the point estimate wins
  the attention contest every time. This is a known property of how people read reports, not a
  failure of discipline.

**Consequences.**
- The robustness suite must run before any result is reportable, so it cannot be skipped for
  convenience.
- Reporting infrastructure is more complex, and comparisons between strategies are less crisp.
  Both are acceptable prices.
- Some strategies will be rejected that a point estimate would have promoted. That is the
  intended effect, and it will occasionally feel like a loss.

---

## ADR-014 — Not building for low latency

**Status:** Accepted

**Decision.** The platform explicitly does not target HFT, latency arbitrage, or sub-millisecond
execution. Python, CCXT, and a research-first design are chosen with that trade understood.

**Why.** Attempting low latency would compromise every other property: it would force a compiled
core (NautilusTrader's Rust), hand-written connectors (Hummingbot's), and an engineering budget
that would starve the research and safety tooling that is the actual point of this system. Being
explicit prevents the slow accretion of latency-motivated complexity that never quite delivers
low latency either.

**Rejected alternatives.**

- *Build for latency from day one.* Rejected: enormous cost, and it forecloses the research
  tooling that is the differentiator.
- *Leave it open.* Rejected: unstated performance goals get pursued incidentally and expensively.

**Consequences.**
- Latency-sensitive strategies are out of scope, and strategies whose backtest edge disappears
  under realistic latency are correctly rejected by the robustness suite.
- The latency sweep in the robustness suite becomes an important honesty mechanism: it will
  reject strategies that only work at speeds we do not have.
- If a latency-sensitive strategy ever becomes necessary, the venue port makes a native adapter a
  swap — but the kernel would still be Python, and that limit should be stated to anyone who asks.

---

## ADR-015 — Python for v1

**Status:** Provisional — revisit if profiling shows the kernel is the bottleneck

**Decision.** Python throughout, with typed domain models, strict type checking, and performance
work confined to identified hot paths.

**Why.** The ecosystem for research, ML, and data work is decisive, and the audit's most
transferable ideas (Freqtrade's bias auditors, VectorBT's splitters, TradingAgents' graph,
FinRL's environments) are all Python. NautilusTrader's Rust core is the right choice for its
goals and the wrong choice for a first implementation of ours (ADR-014).

**Rejected alternatives.**

- *Rust core with Python bindings.* Rejected for v1: correct for latency and safety, and it would
  consume the entire engineering budget before the first strategy is validated.
- *Go.* Rejected: weaker research and ML ecosystem, which is where most of the work is.

**Revisit trigger.** Profiling shows the kernel — not strategy code, not feature computation — is
the bottleneck in a use case that matters.

**Consequences.**
- Fail-fast on invalid domain values must be explicit (validating constructors), since we do not
  get Rust's type-level guarantees for free.
- "Never continue on corrupted state" requires an explicit supervisor and an explicit `HALTED`
  transition rather than `panic = "abort"`.
- Concurrency correctness requires more care and makes the deterministic simulation harness
  (ADR-016) more valuable, not less.

---

## ADR-016 — Deterministic simulation for concurrency and recovery

**Status:** Accepted

**Decision.** A seeded harness controls task ordering, timer firing, and random draws for tests of
reconnect, reconciliation ordering, shutdown drain, startup sequencing, and recovery. Failing seeds
are recorded and replayed. The determinism contract is documented, and a change to it is a
breaking change.

**Why.** These paths cannot be tested any other way. NautilusTrader adopted the technique from
FoundationDB, and the target list — "channel wakeup ordering, drain races during shutdown, startup
sequencing, reconciliation ordering, recovery-path correctness" — is exactly our highest-risk
surface. Without it, a race in reconciliation surfaces as an occasional CI flake and then as a
production incident.

**Rejected alternatives.**

- *Integration tests with sleeps.* Rejected: flaky, slow, and they cover one interleaving out of
  many.
- *Formal verification of the concurrency model.* Rejected as disproportionate for this phase,
  though the invariant-statement discipline from NautilusTrader's assurance tiering carries over.

**Consequences.**
- Async code on the tested path must route scheduling and time through the harness's seams.
- A seed corpus must be maintained, and randomized-seed nightly runs must record their failures
  in a replayable form or the value is lost.

---

## ADR-017 — Point-in-time universe including delisted instruments

**Status:** Accepted

**Decision.** `UniverseService` retains every instrument ever observed with `listed_at`,
`delisted_at`, rename links, and status history. `universe_at(T)` is the default for research.
Using today's listings requires an explicit flag recorded in the run manifest.

**Why.** Principle 12. Crypto's survivorship problem is severe: tokens that went to zero and were
delisted are invisible in a universe built from today's listings, and they are precisely the
instruments that would have hurt. Renames and contract migrations create phantom gaps or phantom
continuity depending on how they are handled.

**Rejected alternatives.**

- *Build the universe from current venue listings.* Rejected: severe survivorship bias, and it is
  the default behaviour of nearly every naive pipeline.
- *Manual delisting lists.* Rejected: does not scale and goes stale silently.

**Consequences.**
- Historical instrument metadata must be captured continuously — you cannot recover it after the
  venue removes it, so the capture must start before it is needed.
- Delisted-instrument data quality is often poor and is marked accordingly.
- Failed exchanges take their history with them; where an exchange is gone its data is marked
  `SUSPECT` with the failure date recorded, so a study can exclude it deliberately.

---

## ADR-018 — Sizing is separate from signal generation

**Status:** Accepted

**Decision.** Strategies emit direction and target exposure; a separate versioned `Sizer` computes
quantity. Sizing runs *before* the risk engine and is subject to it. A `Sizer` is an allocation
policy, not a risk control.

**Why.** Backtrader's decomposition. A strategy with a good edge and bad sizing loses money, and
you cannot diagnose that if they are one function. Separating them also makes sizing independently
testable, versionable, and swappable across strategies.

**Rejected alternatives.**

- *Strategies emit quantities directly.* Rejected: conflates two problems with different failure
  modes and makes sizing changes require strategy changes.
- *Sizing inside the risk engine.* Rejected: confuses allocation with limitation, and it would
  mean the only thing preventing an oversized order is the correctness of the sizing formula.

**Consequences.**
- Rounding is always **down** to lot size, never up — rounding up can convert an affordable order
  into an unaffordable one and can push a position past a limit checked before rounding.
- Advisory conviction may scale size only within a declared band relative to the deterministic
  baseline. Deliberately asymmetric: AI input may express caution freely and enthusiasm only
  within a fence.

---

## ADR-019 — Executor barriers run independently of the strategy

**Status:** Accepted

**Decision.** Each position is owned by an executor that enforces its own stop-loss, trailing
stop, take-profit, and time limit on its own loop, in priority order with status re-checks between
each. Barriers run in every trading state, including `HALTED`. Barrier orders are risk-validated
like any other order.

**Why.** Hummingbot's design, and it is a fail-safe property: if the strategy stalls, crashes, or
is starved of data, positions are still protected. Coupling protection to the thing that might
fail is the failure mode this avoids.

**Rejected alternatives.**

- *Strategy manages its own stops.* Rejected: a crashed strategy leaves unprotected positions.
- *Venue-native stop orders only.* Rejected: venue stop semantics vary widely, some venues block
  collateral for resting stops (`stoploss_blocks_assets`), and some do not support the order type
  at all. Use them where reliable, *in addition to* local barriers, never instead of them.

**Consequences.**
- Executors need their own data subscriptions and their own loop, which is more moving parts.
- The `min_order_size` / `min_notional` guard is mandatory: a residual below the venue minimum
  cannot be exited, and attempting it produces an infinite rejected-order loop.
- Priority order and the re-checks between barriers must be tested exhaustively — two barriers
  firing on one tick is a real bug with a real cost.

---

## ADR-020 — Every AI output has an explicit TTL

**Status:** Accepted

**Decision.** `AdvisoryPacket` carries `valid_until`. Gate A rejects expired packets. An expired
or absent advisory means the strategy runs its deterministic baseline.

**Why.** This closes a subtle and dangerous failure: an AI plane that silently stops producing
while the last packet remains in memory, and the strategy keeps acting on a view formed hours ago
under conditions that no longer hold. With a TTL, a stalled AI plane degrades to "no advisory"
within a bounded time, automatically, with no monitoring required to catch it.

**Rejected alternatives.**

- *Monitor AI plane liveness and alert.* Rejected as the *only* mechanism: an alert requires a
  human to act, and the window between stall and response is unbounded. Do both — but the TTL is
  what makes it safe.
- *Always use the most recent packet.* Rejected: this is the failure being avoided.

**Consequences.**
- TTLs must be tuned per advisory type. Too short wastes model cost; too long reintroduces the
  staleness risk.
- Strategies must handle advisory absence as a normal operating mode, not an error — which they
  must anyway, per ADR-010.

---

## ADR-021 — No source is vendored from any reference repository

**Status:** Accepted

**Decision.** All ideas from the audited systems are re-implemented. No code is copied. Every
third-party dependency's licence is recorded and reviewed before adoption.

**Why.** Two reasons, one legal and one architectural.

*Legal:* the licences differ materially and one is disqualifying for copying. VectorBT is
Apache 2.0 **with Commons Clause** — not OSI open source, and it restricts selling the software.
Backtrader is GPL-3.0, which is viral. Hummingbot is Apache 2.0. NautilusTrader is LGPL-3.0.
CCXT is MIT. These cannot be mixed casually, and the mixing is not reversible once it is in the
history.

*Architectural:* copied code brings its original assumptions with it. The whole premise of this
audit is that these systems each got one thing right within their own constraints — and their
constraints are not ours. Copying imports the constraints along with the idea.

**Rejected alternatives.**

- *Vendor and adapt the permissively-licensed parts.* Rejected: creates a Frankenstein
  architecture, which is explicitly out of scope for this design, and it makes upstream updates
  a recurring merge problem.
- *Depend on these projects as libraries.* Rejected for the core, accepted for CCXT specifically
  (MIT, a genuine commodity abstraction, and one we would otherwise rewrite badly).

**Consequences.**
- More implementation work up front.
- The design is coherent rather than assembled, and every component is one we can reason about
  and change.
- CCXT is the one deep external dependency and is therefore isolated behind `VenuePort` so it can
  be replaced per-venue without touching anything above it.

---

## ADR-022 — Human authorization required for live capital

**Status:** Accepted

**Decision.** No automated process promotes a strategy to `LIVE`. Promotion requires explicit
human authorization, recorded with authorizer and timestamp, and is entered at a capped notional
that increases on a schedule with review gates. `live_notional_cap` is a hard ceiling deliberately
redundant with every other limit.

**Why.** Every automated gate encodes what we thought to check. Live capital is where being wrong
is expensive and being slow is cheap, so the asymmetry favours a human. The redundant cap exists
because redundancy in a safety system is a feature, not a smell — it is a single number an
operator can set that no config path or arithmetic bug can exceed.

**Rejected alternatives.**

- *Automatic promotion on passing all gates.* Rejected: gates encode known risks, and the
  unknown ones are exactly what a human review is for.
- *Human approval with no capped rollout.* Rejected: approval is a judgement made on simulated
  evidence; the cap bounds the cost of that judgement being wrong.

**Consequences.**
- Promotion is slower, and the friction is intentional.
- The human review must be given genuinely useful information (ADR-013), or it degenerates into
  rubber-stamping — which is worse than no review, because it manufactures false confidence.
- The operator console and the authorization record are first-class deliverables, not
  afterthoughts.

---

## Deferred decisions

Named explicitly so they are decided deliberately rather than by accident.

| Decision | Deferred until | Why |
|---|---|---|
| Specific time-series storage engine | Ingestion volume is measured | The choice depends on volume, cardinality, and query pattern, none of which are known yet |
| Message bus implementation (in-process vs. brokered) | Multi-process deployment is actually needed | In-process is simpler and sufficient for a single-node kernel |
| Native adapters for specific venues | A venue carries meaningful live size | Premature until we know which venue matters |
| Distributed execution across multiple nodes | Single-node capacity is a demonstrated constraint | Distribution adds failure modes; do not adopt them speculatively |
| Which ML model families to support | Feature store and walk-forward harness exist | The harness constrains what is testable; choosing models first would put the cart first |
| Whether RL enters the advisory plane at all | Simpler advisory sources are exhausted | High complexity, high fragility, low explainability — it must earn its place against a baseline |
| GUI / operator console technology | Operational needs are observed in paper trading | Building a console before knowing what operators look at produces the wrong console |
