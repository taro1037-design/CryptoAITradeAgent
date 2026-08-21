# AI Architecture

Covers requirements 7 (multi-agent research), 8 (machine learning), 9 (strategy generation),
19 (memory), 20 (model performance monitoring), 25 (continuous learning).

Design sources: TradingAgents (graph, debate, typed hand-offs, two-phase memory, provider
capability table), Freqtrade FreqAI (sliding-window retraining as the backtest, model registry,
feature-schema validation), FinRL (containment by clipping, ensemble selection on validation,
in-sample threshold calibration).

---

## 1. The containment premise

> **The AI plane produces evidence and opinion. It never produces an order, and it cannot.**

This is enforced by the type system before it is enforced at runtime. The only types the AI
plane may emit toward the rest of the system are:

- `AdvisoryPacket` — a bounded directional view with conviction, rationale, and citations
- `StrategySpec` — a declarative, schema-validated strategy definition
- `Prediction` — a model output with mandatory provenance

`AdvisoryPacket` carries **no quantity, no price, no order type, no venue, no time in force**.
It cannot express an order even in principle. There is no serialization of an `AdvisoryPacket`
that becomes a `TradingCommand`, because the compiler that consumes it (Gate A) emits a
validated advisory that a *deterministic strategy* then uses as one input among several.

The AI plane also runs **off the execution path**, on its own cadence, with its own latency and
cost budget. Nothing in the order path waits on a model.

### The ablation invariant

> Removing the entire AI plane must leave a functioning, safe, tradeable system.

A CI test runs every strategy with the AI plane disabled and asserts it still produces valid,
risk-passing intents. A strategy that cannot state what it does without AI input does not ship.

This buys the property that matters operationally: **AI failure is degradation, never outage,
and never unbounded risk.** An LLM timeout, a malformed response, a drifted model, a provider
outage, or a blown cost budget all resolve to the same thing — the advisory is absent, and the
strategy runs its deterministic baseline.

---

## 2. Multi-agent research

TradingAgents' graph, adapted for crypto and hardened.

### Topology

```
                     ┌─── Technical Analyst ────┐
                     ├─── Microstructure ───────┤
   Instrument ───────┼─── Crypto-Macro ─────────┼──► Evidence Bundle
   + as-of time      ├─── News / Sentiment ─────┤     (typed, cited)
                     └─── On-chain ─────────────┘
                                                        │
                                       ┌────────────────┴────────────────┐
                                       ▼                                 ▼
                                 Bull Researcher  ⇄  Bear Researcher   (bounded rounds)
                                       └────────────────┬────────────────┘
                                                        ▼
                                              Research Synthesizer
                                                        │
                                                        ▼
                                                 AdvisoryPacket
```

Changes from the original, each for a stated reason:

| Change | Reason |
|---|---|
| Analysts run **concurrently** | They are independent; TradingAgents serializes them only because they share one message channel |
| **Typed** evidence, not prose blobs | Prose is for the human report; machines need contracts |
| Crypto-native analyst set | Funding, basis, OI, liquidations, on-chain — there is no balance sheet or insider-transaction data to analyse |
| **No trader / portfolio-manager agent** | Those roles map to our deterministic `Sizer` and `RiskEngine`. An LLM must not size positions or set risk |
| Output is `AdvisoryPacket`, not a decision | The graph's job ends at "here is a view and the evidence for it" |

The removal of the trader and portfolio-manager agents is the substantive divergence. In
TradingAgents those agents produce the final decision; in our design the equivalent
responsibilities sit in Ring 3 and Ring 2 as deterministic, versioned, testable components.
The AI contributes a view; it does not contribute a position size and it does not contribute a
risk limit.

### Structural safeguards (all from the audit)

**Capability separation, not prompt separation.** Each analyst gets a distinct tool set. The
crypto-macro analyst cannot reach the news corpus; the news analyst cannot reach the order book.
A role an agent cannot physically perform is a role it cannot perform badly.

**Deterministic ground-truth snapshots.** Before any analyst runs, a deterministic snapshot of
the relevant market state is computed and injected, and the analyst is instructed that it is the
source of truth for every exact numeric claim. TradingAgents built this because analysts
confabulated specific numbers — Bollinger bands and "historically validated bounces" the data
did not support. Their verification path also re-applies its own cutoff filter defensively,
on the principle that *a verification path that trusts its inputs is not a verification path*.
We do the same.

**Citation resolution.** Every claim in an `AdvisoryPacket` carries `EvidenceRef`s that must
resolve to real records in the catalog. Gate A verifies this. An unresolvable citation
invalidates the packet — which turns "the model made it up" from an unfalsifiable worry into a
mechanical check.

**Bounded debate.** Hard round counters, never a model judgement about whether the debate is
finished. A model asked "are we done?" will sometimes say no indefinitely.

**Total routing tables.** Any model-influenced value used as a control-flow key gets a complete
routing map. TradingAgents' issue #1088 was exactly this: a router returning a speaker label
under prompt drift hit a missing path entry and crashed the run mid-flight. Partial maps are
latent crashes.

**Context hygiene as graph structure.** Tool-call chatter is cleared between stages by dedicated
clear nodes, so each stage's context is constructed rather than accumulated.

**Deterministic parsing.** Structured output at every hand-off, parsed deterministically.
**Never an LLM parsing another LLM's output when we control the schema** — TradingAgents deleted
an entire LLM call once they realized this, and the reasoning is in their module docstring.

---

## 3. Model lifecycle

### Registry

Every model artifact is immutable and identified by provenance, not by filename:

```
ModelArtifact
  model_id, model_version
  model_type, hyperparameters
  training_window: TimeRange        # THE identity — a model IS its training window
  feature_set_id, feature_set_version, feature_schema_hash
  data_vintage_hash
  code_sha
  training_metrics, validation_metrics
  created_at, created_by
  status: CANDIDATE | VALIDATED | DEPLOYED | RETIRED
```

`feature_schema_hash` is checked at load. A model whose expected features do not match the
current feature set **refuses to load** (FreqAI's
`check_if_feature_list_matches_strategy`). Without this guard, a feature refactor silently
produces a model consuming misaligned inputs — a failure that produces plausible numbers and no
error.

`training_window` as identity is FreqAI's `timestamp_model_id` generalized. "Which model made
this prediction?" must be answerable months later, and a model is meaningfully defined by what
it was allowed to see.

### Training: the backtest *is* the retraining loop

FreqAI's central insight. There is no mode in which a model is fit once on all history and
evaluated on it.

```
for each fold in walk_forward_folds(history):
    train_window, validate_window, trade_window = fold      # disjoint, ordered

    fit transforms on train_window ONLY                     # no leakage
    train candidate models on train_window
    evaluate each on validate_window                        # selection metric here
    select best by out-of-sample validation metric          # FinRL ensemble pattern
    predict trade_window with the selected model            # never seen before
    carry portfolio state forward                           # no artificial flat between folds
```

Four leakage controls, each corresponding to a known failure:

1. **Transforms fit on train only.** A scaler fitted on train+test leaks the test distribution.
2. **Selection on validation only.** Choosing a model by test performance is choosing the test
   set, and it is the single most common way ML research overstates.
3. **Trade window never seen** before it is traded.
4. **Portfolio state carried across folds.** An artificial flat position at each boundary
   produces a return series that no real deployment would generate.

`carry portfolio state forward` is FinRL's `last_state_ensemble`. Without it, a model handover
silently liquidates and re-enters, and the fold boundaries themselves become a source of
phantom returns and costs.

### Inference

Every inference produces a `Prediction` that **cannot be constructed without** `model_id`,
`model_version`, `ts_event`, `ts_inference`, and `input_hash`. Requirement 8 is satisfied by the
type, not by a logging convention that can be forgotten.

`input_hash` hashes the exact `FeatureVector` consumed, which makes a prediction re-derivable:
given the hash you can retrieve the inputs and re-run the model to confirm the output. Debugging
a bad prediction becomes a lookup rather than an archaeology project.

Inference latency is budgeted and measured separately from training latency (FreqAI's split) —
they are different concerns: inference latency is an execution-path property, training latency is
a scheduling property.

---

## 4. Memory and reflection

TradingAgents' two-phase journal, generalized beyond LLM decisions to every decision the system
makes.

### The two-phase protocol

```
PHASE A  — at decision time (t0)
    append DecisionRecord with outcome = PENDING
    no model call, no outcome, no lesson
    idempotent on (decision_id)

PHASE B  — when the outcome is knowable (t1 > t0)
    fetch realized outcome: PnL, realized costs, slippage, holding period,
                            benchmark-relative performance
    generate a bounded reflection
    atomically transition PENDING → RESOLVED with outcome + reflection attached
```

### The rule that makes it leakage-free

> **Only `RESOLVED` entries are ever re-injected into a prompt or used as a training label.**

A `PENDING` decision has no outcome attached and therefore no lesson. It cannot influence a
future decision, and it cannot leak a not-yet-known result into a prompt.

This is worth stating plainly because the naive version of "the agent learns from its history"
does exactly the wrong thing: it feeds the agent its recent decisions, including ones whose
outcomes are still unfolding, and the agent's own recent activity becomes its evidence.

### Memory budget

Reflections are bounded — two to four sentences, prose, no markup. TradingAgents' prompt says
"every word must earn its place," and the constraint is not stylistic: memory that grows without
bound consumes the context window it exists to enrich, and eventually crowds out the actual
market data.

Context injection is split by relevance (their `n_same` / `n_cross` split):

- **Same instrument**: full detail, most recent N
- **Cross instrument**: reflections only, most recent M

Specific history where it applies; generalized lessons where it does not.

### Beyond LLM memory

The same journal serves the whole system. Every `DecisionRecord` — from a hand-written
deterministic strategy or from an AI-influenced one — is written `PENDING` and resolved later.
This gives, uniformly:

- Attribution of outcomes to signals, models, and feature versions
- Labels for supervised learning, generated by the system's own operation
- Calibration measurement (did conviction 0.8 outperform conviction 0.5?)
- The input to drift monitoring
- The answer to "what actually happened to the trades this model recommended?"

---

## 5. Strategy generation

**AI generates specifications, never code.**

```
StrategySpec (versioned, hashed, schema-validated)
  signal_definitions: list[SignalDef]      # from a bounded, audited feature/operator vocabulary
  combination_rule: CombinationRule        # bounded enum, not an expression
  entry_conditions, exit_conditions        # typed predicates over declared features
  sizer: SizerSpec                         # named sizer + bounded parameters
  barriers: BarrierSpec                    # stop / trailing / take-profit / time limit
  risk_overrides: RiskOverrideSpec         # may only TIGHTEN, never loosen
  universe: UniverseSpec
  timeframe, warmup_bars
  deterministic_baseline: BaselineSpec     # MANDATORY — what it does with no AI input
```

Why specifications rather than code:

| | Generated code | Generated spec |
|---|---|---|
| Attack surface | Arbitrary execution with a trading account attached | Bounded vocabulary |
| Validation | Requires understanding the code | Schema + bounds check |
| Reproducibility | Depends on the environment | Hashable and inert |
| Auditability | Requires reading it | Structurally comparable |
| Failure mode | Anything | Rejected at validation |

`risk_overrides` may only **tighten**. A spec can request a smaller position limit than the
global config; it cannot request a larger one. The direction of permissible influence is
enforced at validation.

`deterministic_baseline` is mandatory and is what makes the ablation invariant checkable.

Every generated spec then runs the full research gauntlet — bias audit, walk-forward, robustness
distribution — exactly as a hand-written one does. **Being AI-generated confers no shortcut and
no benefit of the doubt.** In practice the generator produces many candidates and the gates
reject most of them, which is the system working correctly rather than a sign of a bad
generator.

---

## 6. Gate A — the advisory gate

Everything the AI plane emits passes through Gate A before any deterministic component sees it.

| Check | Rejects |
|---|---|
| **Schema** | Malformed or incomplete packets |
| **Freshness** | `now > valid_until` — a stale view is worse than no view |
| **Provenance** | Missing `model_id` / `model_version` / timestamps |
| **Citations** | `EvidenceRef`s that do not resolve to real catalog records |
| **Bounds** | Conviction outside `[0,1]`; view outside the enum |
| **Confidence floor** | Conviction below the strategy's declared minimum |
| **Consistency** | A packet contradicting its own cited evidence |
| **Budget** | Cost or latency budget exceeded for the period |
| **Rate** | More packets than the declared cadence permits |

A rejection is **logged with its reason** and the strategy proceeds on its deterministic
baseline. Rejection is normal operation, not an error condition — and the rejection rate is a
monitored quality signal for the AI plane.

### Explicit TTLs

Every packet declares `valid_until`. This closes a subtle and dangerous failure: an AI plane that
silently stops producing while the last packet remains in memory, and the strategy keeps acting
on a view formed hours ago under different conditions. With a TTL, a stalled AI plane degrades to
"no advisory" within a bounded time, automatically.

---

## 7. Monitoring

### Model performance (requirement 20)

Tracked per model version, continuously:

| Metric | Detects |
|---|---|
| Prediction distribution vs training distribution | Concept drift |
| Feature distribution vs training distribution | Covariate shift |
| Calibration (predicted vs realized) | Confidence decay |
| Hit rate and outcome distribution by conviction bucket | Whether conviction means anything |
| Inference latency (p50/p95/p99) | Execution-path degradation |
| Failure rate: timeouts, schema violations, exceptions | Operational health |
| Realized contribution vs the deterministic baseline | **Whether the model earns its place** |

The last row is the one that should decide a model's fate. A model whose realized contribution
over the deterministic baseline is indistinguishable from zero is complexity, cost, and risk
with nothing on the other side of the ledger — and it should be retired regardless of how good
its offline metrics look.

Breaches feed `ModelDriftGuard`, which is a protection in the risk plane (see
[`RISK_ARCHITECTURE.md`](RISK_ARCHITECTURE.md) §4) — so model degradation produces a time-boxed
trading restriction, not merely a dashboard change.

### LLM-specific

Cost per decision and per period against budget; token usage; retry and schema-violation rates;
citation-resolution failure rate; inter-run variance on identical inputs (a direct measure of
nondeterminism); provider availability and error rates.

Inter-run variance deserves a note: running the same input twice and comparing the output is
cheap, and a model whose advisory flips direction on identical inputs is telling you its output
is noise. That is worth measuring before it is worth acting on.

---

## 8. Provider abstraction

TradingAgents' `llm_clients` layer, kept:

```
LLMProvider (port)
  invoke(messages, schema) -> StructuredResponse
  capabilities() -> ModelCapabilities
```

With a **declarative capability table** rather than model-name conditionals:

```
ModelCapabilities
  supports_tool_choice, supports_json_mode, supports_json_schema
  preferred_structured_method
  max_context, max_output
  requires_reasoning_roundtrip
  cost_per_input_token, cost_per_output_token
```

Adding a provider quirk means editing a table, not editing dispatch logic. This is the same shape
as CCXT's `has` and Freqtrade's `_ft_has` — three domains, one answer. Providers are lazily
imported so the platform does not require every vendor's SDK to start or to run its tests.

Two-tier routing (TradingAgents' `quick_thinking` / `deep_thinking`): cheap models for breadth
and extraction, capable models where a judgement is actually made. Cost is spent where a decision
happens.

---

## 9. Continuous learning (requirement 25)

The loop, closed:

```
    DecisionJournal (resolved outcomes)
              │
              ▼
    ┌─────────────────────┐
    │  Label generation   │  outcomes become supervised labels
    └──────────┬──────────┘
               ▼
    ┌─────────────────────┐
    │  Scheduled retrain  │  walk-forward; train/validate/trade disjoint
    └──────────┬──────────┘
               ▼
    ┌─────────────────────┐
    │  Candidate validate │  bias audit + walk-forward + robustness
    └──────────┬──────────┘
               ▼
    ┌─────────────────────┐
    │  Shadow deployment  │  predict live, execute nothing, compare to incumbent
    └──────────┬──────────┘
               ▼
    ┌─────────────────────┐
    │  Promotion decision │  out-of-sample only; human authorization for LIVE
    └──────────┬──────────┘
               ▼
    ┌─────────────────────┐
    │  Monitored rollout  │  drift monitoring; automatic rollback on breach
    └─────────────────────┘
```

**Shadow deployment** is the step most systems skip and the one that catches the most. A
candidate model runs live, produces real predictions on real data at real timing, and executes
nothing. Its predictions are recorded and compared against the incumbent's and against realized
outcomes. This catches the entire class of bugs that only appear with live data timing —
feature-computation differences between offline and online paths, unexpected nulls, and
distribution shift that the historical validation window did not contain.

**Guardrails on the loop:**

- Retraining is **scheduled**, not triggered by poor performance. Retraining because results
  were bad is a feedback loop that chases noise, and it will fit the model to whatever just
  happened.
- Every retrain runs the full validation gauntlet. No fast path.
- Promotion to `LIVE` requires human authorization.
- Automatic **rollback** on drift breach or performance breach — reverting to the previous
  version is always available and always tested.
- The **deterministic baseline never changes as part of this loop.** It is the fixed reference
  against which everything else is measured; a baseline that drifts with the models cannot serve
  as a control.

**What is deliberately not automated:** promotion to live capital, changes to risk limits,
changes to the deterministic baseline, and changes to the regime override thresholds. Each of
those is a decision where being wrong is expensive and being slow is cheap.
