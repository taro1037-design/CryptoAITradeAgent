# Risk Architecture

Covers requirements 14 (risk management), 15 (position sizing), 22 (fail-safe / kill switch),
and the containment principles (2, 3, 4, 5).

Design sources: NautilusTrader (mandatory-hop risk engine, `TradingState`, typed deny reasons),
Hummingbot (`BudgetChecker` incremental collateral locking, per-position barriers), Freqtrade
(`IProtection` time-boxed locks, windowed drawdown against pre-window state), FinRL (systemic
regime override, in-sample threshold calibration), Backtrader (`Sizer` as a separate component).

---

## 1. The structural guarantee

Risk is **not** a library that a well-behaved strategy calls. It is a mandatory hop in the
message topology.

```
Strategy ──publish──► [intent endpoint] ──► RiskEngine ──► [command endpoint] ──► ExecutionEngine
                            ▲                                       ▲
                    only the RiskEngine                   only the RiskEngine
                    subscribes here                       publishes here
```

Three properties make this a guarantee rather than a convention:

1. **The strategy holds no reference that reaches execution.** There is no execution client, no
   venue adapter, and no `TradingCommand` constructor in a strategy's dependency graph.
2. **The command endpoint has exactly one registered publisher.** The bus rejects publication
   from anything else at registration time, not at runtime — an unauthorized publisher fails to
   start rather than failing on its first order.
3. **`bypass` is a construction-time flag refused in `PAPER` and `LIVE`.** It exists for unit
   tests of the execution engine in isolation, and a kernel constructed with `bypass=True` in a
   non-research context raises.

This is NautilusTrader's arrangement, and it is the reason we can state principles 3–5 as facts
rather than as review checklist items. The AI plane is contained one ring further out and cannot
even name `TradeIntent` — see [`AI_ARCHITECTURE.md`](AI_ARCHITECTURE.md) §5.

---

## 2. The check pipeline

Ordered, short-circuiting, fully logged. Every check records its inputs and its result into the
`RiskVerdict`, whether it passed or failed — the verdict is a complete record of the reasoning,
not just its conclusion.

```
TradeIntent
    │
 1. INTENT VALIDITY ......... well-formed? known strategy? known instrument?
 2. TRADING STATE ........... ACTIVE / REDUCING / FLATTENING / HALTED
 3. PROTECTION LOCKS ........ instrument locked? venue locked? global locked?
 4. INSTRUMENT STATUS ....... tradeable? not delisted? not in auction/halt?
 5. DATA FRESHNESS .......... required inputs fresh? warm-up satisfied?
 6. PRECISION & LIMITS ...... price/size precision; min/max size; min notional
 7. POSITION LIMITS ......... per-instrument cap; concentration cap
 8. EXPOSURE LIMITS ......... gross, net, per-venue, per-correlation-cluster
 9. LEVERAGE & MARGIN ....... account leverage; maintenance-margin headroom
10. NOTIONAL LIMITS ........ per-order; per-instrument-per-day; per-strategy-per-day
11. COLLATERAL ............. affordable *after* fees, with incremental locking
12. REDUCE-ONLY ............ if reduce-only, does it actually reduce?
13. LOSS BUDGETS ........... daily / weekly / drawdown budget remaining?
14. RATE LIMITS ............ submission and modification rate per strategy and globally
15. SANITY ................. price within N× spread of mid; size within M× ADV
    │
    ▼
RiskVerdict: ALLOW | ALLOW_REDUCED(qty) | DENY(reason)
```

### Notes on individual checks

**Check 2 — trading state** is early because a halted system should spend no effort evaluating
an order it will refuse.

**Check 5 — data freshness** is a risk check, not a data check. Acting on stale data is a risk
event. A strategy whose inputs are `STALE` is suppressed here, uniformly, rather than each
strategy being trusted to check for itself.

**Check 6 — precision and limits** uses the venue's own `precision` and `limits` from CCXT's
market metadata. Rejecting here saves a round trip and, more importantly, keeps the order log
free of avoidable venue rejections — a log full of avoidable rejections hides the meaningful
ones.

**Check 8 — correlation clusters.** Crypto assets are heavily correlated, and per-instrument
limits alone permit a portfolio that is ten expressions of one bet. Clusters are computed from
a rolling correlation estimate over a declared window, **recomputed on a schedule and pinned for
the duration of a research run** so the cluster definition itself does not leak future
correlation into a past decision.

**Check 11 — collateral with incremental locking** is Hummingbot's `BudgetChecker` pattern. When
a batch of intents is evaluated, each approval **locks** its collateral so the next candidate
sees the reduced balance:

```
reset_locked()
for each intent in batch:
    adjusted = validate_against(available_balance - locked)
    lock(adjusted.collateral)
    yield adjusted
reset_locked()
```

Without this, N orders that each individually fit are all approved and collectively
over-allocate. `all_or_none` selects between scaling an intent down and rejecting it outright —
an explicit policy rather than an implicit one. Fees are included in the collateral computation,
because an order that is affordable before fees and not after is an order that will be rejected
by the venue.

**Check 12 — reduce-only** must verify that the order *actually* reduces given the current
position side and quantity, not merely that a flag is set. NautilusTrader's
`would_reduce_only(pos_side, pos_quantity)` is the correct shape, along with denying when the
referenced position does not exist rather than treating a missing position as permission.

**Check 15 — sanity** is the last line against a bug in everything above it: an order priced far
from the market, or sized far beyond typical volume, is refused regardless of what every prior
check concluded. Cheap, and it has caught real incidents in every system that has one.

### Deny is an event

A denial publishes `OrderDenied(intent_id, reason, checks_run, ts)`. It is persisted, counted,
alertable, and attributable to a strategy and — where applicable — to an advisory packet.
**A denial is never a silent return code.** A system that denies orders silently is a system
whose risk configuration is wrong in ways nobody will discover.

Denial-rate monitoring is itself a signal: a strategy whose denial rate rises is either
misconfigured or drifting, and both are worth knowing before they become a loss.

---

## 3. Trading state machine

Four states. The middle two are what distinguish a usable safety system from a panic button.

```
        ┌──────────────────────────────────────────────┐
        │                                              │
        ▼                                              │
   ┌─────────┐  soft breach   ┌──────────┐  recovery ──┘
   │ ACTIVE  │───────────────►│ REDUCING │◄──────────┐
   └─────────┘                └──────────┘           │
        │                          │                 │
        │ hard breach              │ escalation      │ operator
        │                          ▼                 │
        │                   ┌────────────┐           │
        ├──────────────────►│ FLATTENING │           │
        │                   └────────────┘           │
        │                          │                 │
        ▼                          ▼                 │
   ┌──────────────────────────────────────┐          │
   │              HALTED                   │──────────┘
   │  (manual resume only, after reconcile)│
   └──────────────────────────────────────┘
```

| State | New exposure | Reducing orders | Barriers | Exit |
|---|---|---|---|---|
| `ACTIVE` | allowed | allowed | enforced | — |
| `REDUCING` | **denied** | allowed | enforced | automatic on recovery, or escalate |
| `FLATTENING` | denied | **actively closing** | enforced | to `HALTED` when flat |
| `HALTED` | denied | denied | enforced locally | **manual only**, after reconciliation |

`REDUCING` is the state that matters most, and it is the one most systems lack. A binary halt
strands open positions with no way to close them — frequently *more* dangerous than whatever
triggered the halt. In `REDUCING`, an order is denied if it would increase net exposure in the
instrument, and permitted if it would decrease it. The system de-risks itself without a human,
and recovers automatically if the condition clears.

`FLATTENING` is `REDUCING` plus active closure: the system generates exit orders for open
positions using the normal execution path, so exits are still risk-validated, still throttled,
and still recorded.

In `HALTED`, **executor barriers still run locally**. A halted system that stops enforcing
stop-losses has made things worse. What `HALTED` stops is *new* decisions, not existing
protections.

---

## 4. Protections

Freqtrade's `IProtection` pattern: a protection observes trading outcomes and returns a
**time-boxed lock with a reason**.

```
ProtectionResult
  locked: bool
  scope: INSTRUMENT | VENUE | STRATEGY | GLOBAL
  until: Timestamp
  reason: str
  side: LONG | SHORT | BOTH        # directional locks are permitted
```

| Protection | Trigger | Typical scope |
|---|---|---|
| `StoplossGuard` | N stop-loss exits within a window | Instrument, then global |
| `MaxDrawdown` | Drawdown over a rolling window exceeds threshold | Global |
| `LowProfitPairs` | Instrument consistently unprofitable over a window | Instrument |
| `CooldownPeriod` | Any exit | Instrument, brief |
| `RejectionGuard` | Repeated venue rejections | Instrument or venue |
| `LatencyGuard` | Sustained latency-budget breach | Venue |
| `DataQualityGuard` | Sustained staleness, gaps, or checksum failures | Instrument or venue |
| `ModelDriftGuard` | Feature or prediction drift beyond threshold | Strategy |
| `VolatilityGuard` | Realized volatility regime shift beyond threshold | Instrument |

Locks are persisted, so a restart does not clear them — a bot that forgets its cooldown on
restart will restart-loop straight back into whatever it was protecting itself from.

Two implementation notes from the audit:

- **Windowed drawdown must be computed against pre-window state.** Freqtrade's `MaxDrawdown`
  reconstructs the actual starting balance by summing PnL from all trades closed *before* the
  window. A drawdown computed only over trades inside the window is measuring the wrong thing.
- **Locks carry a reason string that reaches the operator console and the alert.** "Locked until
  14:32" is not actionable; "3 stoplosses in 20 minutes, locked until 14:32" is.

---

## 5. Position sizing

Backtrader's decomposition: **the strategy decides direction and conviction; the `Sizer` decides
quantity.** These are different problems with different failure modes, and a strategy with a
good edge and bad sizing loses money in a way you cannot debug if they are one function.

```
Sizer.size(intent, portfolio_state, market_state, instrument, risk_budget) → Quantity
```

Sizing runs **before** the risk engine and is subject to it. A `Sizer` is not a risk control —
it is an allocation policy that the risk engine then validates. Confusing the two produces a
system where the only thing preventing an oversized order is the correctness of the sizing
formula.

| Sizer | Basis | Notes |
|---|---|---|
| `FixedNotional` | Constant quote-currency amount | Baseline; useful precisely because it is boring |
| `FixedFractional` | Fraction of equity | Scales with the account, including downward after losses |
| `VolatilityTargeted` | Target contribution to portfolio volatility | Requires a volatility estimate with a declared warm-up |
| `RiskPerTrade` | Distance to stop × acceptable loss | Couples sizing to the barrier, which is usually what people mean |
| `KellyFractional` | Capped fraction of a Kelly estimate | **Hard-capped.** Kelly on estimated parameters is aggressive and estimation error is unbounded |
| `EqualRiskContribution` | Portfolio-level risk parity | Requires a stable covariance estimate; degrades poorly when it is not stable |

Every sizer output passes through:

1. Instrument precision and lot-size rounding (**always down**, never up)
2. Minimum size and minimum notional — below either, the intent is dropped, not rounded up
3. Maximum size and maximum notional caps
4. Available-collateral cap *after* fees
5. The risk engine's own limits, which may further reduce (`ALLOW_REDUCED`)

Rounding **down** is not arbitrary. Rounding up can convert an affordable order into an
unaffordable one, and it can push a position past a limit that was checked before rounding.

### Sizing under uncertainty

Where an advisory packet contributes conviction, its influence on size is **bounded and
declared** in the strategy spec — for example, conviction may scale size within
`[0.5×, 1.0×]` of the deterministic baseline size, never beyond it. An advisory packet can
reduce or modestly increase a position within a declared band; it can never be the reason a
position is large. This is a deliberate asymmetry: AI input is allowed to express caution
freely and enthusiasm only within a fence.

---

## 6. Failure responses

| Failure | Detection | Risk response |
|---|---|---|
| Stale market data | Staleness deadline breach | Suppress dependent strategies; sustained → `REDUCING` |
| Data gaps / checksum failures | Ingestion validators | `DataQualityGuard` lock on the instrument or venue |
| Clock drift | Venue time comparison | Warn → disable time-sensitive orders → `HALTED` |
| Exchange outage | Consecutive unknown-outcome errors; status endpoint | Stop new intents for the venue; continue reconciling; sustained → `REDUCING` |
| Deterministic rejection (`ExchangeError`) | Gate C classification | Never retry; attribute to intent; repeated → `RejectionGuard` |
| Unknown outcome (`OperationFailed`) | Gate C classification | **Never blind-retry**; mark in-flight; reconcile |
| Model / LLM failure | Timeout, schema violation, drift breach | Advisory absent → strategy uses its deterministic baseline. Never blocks trading |
| Reconciliation mismatch | Position or order comparison beyond tolerance | Attempt evidence-gated repair; unexplainable → `HALTED` |
| Corrupted state | Invariant violation | `HALTED` + forensic snapshot + explicit human resume |
| Runaway submission rate | Rate limiter at check 14 | Throttle → protection lock → `HALTED` |
| Loss budget breach | Realized + unrealized against budget | `REDUCING` (soft) or `FLATTENING` (hard) |
| Latency budget breach | Per-hop measurement | Cancel or downgrade the order; sustained → `LatencyGuard` |
| Correlation regime shift | Cluster recomputation | Recompute exposure; may force `REDUCING` |

The consistent shape: **degrade, do not guess.** Every response either reduces the system's
freedom of action or stops it. None of them fabricate state, and none of them retry into an
unknown.

---

## 7. Kill switch

### Triggers

**Manual** — operator console, CLI, and a signal handler. Available in every environment and
tested on a schedule. A kill switch that has never been pulled is a kill switch that does not
work.

**Automatic** — each with a configured threshold, each recorded with its trigger values:

| Trigger | Default response |
|---|---|
| Daily loss budget exceeded | `FLATTENING` |
| Drawdown from peak exceeds threshold | `FLATTENING` |
| Reconciliation mismatch beyond tolerance | `HALTED` |
| Clock drift beyond `halt_ms` | `HALTED` |
| Invariant violation / corrupted state | `HALTED` |
| Order submission rate beyond hard ceiling | `HALTED` |
| Venue unreachable beyond duration threshold | `REDUCING` for that venue |
| Systemic regime breach (see §8) | `REDUCING` or `FLATTENING` |
| Unexplained position appears | `HALTED` |

### Response

1. Transition state (`REDUCING` / `FLATTENING` / `HALTED`)
2. Cancel resting orders where the state requires it
3. Persist the trigger, its inputs, and a state snapshot
4. Alert with severity, trigger detail, and a runbook link
5. **Continue enforcing executor barriers** — protection does not stop
6. **Continue reconciling** — a halted system still needs to know its true position

### Resume

`HALTED → ACTIVE` requires, in order: reconciliation clean, the triggering condition cleared,
and explicit human authorization. There is no timer-based auto-resume from `HALTED`, because the
conditions that cause `HALTED` are the ones where automation has already demonstrated it does
not understand the situation.

`REDUCING → ACTIVE` may be automatic when the condition clears and a cooldown has elapsed, since
`REDUCING` is a graduated response to a soft breach rather than evidence of a broken system.

---

## 8. Systemic regime override

FinRL's turbulence gate, generalized: a market-regime measure that **overrides the strategy
layer entirely**, sitting *below* the intelligence in the stack.

```
RegimeMonitor → RegimeState { NORMAL | ELEVATED | EXTREME }
```

Inputs: realized volatility across the universe, cross-asset correlation (a jump toward 1 is the
classic stress signature), aggregate liquidation volume, order book depth collapse, funding rate
extremes, spread widening.

| Regime | Effect |
|---|---|
| `NORMAL` | No effect |
| `ELEVATED` | Position size multiplier reduced; new-position rate limited |
| `EXTREME` | `REDUCING` or `FLATTENING`, per configuration |

Three properties are essential and each is taken directly from what FinRL got right:

1. **It does not consult any model.** It is a deterministic function of market state. A regime
   detector that an ML model can influence is not a circuit breaker.
2. **Thresholds are calibrated on in-sample data only.** FinRL uses the 90th percentile of
   *training-window* turbulence. Calibrating a risk threshold on the evaluation window is
   leakage that looks like prudence, and it produces a risk control that is perfectly tuned to
   a period it will never see again.
3. **It overrides everything above it.** No strategy, advisory packet, or model output can
   suppress it.

---

## 9. Risk configuration

All limits are declarative, versioned, hashed, and immutable at runtime. A change is a config
version bump recorded in the event store — so "why did this order pass?" is answerable by
looking up the config version active at that moment, not by asking what the file says today.

```
RiskConfig (version, hash)
  # exposure
  max_gross_exposure, max_net_exposure
  max_exposure_per_instrument, max_exposure_per_venue
  max_exposure_per_correlation_cluster
  max_concurrent_positions

  # per-order
  max_notional_per_order, min_notional_per_order
  max_size_vs_adv_pct, max_price_deviation_from_mid_bps

  # leverage
  max_account_leverage, max_instrument_leverage
  min_maintenance_margin_ratio

  # loss budgets
  daily_loss_budget, weekly_loss_budget
  max_drawdown_from_peak
  per_strategy_daily_loss_budget

  # rate
  max_orders_per_minute_per_strategy, max_orders_per_minute_global
  max_modifications_per_minute

  # data
  max_data_staleness_per_field
  max_clock_drift_warn_ms, max_clock_drift_halt_ms

  # regime
  regime_thresholds                 # calibrated in-sample; calibration window recorded
  regime_size_multipliers

  # protections
  protection_definitions

  # environment
  environment: RESEARCH | PAPER | LIVE
  live_notional_cap                 # a hard ceiling independent of every other limit
```

`live_notional_cap` is deliberately separate from and redundant with the other limits. It is a
single number an operator can set that no strategy, config path, or bug in the limit arithmetic
can exceed. Redundancy in a safety system is a feature.

---

## 10. Risk observability

Every check result is recorded, not just the failures. That makes the following answerable:

- Denial rate by reason, by strategy, by instrument, over time
- Distance to each limit — *how close* did we come, not merely whether we breached
- Which checks have never denied anything (candidates for being wrong, missing, or misconfigured)
- Which checks deny most often (candidates for being miscalibrated or for a strategy that is drifting)
- Time spent in each `TradingState`, with the trigger for each transition
- Protection lock frequency and duration by protection type
- Exposure time series against every limit

The second bullet is the one that pays off in practice. A limit that is never approached is not
protecting anything; a limit that is approached constantly is about to fire. Both are visible
only if near-misses are recorded, and near-misses are invisible in a system that only logs
failures.
