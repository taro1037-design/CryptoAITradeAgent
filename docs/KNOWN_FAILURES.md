# Known Failures and Limitations

What this system does not do, cannot do, or has not been shown to do. Nothing here
is a bug report — every item is a deliberate boundary or an untested area, stated so
that nobody discovers it with real money.

Ordered by how much damage the gap could cause if forgotten.

---

## 1. No margin, maintenance, or liquidation model

**Where:** `research/backtesting/engine.py`, and the system generally.

The backtest engine is cash-only. It never borrows, so it has no maintenance
requirement, no margin call, and no liquidation price. `position_fraction > 1` now
raises rather than silently simulating leverage whose risk it cannot price, and a
PERPETUAL cannot be backtested without an explicit funding model — but **the guards
prevent misuse, they do not supply the capability**.

*Consequence:* any leveraged or margined strategy is out of scope. A backtest of one
would be wrong in the direction that hurts, because the run that liquidates is the
run that never appears.

*What it would take:* a margin engine tracking initial and maintenance requirements
per venue, a liquidation-price calculation per position, and forced-liquidation
events in the fill model. Substantial, and unnecessary until a leveraged strategy is
actually wanted.

---

## 2. Nothing has run outside one process against a simulated venue

Every property in `PRODUCTION_READINESS.md` was verified in-process. The system has
never survived:

- a real process restart mid-position,
- a real network partition,
- a real exchange's rate limits, error taxonomy, or partial-fill behaviour,
- a real WebSocket reconnect with a sequence gap,
- clock drift against a real NTP-disciplined venue.

Crash-recovery and reconciliation are implemented and unit-tested. They have never
been exercised by an actual crash.

*Consequence:* the reliability verdict is WARNING and cannot become PASS without
this. It is the single largest gap in the audit, and it is not closable by writing
more tests.

---

## 3. Full-window feature recomputation is O(history) per cycle

**Measured:** `feature_set.compute` over 500 bars takes 10,628µs — **98.6%** of
cycle time. Everything else together is 155µs.

Not fixed, deliberately. At the 1h timeframe the system runs on, 10ms per cycle is
four orders of magnitude inside budget, and incremental indicator state is a real
complexity cost — stateful indicators are harder to audit for lookahead, which is a
property worth more than the microseconds.

*It becomes a real problem* below roughly a 1-second decision cadence, or once
history reaches tens of thousands of bars. Either condition should trigger the work;
neither currently holds. `make benchmark` will show it.

---

## 4. Attribution thresholds are uncalibrated defaults

**Where:** `ai/memory/journal.py::OutcomeEvidence`.

The failure-mode taxonomy is enforced and tested. Its *numbers* —
`max_tolerable_slippage_bps = 25`, the volatility-derived noise floor, the
short/long volatility ratio bucketing regimes — are reasonable defaults that have
never been fitted to real fills.

*Consequence:* outcomes may be misattributed at the margins. A trade classified
`BAD_LUCK` that was really `BAD_DECISION` is quietly withheld from training; the
reverse teaches from noise. The taxonomy's *ordering* is the load-bearing part and
is sound; the thresholds are tuning, and tuning them is an output of paper trading
rather than a precondition for it.

---

## 5. Deleveraging can overshoot

**Where:** `apps/paper.py::enforce_exposure`.

When the book drifts over a cap, reduction sizes round **up** and lift to the
venue's `min_size` / `min_notional`. This is correct — rounding down leaves the book
fractionally over and the breach never clears, and an excess smaller than one lot is
otherwise refused as `BELOW_MIN_SIZE` — but it means a 200-unit overage on an
instrument with a 500-unit minimum sells 500.

*Consequence:* a small drift can trigger a larger-than-necessary sale, realising
costs and possibly PnL that a more patient system would not. Chosen knowingly:
being slightly under a limit is safe, being over is not.

---

## 6. Regime classification is deliberately crude

**Where:** `apps/paper.py::_regime_label`.

Three buckets from the ratio of 20-bar to 100-bar realised volatility. It exists to
answer "did the market change underneath this trade" for outcome attribution. It is
not a regime model, will not detect a regime change that does not show up in
volatility, and should not be used for anything else.

---

## 7. Survivorship handling is structural but untested against reality

`Instrument.was_live_at` and `Cache.universe_at` gate the tradeable universe by
listing date, so a backtest cannot trade an instrument before it existed. This has
only been exercised against synthetic instrument histories. **A real delisting has
never been processed** — in particular, a position open at delisting, and the
`ABANDONED` journal path for an outcome that became unknowable.

---

## 8. Single-venue, single-strategy runtime

`PaperTrader` drives one strategy across one or more instruments on one venue.
Cross-venue routing, multi-strategy portfolio allocation, and inventory netting
across strategies are designed for in `ARCHITECTURE.md` and are **not implemented**.
Per-strategy position keying exists in the cache, so the data model supports it; the
runtime does not.

---

## 9. `ruff format` disagrees with the codebase

`ruff check` and `mypy --strict` are clean. `ruff format --check` reports 52 files
it would reformat — mostly hand-aligned dict and call layouts. This predates the
audit (50 files before it) and was left alone: reformatting 52 files during a
security audit would have buried the diff that matters.

*Fix when:* convenient, in a commit that does nothing else.

---

## 10. Advisory evidence resolution is optional

**Where:** `ai/decision/gate.py`.

`AdvisoryGate.validate` takes `known_evidence_ids`. When it is not supplied, the
gate verifies that citations *exist* but not that they *resolve*. The research graph
independently drops unresolvable references and downgrades an uncited directional
view to NEUTRAL, so the composed path is safe — and that is what the test asserts.
But the gate on its own is weaker than it looks, and a future caller that skips the
graph would get less checking than the name implies.

---

## 11. No liquidity-adjusted exit modelling

Exit fills use the same model as entries. A position larger than the book cannot
actually be exited at the modelled price during a crash, when depth vanishes exactly
when the exit is needed. Scenario 4 (flash crash) tests that the *portfolio* stays
consistent through a 35% gap; it does not claim the exit price is achievable.

*Consequence:* backtested drawdowns are optimistic in the tail, which is the part of
the distribution that matters most.

---

## 12. Nothing here is evidence of profitability

Every test asserts consistency, containment, or limit adherence. Not one asserts a
return. The scenario suite's pass condition is explicit that a scenario the strategy
loses money in is a pass.

This is the intended design. The system optimises for robustness and risk-adjusted
behaviour, and it can be entirely correct while every strategy running on it loses
money. Do not read a green test suite as a green trading system.
