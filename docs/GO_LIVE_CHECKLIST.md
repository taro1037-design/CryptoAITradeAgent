# Go-Live Checklist

> **The system is PAPER TRADING ONLY. This checklist is not authorisation to trade
> live — it is the list of things that must be true, and the human approvals that
> must be recorded, before anyone may consider it.**
>
> **No automated process may complete, tick, or act on this checklist.** Every gate
> below requires a named human, and the two final approvals require two different
> named humans. A tool that ticks its own box has not been reviewed.

At the time of writing, **this checklist is not passed**. Sections A and B contain
open items, and Section C has not been started.

---

## How the software enforces this

The checklist is a process. These are the mechanisms that stand behind it, so that
skipping the process is not merely against policy but structurally difficult:

- `Environment.PAPER` is the default. `LIVE` requires the environment set **and**
  `LIVE_TRADING_ENABLED=true`. Either alone is refused at config load
  (`AppConfig._check_live_gate`).
- An environment variable alone cannot flip the environment
  (`test_env_var_alone_cannot_flip_the_environment`).
- `LIVE` paired with a simulated venue is refused. `LIVE` paired with a `TestClock`
  is refused (`Kernel._validate_wiring`).
- `RiskConfig.live_notional_cap` is a hard per-order ceiling, deliberately redundant
  with every other limit (ADR-022).
- `KillSwitch.resume` from `HALTED` requires a named authoriser and raises without
  one. Automation cannot clear a halt it did not understand.
- Trading is disabled until startup reconciliation is clean (`Kernel.start`).

---

## Section A — Engineering preconditions

Every item must be **verified by name**, not asserted.

### A1. Test and analysis gates

- [ ] `make test` — all tests pass (currently 568). Verified by: ________ Date: ______
- [ ] `make lint` — clean. Verified by: ________ Date: ______
- [ ] `make typecheck` — `mypy --strict` clean. Verified by: ________ Date: ______
- [ ] `make adversarial` — the full containment, red-team and scenario suites pass.
      Verified by: ________ Date: ______
- [ ] `make benchmark` — latency recorded and compared against the figures in
      `RED_TEAM_REPORT.md` §4. Verified by: ________ Date: ______
- [ ] Every finding in `RED_TEAM_REPORT.md` is closed **and** carries a regression
      test that fails when reverted. Verified by: ________ Date: ______

### A2. Open limitations acknowledged

Each item in `KNOWN_FAILURES.md` must be individually read and signed off as either
*resolved* or *accepted with a stated reason*. Blanket acceptance does not count.

- [ ] §1 no margin/liquidation model — resolved / accepted because: ____________
- [ ] §2 never run outside one process — **this must be RESOLVED, not accepted**
      (see Section B)
- [ ] §3 feature recompute cost — resolved / accepted because: ____________
- [ ] §4 uncalibrated attribution thresholds — resolved / accepted because: ______
- [ ] §5 deleveraging overshoot — resolved / accepted because: ____________
- [ ] §6 crude regime classification — resolved / accepted because: ____________
- [ ] §7 untested delisting path — resolved / accepted because: ____________
- [ ] §8 single-venue runtime — resolved / accepted because: ____________
- [ ] §10 optional evidence resolution — resolved / accepted because: ____________
- [ ] §11 no liquidity-adjusted exits — resolved / accepted because: ____________

Signed: ________________ Date: ______

### A3. Security

- [ ] API keys stored in a secrets manager, never in a file, an image, or an
      environment file committed anywhere.
- [ ] Exchange API keys scoped to **trade only**. Withdrawal permission disabled and
      verified by attempting a withdrawal and being refused.
- [ ] IP allowlisting enabled at the exchange where supported.
- [ ] Key rotation procedure written, and rehearsed at least once.
- [ ] TLS verification enabled on every outbound path; no verification bypass exists
      anywhere in the tree.
- [ ] An independent reviewer has confirmed no credential appears in source, config,
      logs, or container images.

Signed: ________________ Date: ______

---

## Section B — Paper trading evidence

**This section cannot be completed by testing. It requires elapsed time.**

- [ ] The system has run continuously in PAPER mode against **live market data** for
      at least **30 consecutive days**.
- [ ] Over that period it survived at least one real venue disruption — an outage,
      a WebSocket disconnect, or a rate-limit event — and recovered without operator
      intervention. Incident referenced: ____________
- [ ] It survived at least one **process restart with an open position**, and
      reconciliation recovered the correct state. Incident referenced: ____________
- [ ] Zero unexplained position discrepancies against the venue.
- [ ] Zero orders that reached the venue without a recorded risk verdict.
- [ ] Every risk limit that fired did so for a reason reconstructible from
      `explain()` alone, without reading source.
- [ ] At least 100 closed trades, each with an outcome attribution and its
      justification.
- [ ] The calibration table has enough scored decisions to be meaningful, and
      conviction is shown to carry information — or the strategy is not promoted.
- [ ] Backtest and paper results over the same period are compared, and their
      divergence is **explained**, not merely noted.
- [ ] Attribution thresholds (`KNOWN_FAILURES.md` §4) recalibrated against the real
      fills observed.

Signed: ________________ Date: ______

---

## Section C — Live readiness

Not started. Do not begin until A and B are complete and signed.

### C1. Operational

- [ ] Runbook written: what to do when the venue is down, when reconciliation fails,
      when the kill switch fires, when the process will not start.
- [ ] Named on-call owner, reachable, with authority to halt.
- [ ] Alerting proven by deliberately triggering each alert and confirming a human
      received it.
- [ ] A dashboard showing position, exposure, PnL, trading state and data staleness,
      confirmed to work from a phone.
- [ ] Log retention configured; decision records durable and queryable after a
      restart.

### C2. Financial gates

- [ ] Initial capital is an amount the owner is **fully prepared to lose**. Amount:
      ____________
- [ ] `RiskConfig.live_notional_cap` set to a per-order ceiling appropriate to that
      capital. Value: ____________
- [ ] `max_gross_exposure`, `max_drawdown_pct`, `daily_loss_limit_pct` set
      deliberately for live, not inherited from paper defaults.
- [ ] A written stop condition: the loss, drawdown, or count of unexplained events at
      which the system is switched off regardless of what it is doing. Stated:
      ____________
- [ ] Tax and accounting treatment understood.
- [ ] Regulatory position understood for the operator's jurisdiction and the venue.

### C3. Staged rollout

Live trading is not switched on. It is stepped up, and any step may send it back.

- [ ] **Step 1:** smallest venue-permissible size, one instrument, 7 days. Every
      trade reviewed individually against its `explain()` output.
- [ ] **Step 2:** if and only if Step 1 produced no unexplained event — 10% of
      intended size, 14 days.
- [ ] **Step 3:** if and only if Step 2 produced no unexplained event — 50% of
      intended size, 30 days.
- [ ] **Step 4:** full intended size. Reviewed monthly thereafter.

At every step: **one unexplained discrepancy returns the system to paper.** Not a
warning, not a note in a log — back to paper, with a written explanation before it
comes out again.

---

## Final authorisation

To be completed only when Sections A, B and C are fully signed.

I confirm that I have personally reviewed `PRODUCTION_READINESS.md`,
`RED_TEAM_REPORT.md` and `KNOWN_FAILURES.md`; that I understand this system makes
**no claim of profitability** and that its testing establishes robustness only; that
I understand the capital committed may be lost in full; and that I am authorising
live trading with that understanding.

**Technical owner**

Name: ________________  Signature: ________________  Date: ______

**Capital owner** — must be a different person

Name: ________________  Signature: ________________  Date: ______

**Amount authorised:** ____________

**Stop condition:** ____________

**Review date:** ____________

---

## Reverting to paper

Always available, never requires approval, and should be used on any doubt:

1. Set `LIVE_TRADING_ENABLED=false`.
2. Restart. The config gate refuses `LIVE` without the flag, and the default is
   PAPER.
3. Reconcile against the venue and confirm every position is accounted for.
4. Write down what happened, before the details fade.

Turning it off is not a failure. Leaving it on because turning it off felt like
admitting something is how the losses in this field actually happen.
