# Trading Machine

An exchange-agnostic crypto trading **research**, **paper-trading**, and
(explicitly gated) **live-trading** platform.

> **No profitability claim is made anywhere in this repository.** The system is
> built for robustness, explainability, and survivability under adverse
> conditions — not for backtest return. A backtest is a measurement under stated
> assumptions; this platform's job is to make those assumptions explicit, falsify
> them where it can, and report uncertainty rather than a point estimate.

Built to the architecture in [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md),
derived from a source audit of nine reference systems.

## Quick start

```bash
make setup      # create the venv and install dependencies
make test       # run the full suite
make audit      # lookahead + recursive bias audits
make paper      # run paper trading (the default mode)
make dashboard  # equity, exposure, risk, health
make health     # can the system start and reconcile?
```

Paper trading is the default. Live trading requires three independent opt-ins and
is refused otherwise.

## What it does

| Command | Purpose |
|---|---|
| `tm config` | Effective configuration and its content hash |
| `tm health` | Start, reconcile, and report component health |
| `tm audit` | Empirical lookahead and warm-up-stability audits |
| `tm backtest` | Backtest on synthetic data, gated on the bias audit |
| `tm paper` | Paper trading against a simulated venue fed real depth |
| `tm dashboard` | Equity, exposure, drawdown, risk, execution |
| `tm live` | Refuses unless every safety precondition holds |

## The containment model

Intent flows inward through gates that can only *remove* permission; facts flow
outward. Each ring can only name types from rings further out.

```
RING 4  AI / ML advisory plane          emits AdvisoryPacket — no size, no price,
                                        no venue. Cannot express an order.
           │  Gate A: schema, freshness, provenance, citations, budget
           ▼
RING 3  Deterministic strategy runtime  emits OrderIntent
           │  Gate B: RISK ENGINE — a mandatory hop, not a function call
           ▼
RING 2  Execution control               order state machine, executors, reconciliation
           │  Gate C: throttle, precision, idempotency
           ▼
RING 1  Venue adapters                  CCXT / native / SimulatedVenue
RING 0  The exchange (untrusted)
```

**Why this holds rather than being a convention:**

- `Order.from_approved_intent` is the only constructor that produces an order, and
  it requires a `RiskDecision` that *approves that specific intent*. A verdict for
  another intent is refused.
- The message bus enforces registered publishers. Publishing an order event from
  anywhere but the execution engine raises `PublisherNotAuthorised`.
- `AdvisoryPacket` has no quantity, price, order-type, side, or venue field. A test
  asserts this, and a second test statically checks that no module under `ai/`
  imports an execution type.
- The decision engine caps advisory weight at 0.25 and refuses any directional
  decision the deterministic components do not support.
- **Removing the entire AI plane leaves a working system.** That is a test, not an
  aspiration.

## Layout

```
core/       domain models, events, message bus, clock, state cache, configuration
data/       venue-agnostic providers, CCXT adapter, bitemporal catalog, ingestion
research/   indicators, point-in-time features, strategies, backtesting, bias audits,
            walk-forward, Monte Carlo, parameter search
ai/         analyst agents, research graph, advisory gate, decision engine,
            two-phase memory, model registry
risk/       15-check risk engine, position sizers, protections, kill switch
execution/  order state machine, venue port, simulated venue, engine, reconciliation
monitoring/ metrics, health, CLI dashboard
storage/    durable snapshots and crash recovery
apps/       kernel, paper-trading runtime, CLI
tests/      unit, integration, adversarial
```

## Properties worth knowing about

**Determinism.** Nothing outside `core/clock/clock.py` reads the wall clock — a
static test enforces it. Given the same data, config, code, and seed, a research
run reproduces exactly.

**Point-in-time correctness.** A bar becomes available at its **close**, never its
open. Features carry `ts_available`; the risk engine denies intents built on stale
or warm-up-unmet data.

**The bias auditors caught two real bugs in this codebase.** Warm-up declarations
for EMA/RSI/ATR were optimistic, and three indicators computed variance with a
shortcut that suffers catastrophic cancellation at price magnitudes. Both were
fixed by correcting the code, never by loosening the tolerance.

**Retry safety.** Venue errors are classified as *deterministic refusal* (never
retry) or *unknown outcome* (never blind-retry — reconcile instead). Client order
IDs are deterministic, so a repeat submission is idempotent at the venue.

**Evidence-gated reconciliation.** A position recovered from bounded venue history
is marked `economics_proven=False` and contributes zero PnL rather than a
fabricated cost basis.

**Graduated safety.** `TradingState` is `ACTIVE / REDUCING / FLATTENING / HALTED`.
`REDUCING` denies exposure-increasing orders while permitting exits, because a
binary halt strands open positions. Even `HALTED` admits reduce-only barrier exits.

**Thin samples are not reported.** Below ~30 trades, Sharpe and friends are
withheld rather than printed, because a four-trade Sharpe is not a result.

## Configuration

Defaults live in `configs/default.yaml`. Environment variables override with `TM_`
and `__` for nesting (`TM_RISK__MAX_DRAWDOWN_PCT=0.05`). Copy `.env.example` to
`.env`.

Configuration is validated for coherence at construction. A staleness deadline
shorter than 1.5× the bar interval, for instance, is refused — it would deny every
order as stale and present as a working system with no signals.

### Enabling live trading

Three independent gates, deliberately:

1. `TM_ENVIRONMENT=LIVE`
2. `LIVE_TRADING_ENABLED=true`
3. `tm live --i-understand-the-risk`

Plus a `VenuePort` implementation for your exchange that has passed venue
conformance. No live adapter ships in this build.

## Testing

```bash
make test         # 476 tests
make adversarial  # the containment suite, verbosely
make lint         # ruff
make typecheck    # mypy --strict, clean across 98 modules
```

The adversarial suite attempts each bypass and asserts it fails: AI reaching risk,
invalid orders reaching a venue, stale data trading, drawdown not halting,
duplicate events double-counting, backtests seeing future bars, models training on
test data, and live trading enabling implicitly.

## Docker

```bash
make docker-build
make docker-paper
```

The image runs as a non-root user, defaults to paper, and ships no path to a live
exchange.

## Status

See [`../docs/IMPLEMENTATION_STATUS.md`](../docs/IMPLEMENTATION_STATUS.md) for what
is complete, partial, and deliberately not built.
