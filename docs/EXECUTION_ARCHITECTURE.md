# Execution Architecture

Covers requirements 13 (signal generation), 16 (order management), 17 (execution),
18 (portfolio management), 23 (paper trading), 24 (live trading).

Design sources: NautilusTrader (order state machine, execution engine, reconciliation),
Hummingbot (executors and barriers, shutdown-deadline semantics), CCXT (venue abstraction, error
taxonomy, throttling), Freqtrade (dry-run at the port, venue quirks), Lumibot (broker port
sizing, wiring-time coherence), Backtrader (commission models, volume-capped fills).

---

## 1. From signal to order

```
Strategy ──TradeIntent──► [Sizer] ──► [RISK GATE] ──► TradingCommand
                                                            │
                                                            ▼
                                                    ExecutionEngine
                                                            │
                                              ┌─────────────┴─────────────┐
                                              ▼                           ▼
                                        Executor                  ExecutionAlgorithm
                                   (owns one position,             (slices one order:
                                    owns its barriers)              TWAP, iceberg, ...)
                                              └─────────────┬─────────────┘
                                                            ▼
                                                      VenueRequest
                                                            │
                                                     [VENUE PORT GATE]
                                                            │
                                              ┌─────────────┼─────────────┐
                                              ▼             ▼             ▼
                                        CCXTAdapter   NativeAdapter  SimulatedVenue
```

`TradeIntent` expresses *what the strategy wants to be true* (a target exposure). The
`ExecutionEngine` and its executors decide *how to get there*. This separation — Hummingbot's
controller/executor split — is why the decision layer never needs an order API, and therefore
why it never has one.

---

## 2. Order state machine

An event-sourced order with an exhaustive, `Result`-returning transition function
(NautilusTrader's design).

```
                        INITIALIZED
                     ┌──────┴──────┬────────────┐
                  DENIED       EMULATED     SUBMITTED
                                  │          ┌───┴────┬─────────┐
                              RELEASED    ACCEPTED REJECTED  (in-flight
                                  │          │                timeout)
                              SUBMITTED      ├──► TRIGGERED
                                             ├──► PENDING_UPDATE ──┐
                                             ├──► PENDING_CANCEL ──┤
                                             ├──► PARTIALLY_FILLED─┤
                                             ├──► FILLED           │
                                             ├──► CANCELED  ◄──────┘
                                             └──► EXPIRED
```

Rules:

1. **The transition function is total over the states it accepts and returns an error
   otherwise.** `apply(status, event) -> Result<Status, InvalidTransition>`. An unexpected
   transition is a logged, alertable error — never a silent overwrite.
2. **The table encodes observed venue misbehaviour, not idealized behaviour.** Nautilus's table
   carries entries annotated "Real world possibility" — e.g. a `Submitted` event arriving while
   already `PendingUpdate`, or repeated `PendingUpdate` requests. Venues do this. A state machine
   that only models the happy path will reject reality.
3. **`EMULATED` / `RELEASED` model locally-held orders.** A stop we hold internally and release
   to the venue on a trigger — useful where a venue's native stop is unreliable, or where we do
   not want to expose intent.
4. **Every transition is an event**, appended to the event store, so order history is replayable
   and the state is derivable rather than stored.

### Re-lifting CCXT's coarse status

CCXT reports `open | closed | canceled` — three states against our fourteen. The adapter must
**re-lift** it, using `filled`, `remaining`, `lastTradeTimestamp`, `lastUpdateTimestamp`, our own
submission record, and venue-specific knowledge from `info`:

| CCXT | Our state | Discriminator |
|---|---|---|
| `open`, `filled == 0` | `ACCEPTED` | Venue acknowledged |
| `open`, `0 < filled < amount` | `PARTIALLY_FILLED` | Partial |
| `closed`, `filled == amount` | `FILLED` | Complete |
| `closed`, `filled < amount` | `CANCELED` | Cancelled after partial fill |
| `canceled`, `filled == 0` | `CANCELED` or `REJECTED` | Venue error code in `info` |
| absent from venue, we submitted | `REJECTED` after timeout | In-flight resolution (§6) |

The last row is the important one and cannot be derived from CCXT's status at all — it comes
from *our* record of having submitted, plus time. This is why the coarse status is consumed but
never adopted as the internal model.

---

## 3. Executors

One executor per trading construct, owning its full lifecycle and — critically — **its own
barriers on its own loop** (Hummingbot).

### PositionExecutor

```
control_task():
    if RUNNING:
        control_open_order()        # place / amend / cancel the entry
        control_barriers()
    elif SHUTTING_DOWN:
        control_shutdown()

control_barriers():
    if filled_qty >= min_order_size and filled_notional >= min_notional:
        control_stop_loss();     if status changed: return
        control_trailing_stop(); if status changed: return
        control_take_profit();   if status changed: return
    control_time_limit()
```

Four properties, each load-bearing:

1. **The barriers belong to the position, not the strategy.** If the strategy stalls, crashes,
   or is starved of data, the executor still enforces its stop. This is a fail-safe property.
2. **Priority order is explicit, with a status re-check between each.** Once a barrier fires and
   transitions the executor, no later barrier runs. Without the re-checks, two barriers can fire
   on the same tick and issue two exit orders.
3. **The `min_order_size` / `min_notional` guard.** A residual position below the venue minimum
   *cannot be exited*. Attempting it produces an infinite loop of rejected orders. The guard
   means barriers only engage on a position that can actually be acted upon; the residual is
   tracked as dust and reported.
4. **Bounded retries as a loop invariant.** `evaluate_max_retries()` runs after every control
   task; past the limit the executor terminates as `FAILED` rather than retrying forever.

Every closure carries a `CloseType`: `TAKE_PROFIT`, `STOP_LOSS`, `TRAILING_STOP`, `TIME_LIMIT`,
`EARLY_STOP`, `INSUFFICIENT_BALANCE`, `POSITION_HOLD`, `FAILED`. Exit attribution is free and
machine-readable, which makes "what actually closes our positions?" a query rather than a
research project.

**Barrier orders are risk-validated like any other order.** An executor's stop-loss exit passes
through the risk gate. In `HALTED` the gate permits reducing orders from executors specifically
so protection continues — a halted system that stops honouring stop-losses has made things
worse.

### Executor inventory

Ship two. Add more only with a written justification and a full barrier-invariant test suite —
Hummingbot has eight, and executor proliferation dilutes testing effort across constructs that
mostly are not used.

| Executor | Purpose | Phase |
|---|---|---|
| `PositionExecutor` | Single position with entry + barriers | P1 |
| `TWAPExecutor` | Time-sliced accumulation or distribution | P1 |
| `DCAExecutor` | Laddered entry | P3, if justified |
| `GridExecutor` | Grid market making | P3, if justified |

---

## 4. Execution algorithms

Where an executor owns a *position*, an execution algorithm owns *how one order reaches the
market*.

| Algorithm | Use | Key risk |
|---|---|---|
| `Immediate` | Market or aggressive limit | Slippage; the baseline against which others are measured |
| `PassiveLimit` | Rest at or inside the touch | Adverse selection; non-fill |
| `TWAP` | Slice evenly over a window | Signalling; window-length sensitivity |
| `Iceberg` | Show a fraction of true size | Detection by other participants |
| `PassiveThenAggressive` | Rest, then cross on a deadline | Complexity; deadline calibration |

Every algorithm reports a **realized execution profile**: participation rate, arrival-price
slippage, VWAP slippage, fill rate, time to completion, and maker/taker mix. This feeds back
into the execution cost model used by the backtest — which is how the simulator's assumptions
get corrected by reality rather than by opinion.

---

## 5. Venue port

Deliberately small (Lumibot's sizing), so a new venue is a day's work rather than a quarter's.

```
VenuePort
  # instruments
  load_instruments() -> list[Instrument]
  # data
  fetch_bars / fetch_trades / fetch_order_book / fetch_funding
  subscribe_bars / subscribe_trades / subscribe_book / subscribe_user_stream
  # execution
  submit_order(request) -> VenueAck | VenueError
  cancel_order(id) -> VenueAck | VenueError
  modify_order(id, changes) -> VenueAck | VenueError
  # state (reconciliation)
  fetch_open_orders() -> list[OrderReport]
  fetch_order_history(since) -> MassStatus
  fetch_fills(since) -> list[FillReport]
  fetch_positions() -> list[PositionReport]
  fetch_balances() -> AccountReport
  # metadata
  capabilities() -> VenueCapabilities
  server_time() -> Timestamp
```

Implementations: `CCXTAdapter` (breadth, default), `NativeAdapter` (depth, for venues that
eventually carry real size), `SimulatedVenue` (research and paper).

### VenueCapabilities

Two layers, because they answer different questions (Freqtrade's `_ft_has` over CCXT's `has`):

```
VenueCapabilities                       # frozen dataclass, per venue, reviewed as code
  # --- layer 1: does the method exist? (from CCXT `has`, four-valued) ---
  supports: Mapping[str, Support]       # SUPPORTED | UNSUPPORTED | UNKNOWN | EMULATED

  # --- layer 2: how does the venue actually behave? (our knowledge) ---
  ohlcv_partial_candle: bool            # is the last bar still forming?
  ohlcv_volume_currency: BASE | QUOTE   # wrong => every volume signal is corrupt
  ohlcv_has_history: bool
  trades_pagination: TIME | ID
  book_limit_range: tuple | None
  book_has_checksum: bool
  stop_orders_block_collateral: bool
  order_amounts_in_contracts: bool
  balance_includes_unrealized_pnl: bool
  market_buy_requires_price: bool
  max_orders_in_flight: int
  supports_atomic_amend: bool           # if False, "modify" is cancel+create — NOT atomic
  client_order_id_max_len: int
  client_order_id_charset: str
  ws_reliable: bool
  capability_overrides: Mapping[str, Support]   # where CCXT's `has` is wrong
```

`supports_atomic_amend` is the concrete consequence of CCXT's `'emulated'` value. Where amend is
emulated, an order *ceases to exist* between the cancel and the create, and the market can move
in that window. An execution algorithm that amends must know this, because the correct behaviour
differs: on an atomic-amend venue you amend freely; on an emulating venue you must decide whether
the gap is acceptable and size the risk accordingly.

`capability_overrides` exists because CCXT's `has` is sometimes wrong — Freqtrade carries the
same escape hatch (`exchange_has_overrides`) for the same reason. Venue knowledge belongs in a
reviewable, testable table rather than smeared through adapter code.

Every venue must pass a **conformance suite** against testnet before it is enabled: order
lifecycle, partial fills, cancellation, rejection handling, precision and limit enforcement,
book reconstruction with checksums, reconnect behaviour, and rate-limit response. A venue that
has not passed conformance cannot be enabled in `LIVE`.

---

## 6. Error handling and retries

CCXT's taxonomy, which is the distinction the entire retry policy hangs on:

```
DeterministicRefusal        (venue understood and refused — retry is pointless)
  ├── AuthenticationError, PermissionDenied, AccountSuspended
  ├── BadRequest, BadSymbol, ArgumentsRequired
  ├── InsufficientFunds
  ├── InvalidOrder → OrderNotFound, DuplicateOrderId, OrderImmediatelyFillable, ...
  ├── MarketClosed, ContractUnavailable, RestrictedLocation
  └── NotSupported

UnknownOutcome              (we do not know what happened — retry is DANGEROUS)
  ├── RequestTimeout
  ├── NetworkError, ExchangeNotAvailable, OnMaintenance
  ├── RateLimitExceeded, DDoSProtection
  ├── BadResponse, NullResponse
  └── InvalidNonce, ChecksumError
```

| Class | Policy |
|---|---|
| `DeterministicRefusal` | **Never retry.** Surface as a typed rejection, attribute to the intent, transition the order to `REJECTED`, record the venue's reason verbatim |
| `UnknownOutcome` on a **read** | Retry with jittered exponential backoff, bounded |
| `UnknownOutcome` on a **write** (submit / cancel / modify) | **Never blind-retry.** Mark the order in-flight and resolve by querying venue state |

The write rule is the one that matters. A blind retry on a timed-out submit is how you end up
with two positions where you wanted one. The existence of `DuplicateOrderId` as a named error
across many venues is the industry telling us how often this is gotten wrong.

### Idempotency

Every submission carries a **deterministic client order ID**, derived from
`(strategy_id, intent_id, attempt_seq)` and truncated to the venue's charset and length limit
from `VenueCapabilities`.

This makes a repeat submission idempotent at the venue: either the venue accepted the first one
(and rejects the duplicate ID, which tells us the first succeeded) or it did not (and accepts
this one). Combined with never blind-retrying, the double-submit failure mode is closed from
both directions.

### In-flight resolution

An order whose outcome is unknown is `in-flight`. The reconciliation loop resolves it
(NautilusTrader's table):

| State | Venue reports | Resolution |
|---|---|---|
| `SUBMITTED` | not found, after retry exhaustion | `REJECTED` (`INFLIGHT_TIMEOUT`) |
| `SUBMITTED` | found | Apply the reported state |
| `PENDING_UPDATE` | timeout | `CANCELED` via reconciliation |
| `PENDING_CANCEL` | timeout | `CANCELED` via reconciliation |

And the discipline that makes it trustworthy: *a missing open-order report does not by itself
prove a pending modify or cancel outcome.* Where the evidence is insufficient, the state stays
unresolved until another check can determine it. The system does not guess in order to look
decisive.

### Rate limiting

Client-side throttling before the request leaves (CCXT's `Throttler`): leaky bucket with
weighted per-endpoint cost, or a rolling window where the venue publishes one. Requests queue
rather than fire and fail.

Waiting for a token is cheap. Getting rate-limited is expensive, and on many venues it escalates
to a temporary ban — which is an outage. The rate limiter is a risk control that happens to live
in the networking layer.

---

## 7. Reconciliation

**The venue is the source of truth. Local state is a projection to be reconciled.**

### Startup

```
1. Restore cache snapshot; replay event tail to the high-watermark
2. Fetch venue mass status: order reports, fill reports, position reports
3. Deduplicate reports (log duplicates; they are informative)
4. Order reconciliation   — generate events moving cached orders to reported state
5. Fill reconciliation    — infer missing fills; verify prices and commissions within tolerance
6. Position reconciliation— compare net position per instrument
7. If positions differ    — generate reconciliation orders (tagged EXTERNAL/RECONCILIATION)
8. Only then              — enable trading
```

**Trading does not start until reconciliation completes.** A system that starts trading before
it knows its position is a system placing orders against a fictional portfolio.

### Evidence-gated economics

The invariant that separates honest reconciliation from fiction (NautilusTrader):

> Bounded or ambiguous history recovers the **order record** but does **not** claim to reconstruct
> historical average entry price or realized PnL.

If venue history starts after the fill that opened a position, we know the position exists and
its size; we do **not** know its true average entry, and we say so. The position is recorded with
its economics marked unproven rather than with a fabricated cost basis.

Where a synthetic reconciliation order is generated, prices follow a hierarchy:

1. Calculated reconciliation price (targets the correct resulting average) — preferred
2. Market mid
3. Current position average
4. `MARKET` order — only when no price information exists at all

`LIMIT` is used for 1–3 to preserve PnL accuracy; zero-quantity differences are skipped after
precision rounding.

### Deterministic synthetic IDs

Synthetic `trade_id` and `venue_order_id` are **pure functions of the logical event**. Replay
therefore deduplicates them across restarts, and reconciliation run twice produces one set of
events rather than two. This is the real answer to duplicate events: make synthetic identity
content-derived, and duplication becomes idempotence.

### Continuous reconciliation

After startup, running continuously:

| Check | Frequency | Purpose |
|---|---|---|
| In-flight timeout | seconds | Resolve unknown-outcome orders |
| Open order poll | tens of seconds | Catch missed WS events |
| Position poll | tens of seconds | Catch drift |
| Balance poll | tens of seconds | Catch fee/funding drift |
| Own-book audit | minutes | Compare our resting orders to the public book |

An `open_check_threshold_ms` window prevents false positives from in-flight races, and a
`startup_delay` after startup reconciliation lets the system stabilize before periodic checks
begin. A reconciliation loop that fires during a race will "discover" mismatches that are simply
requests in flight.

**Mismatch beyond tolerance → `HALTED`.** An unexplainable position is the strongest available
evidence that our model of reality is wrong, and continuing to trade on a wrong model is how a
bug becomes a loss.

---

## 8. Paper trading

`SimulatedVenue` implements the same `VenuePort` as a live adapter. The substitution is one
constructor argument (Freqtrade's dry-run at the port; Lumibot's `BacktestingBroker(Broker)`).

### What is simulated

| Aspect | Model |
|---|---|
| **Fills** | Walk the **real live L2 book**, accumulating depth until the size is consumed; return the volume-weighted price, clamped to a worst-rate bound |
| **Limit eligibility** | Cross-check against the real best bid/ask; `prob_fill_on_limit` for touched-but-not-crossed |
| **Partial fills** | Depth-limited (real book) or volume-capped (bar data, Backtrader's `BarPointPerc`) |
| **Liquidity consumption** | **On by default.** Consumed depth is tracked per level until fresh data arrives |
| **Fees** | Maker/taker per venue, per instrument, from real venue metadata |
| **Funding** | Applied at real funding times using real published rates |
| **Latency** | Configurable submit/ack/fill distributions, seeded |
| **Rejections** | Configurable probability plus deterministic rules (precision, limits, insufficient funds) |
| **Outages** | Injectable, seeded |

`liquidity_consumption` defaulting **on** is a deliberate correction of the most common
backtesting lie. With it off, the same displayed size can fill an unlimited number of simulated
orders — NautilusTrader documents exactly this hazard. A simulator that lets you buy the same
100 BTC ten times is not a simulator.

### Paper vs research

| | `RESEARCH` | `PAPER` |
|---|---|---|
| Market data | Historical catalog | Live stream |
| Clock | `TestClock`, data-driven | `LiveClock` |
| Book for fills | Reconstructed from history | Real, live |
| Latency | Modeled distribution | Real network latency to the venue, plus modeled venue-side latency |
| Purpose | Search and validation | Forward validation; the promotion gate |

`PAPER` is the gate to `LIVE` because it exercises everything except the venue's matching engine
and real counterparty behaviour: real data timing, real gaps, real reconnects, real rate limits,
real clock drift, real latency. Most of what breaks in live is in that list.

---

## 9. Live trading

Additional controls beyond `PAPER`, layered as independent redundancies:

1. **Explicit human authorization** per strategy, recorded with authorizer and timestamp
2. **`live_notional_cap`** — a hard ceiling independent of every other limit, deliberately
   redundant with them
3. **Capped rollout** — a strategy enters `LIVE` at a fraction of its target size and increases
   on a schedule with review gates
4. **Enhanced reconciliation cadence**
5. **Alerting on every state transition**, not just failures
6. **A tested kill switch** — exercised on a schedule, because an untested kill switch is not one
7. **Divergence monitoring** — live fills, slippage, and fill rates compared against the paper
   distribution for the same period. Divergence beyond tolerance triggers review, because it
   means the simulator's assumptions are wrong and every backtest built on them is suspect

Item 7 is the feedback loop that keeps the research plane honest over time. Without it, the
simulator's assumptions never get corrected and the gap between backtest and reality widens
silently.

---

## 10. Portfolio management

`Portfolio` is **derived state**, computed from order, fill, funding, and account events. It is
never written directly.

Tracked per instrument: quantity, average entry, unrealized PnL, realized PnL, accrued funding,
cumulative fees, mark price with its timestamp. Aggregated: gross and net exposure, exposure by
venue and by correlation cluster, margin usage, maintenance margin ratio, total equity, peak
equity, current drawdown.

Because it is derived, it is **verifiable**: recompute from the event store and compare against
the live projection. Any divergence is a bug, and the comparison runs continuously rather than
only after an incident.

**Position economics for crypto perpetuals** (Backtrader's stock-like vs futures-like
distinction, which maps directly):

- Cash outlay is **margin**, not notional
- PnL is `size × Δprice × contract_size` (linear) or `size × contract_size × (1/entry − 1/exit)`
  (inverse)
- **Funding is a recurring cash flow**, accrued at each funding time — not a fee at close.
  Modelling funding as a closing cost misstates both the timing and the sign of the cash flow,
  and for a position held across many funding intervals it misstates the magnitude badly
- Liquidation price is tracked and monitored as a risk input, not merely displayed

Multi-strategy attribution: every fill carries its originating `strategy_id` and `intent_id`, so
portfolio state is decomposable by strategy even where the venue nets positions at the account
level. Where a venue reports account-level net positions and several strategies share an
instrument, the split is maintained internally and the ambiguity is logged — NautilusTrader warns
on exactly this case, and it is worth warning about because the netting is invisible at the venue.
