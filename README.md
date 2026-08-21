# CryptoAITradeAgent

Design and research repository for an exchange-agnostic autonomous crypto trading
**research → paper-trading → live-trading** platform.

**Current phase: architecture audit and design.** No production trading code is present.

> **No profitability claim is made anywhere in this repository.** The architecture is optimized
> for robustness, explainability, and risk-adjusted behaviour under adverse conditions — not for
> backtest return.

## Documents

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Master design: containment model, environment contexts, component map, data flow, domain types, failure model, and the **Recommended Final Architecture** |
| [`docs/REPOSITORY_RESEARCH.md`](docs/REPOSITORY_RESEARCH.md) | Source-level findings from nine reference systems, with file citations |
| [`docs/REPO_MATRIX.md`](docs/REPO_MATRIX.md) | Per-repo decision matrix: best feature · borrow · avoid · risk · complexity · priority |
| [`docs/ENGINEERING_DECISIONS.md`](docs/ENGINEERING_DECISIONS.md) | 22 ADRs with rationale, rejected alternatives, and consequences |
| [`docs/DATA_ARCHITECTURE.md`](docs/DATA_ARCHITECTURE.md) | Ingestion, bitemporal storage, market state, features, bias prevention |
| [`docs/AI_ARCHITECTURE.md`](docs/AI_ARCHITECTURE.md) | Multi-agent research, ML lifecycle, memory, containment, continuous learning |
| [`docs/RISK_ARCHITECTURE.md`](docs/RISK_ARCHITECTURE.md) | Risk engine, position sizing, protections, kill switch, regime override |
| [`docs/EXECUTION_ARCHITECTURE.md`](docs/EXECUTION_ARCHITECTURE.md) | Order lifecycle, executors, venue port, reconciliation, paper and live |
| [`docs/TESTING_STRATEGY.md`](docs/TESTING_STRATEGY.md) | Assurance tiers, bias audits, walk-forward, robustness, determinism |

## Systems audited

[TradingAgents](https://github.com/taro1037-design/TradingAgents) ·
[freqtrade](https://github.com/taro1037-design/freqtrade) ·
[hummingbot](https://github.com/taro1037-design/hummingbot) ·
[nautilus_trader](https://github.com/taro1037-design/nautilus_trader) ·
[ccxt](https://github.com/taro1037-design/ccxt) ·
[vectorbt](https://github.com/taro1037-design/vectorbt) ·
[FinRL](https://github.com/taro1037-design/FinRL) ·
[backtrader](https://github.com/taro1037-design/backtrader) ·
[lumibot](https://github.com/taro1037-design/lumibot)

No source code is vendored from any of these projects — their licences differ materially, and
copied code carries its original assumptions with it. See ADR-021.

## Core design principles

1. Deterministic execution — same inputs, same seed, same outputs
2. AI proposes; deterministic systems validate and execute
3. No LLM can bypass a risk control — enforced by the type system and the message topology
4. Every order passes risk validation — a mandatory hop, not a function call
5. Every trade is explainable; every decision is logged
6. The venue is the source of truth; local state is a projection to be reconciled
7. Removing the entire AI plane must leave a functioning, safe system
