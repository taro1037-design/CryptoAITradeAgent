"""Sentiment providers.

The scorer version is part of every score's identity. Re-scoring a corpus produces
a **new feature version**, never a rewrite — otherwise a backtest run today against
a corpus re-scored last week is irreproducible and nobody notices
(DATA_ARCHITECTURE.md sec. 5.4).

Deduplication across syndicated sources matters too: one wire story republished by
forty outlets reads as forty independent signals, which is precisely backwards.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.domain.identifiers import InstrumentId
from core.domain.primitives import UnixNanos
from data.market.interfaces import NewsItem, NewsProvider, SentimentProvider, SentimentScore

__all__ = ["LexiconSentimentProvider", "NullSentimentProvider"]

# A deliberately small, transparent lexicon. It is not a good sentiment model and
# does not claim to be — it exists so the pipeline has a deterministic, inspectable
# scorer with no external dependency. A real deployment substitutes a proper model
# behind the same port and bumps the version.
_POSITIVE = frozenset(
    {
        "surge", "surges", "rally", "rallies", "gain", "gains", "up", "bullish",
        "adoption", "approval", "approved", "partnership", "upgrade", "record",
        "inflow", "inflows", "breakout",
    }
)
_NEGATIVE = frozenset(
    {
        "crash", "crashes", "plunge", "plunges", "loss", "losses", "down", "bearish",
        "hack", "hacked", "exploit", "ban", "banned", "lawsuit", "outflow", "outflows",
        "liquidation", "liquidations", "delisting", "bankruptcy", "fraud",
    }
)
_NEGATORS = frozenset({"no", "not", "never", "without", "denies", "denied"})

SCORER_VERSION = "lexicon-v1"


class NullSentimentProvider(SentimentProvider):
    """No sentiment. The default."""

    async def fetch_sentiment(
        self, instrument_ids: Sequence[InstrumentId], *, as_of: UnixNanos
    ) -> Sequence[SentimentScore]:
        return ()


def score_text(text: str) -> float:
    """Score text in [-1, 1] by lexicon match, with simple negation handling.

    Negation handling is crude but present, because "not bullish" scoring positive
    is the kind of error that makes a sentiment feature actively misleading rather
    than merely weak.
    """
    tokens = [t.strip(".,!?;:()[]\"'").lower() for t in text.split()]
    if not tokens:
        return 0.0
    total = 0
    for index, token in enumerate(tokens):
        polarity = 1 if token in _POSITIVE else (-1 if token in _NEGATIVE else 0)
        if polarity == 0:
            continue
        window = tokens[max(0, index - 3) : index]
        if any(w in _NEGATORS for w in window):
            polarity = -polarity
        total += polarity
    if total == 0:
        return 0.0
    # Bounded by matched-token count, so a long article cannot dominate purely by
    # length. Saturates at +/-1.
    matched = len([t for t in tokens if t in _POSITIVE or t in _NEGATIVE])
    return max(-1.0, min(1.0, total / max(1, matched)))


class LexiconSentimentProvider(SentimentProvider):
    """Deterministic sentiment over a news provider's corpus."""

    def __init__(
        self,
        news_provider: NewsProvider,
        *,
        scorer_version: str = SCORER_VERSION,
        window_ns: int = 24 * 3600 * 1_000_000_000,
    ) -> None:
        self._news = news_provider
        self._scorer_version = scorer_version
        self._window_ns = window_ns

    @property
    def scorer_version(self) -> str:
        return self._scorer_version

    @staticmethod
    def _dedupe(items: Sequence[NewsItem]) -> list[NewsItem]:
        """Collapse syndicated republications by normalised headline."""
        seen: set[str] = set()
        out: list[NewsItem] = []
        for item in items:
            key = " ".join(item.headline.lower().split())
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out

    async def fetch_sentiment(
        self, instrument_ids: Sequence[InstrumentId], *, as_of: UnixNanos
    ) -> Sequence[SentimentScore]:
        cutoff = UnixNanos(max(0, int(as_of) - self._window_ns))
        items = await self._news.fetch_news(instrument_ids, since=cutoff, limit=500)
        # The point-in-time gate: nothing that was not yet available at as_of.
        visible = self._dedupe([i for i in items if int(i.ts_available) <= int(as_of)])

        out: list[SentimentScore] = []
        for instrument_id in instrument_ids:
            relevant = [i for i in visible if instrument_id in i.instrument_ids]
            if not relevant:
                continue
            scores = [score_text(f"{i.headline} {i.body}") for i in relevant]
            latest = max(int(i.ts_available) for i in relevant)
            out.append(
                SentimentScore(
                    instrument_id=instrument_id,
                    score=sum(scores) / len(scores),
                    ts_event=UnixNanos(latest),
                    ts_available=UnixNanos(latest),
                    scorer_version=self._scorer_version,
                    sample_size=len(relevant),
                )
            )
        return tuple(out)
