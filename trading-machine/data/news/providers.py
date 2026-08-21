"""News providers.

Publication time and ingestion time are kept distinct throughout. Conflating them
is a lookahead: an item ingested now may have been published hours ago, and one
published now may not reach us for minutes. ``ts_available`` is the later of the
two, and it is what point-in-time gating uses.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.domain.identifiers import InstrumentId, derive_id
from core.domain.primitives import UnixNanos
from data.market.interfaces import NewsItem, NewsProvider

__all__ = ["InMemoryNewsProvider", "NullNewsProvider"]


class NullNewsProvider(NewsProvider):
    """No news. The default, so the system runs without any external feed."""

    async def fetch_news(
        self,
        instrument_ids: Sequence[InstrumentId],
        *,
        since: UnixNanos | None = None,
        limit: int = 50,
    ) -> Sequence[NewsItem]:
        return ()


class InMemoryNewsProvider(NewsProvider):
    """A seeded corpus, for research and tests.

    Items are returned only when ``ts_available <= as_of``, which is the same gate
    a live provider is held to.
    """

    def __init__(self, items: Sequence[NewsItem] = ()) -> None:
        self._items: list[NewsItem] = sorted(items, key=lambda i: int(i.ts_available))

    def add(self, item: NewsItem) -> None:
        self._items.append(item)
        self._items.sort(key=lambda i: int(i.ts_available))

    def add_headline(
        self,
        *,
        headline: str,
        ts_published: UnixNanos,
        instrument_ids: Sequence[InstrumentId] = (),
        source: str = "test",
        ingestion_lag_ns: int = 0,
        body: str = "",
    ) -> NewsItem:
        item = NewsItem(
            item_id=derive_id("news", headline, int(ts_published), source),
            headline=headline,
            body=body,
            ts_published=ts_published,
            ts_ingested=UnixNanos(int(ts_published) + ingestion_lag_ns),
            source=source,
            instrument_ids=tuple(instrument_ids),
        )
        self.add(item)
        return item

    async def fetch_news(
        self,
        instrument_ids: Sequence[InstrumentId],
        *,
        since: UnixNanos | None = None,
        limit: int = 50,
    ) -> Sequence[NewsItem]:
        wanted = set(instrument_ids)
        out = [
            item
            for item in self._items
            if (not wanted or wanted & set(item.instrument_ids))
            and (since is None or int(item.ts_available) >= int(since))
        ]
        return tuple(out[-limit:])

    def as_of(
        self, instrument_ids: Sequence[InstrumentId], as_of: UnixNanos, *, limit: int = 20
    ) -> tuple[NewsItem, ...]:
        """Point-in-time view: what was knowable at ``as_of``, and nothing later."""
        wanted = set(instrument_ids)
        out = [
            item
            for item in self._items
            if int(item.ts_available) <= int(as_of)
            and (not wanted or wanted & set(item.instrument_ids))
        ]
        return tuple(out[-limit:])
