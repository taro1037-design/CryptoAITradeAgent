"""Fetch real OHLCV history into the data catalog.

Source: Hyperliquid's public ``candleSnapshot`` endpoint, which serves all three
instruments we care about — including HYPE, which the major CEX APIs reachable
from here do not list.

Paged, because the endpoint caps a response at 5000 candles. Pages overlap by one
bar on purpose: the catalog now rejects a bar that contradicts one it already
holds (V-02), so an overlap is a free consistency check on the feed rather than
something to avoid.

Run: ``PYTHONPATH=. python scripts/fetch_market_data.py --days 365``
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from decimal import Decimal
from pathlib import Path

from core.domain.identifiers import InstrumentId
from core.domain.market import Candle
from core.domain.primitives import Price, Quantity, UnixNanos
from data.storage.catalog import DataCatalog

API = "https://api.hyperliquid.xyz/info"
VENUE = "hyperliquid"
MS = 1_000_000  # ns per ms
PAGE_LIMIT = 5000


def _post(payload: dict) -> list[dict]:
    request = urllib.request.Request(
        API,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode())


def fetch(coin: str, *, interval: str, start_ms: int, end_ms: int) -> list[dict]:
    """Page backwards-compatibly through the window, oldest first."""
    out: list[dict] = []
    cursor = start_ms
    seen: set[int] = set()
    while cursor < end_ms:
        rows = _post(
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms,
                },
            }
        )
        if not rows:
            break
        fresh = [r for r in rows if r["t"] not in seen]
        if not fresh:
            break
        for row in fresh:
            seen.add(row["t"])
        out.extend(fresh)
        last = max(r["t"] for r in rows)
        if len(rows) < PAGE_LIMIT:
            break
        cursor = last + 1
        time.sleep(0.25)  # be a polite client
    return sorted(out, key=lambda r: r["t"])


def to_candles(coin: str, rows: list[dict], interval: str) -> list[Candle]:
    """Convert to domain candles, dropping the still-forming final bar.

    Price precision is derived per instrument from the data itself: HYPE trades
    near 60 and XRP near 1.4, so one hardcoded precision would silently round one
    of them into nonsense.
    """
    instrument_id = InstrumentId.of(f"{coin}/USD", VENUE)
    decimals = max(
        (len(str(row["c"]).split(".")[-1]) if "." in str(row["c"]) else 0) for row in rows
    )
    precision = min(max(decimals, 2), 8)
    now_ms = int(time.time() * 1000)

    candles: list[Candle] = []
    for row in rows:
        close_ms = int(row["T"]) + 1
        if close_ms > now_ms:
            continue  # a bar that has not closed is not a fact yet
        candles.append(
            Candle(
                instrument_id=instrument_id,
                timeframe=interval,
                ts_event=UnixNanos(int(row["t"]) * MS),
                ts_init=UnixNanos(close_ms * MS),
                ts_close=UnixNanos(close_ms * MS),
                open=Price(Decimal(str(row["o"])), precision),
                high=Price(Decimal(str(row["h"])), precision),
                low=Price(Decimal(str(row["l"])), precision),
                close=Price(Decimal(str(row["c"])), precision),
                volume=Quantity(Decimal(str(row["v"])), 4),
                is_closed=True,
            )
        )
    return candles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coins", default="BTC,HYPE,XRP")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--out", default="storage/market")
    args = parser.parse_args()

    end_ms = int(time.time() * 1000)
    start_ms = end_ms - args.days * 24 * 3600 * 1000
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    catalog = DataCatalog(out)

    for coin in args.coins.split(","):
        coin = coin.strip()
        rows = fetch(coin, interval=args.interval, start_ms=start_ms, end_ms=end_ms)
        candles = to_candles(coin, rows, args.interval)
        written = catalog.write_candles(candles)
        instrument_id = InstrumentId.of(f"{coin}/USD", VENUE)
        report = catalog.quality_report(
            instrument_id, args.interval, expected_interval_ns=3600 * 1_000_000_000
        )
        span = catalog.available_range(instrument_id, args.interval)
        print(
            f"{coin:<5} {written:>6} bars  "
            f"{span[0].to_iso()[:10]} -> {span[1].to_iso()[:10]}  "
            f"completeness {report.completeness:.4f}  "
            f"gaps {report.gap_count}  dupes {report.duplicate_count}  "
            f"conflicts {report.conflict_count}"
        )
        (out / f"{coin}_{args.interval}.json").write_text(
            json.dumps(rows), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
