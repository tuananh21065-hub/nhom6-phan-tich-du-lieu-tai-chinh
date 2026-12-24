from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
import hashlib
from html import unescape
from itertools import zip_longest
import logging
import math
import os
import re
from threading import Lock
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

import feedparser
import httpx

from backend.config import GOOGLE_NEWS_RSS
from backend.providers.news import NewsItem, _canonical_url, _normalize_title, _parse_datetime, deduplicate
from backend.providers.transformers_local import TransformersLocalFinBERT


STOCKS = {
    "AAPL": "Apple",
    "NVDA": "Nvidia",
    "TSLA": "Tesla",
    "MSFT": "Microsoft",
    "AMZN": "Amazon",
}
CRYPTO = {
    "BTC/USD": "Bitcoin",
    "ETH/USD": "Ethereum",
    "SOL/USD": "Solana",
    "XRP/USD": "XRP",
    "DOGE/USD": "Dogecoin",
}
GLOBAL_TOPICS = {
    "economy": "Kinh tế vĩ mô",
    "monetary_policy": "Lãi suất và chính sách tiền tệ",
    "markets": "Thị trường chứng khoán",
    "crypto": "Thị trường crypto",
    "geopolitics": "Địa chính trị và thương mại",
}
GLOBAL_QUERIES = {
    "economy": '"global economy" OR "global inflation"',
    "monetary_policy": '"interest rates" ("Federal Reserve" OR "central bank")',
    "markets": '"global stock markets" OR "Wall Street"',
    "crypto": '"crypto market" OR "cryptocurrency regulation"',
    "geopolitics": '"global trade" OR "trade tariffs"',
}

ALPACA_DATA = "https://data.alpaca.markets"
GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_TIMEOUT = httpx.Timeout(18, connect=18)
GDELT_REQUEST_INTERVAL = 5.25
NEWS_LOOKBACK_DAYS = 7
NEWS_PER_FEED = 3
ASSET_NEWS_LIMIT = 20
SOURCE_TIMEOUT = httpx.Timeout(10, connect=5)
RSS_LIMIT = 5
log = logging.getLogger(__name__)
_gdelt_request_lock = Lock()
_gdelt_next_request_at = 0.0

Publish = Callable[[str, dict[str, Any]], None]
ReportStatus = Callable[[str, str, str], None]
CachedScore = Callable[[str], dict[str, float] | None]


class AssetNewsSourceError(RuntimeError):
    """The on-demand feed could not be fetched or parsed."""


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _timestamp(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    parsed = _parse_datetime(value)
    return _utc(datetime.fromisoformat(parsed)) if parsed else None


def _alpaca_headers() -> dict[str, str]:
    key = (os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY") or "").strip()
    secret = (os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_API_SECRET") or "").strip()
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret} if key and secret else {}


def _error_type(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


async def _bars(client: httpx.AsyncClient, endpoint: str, params: dict[str, str], headers: dict[str, str]) -> dict:
    response = await client.get(f"{ALPACA_DATA}{endpoint}", params=params, headers=headers)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("bars"), dict):
        raise ValueError("Alpaca trả về dữ liệu bar sai định dạng")
    return payload["bars"]


async def _clock(client: httpx.AsyncClient, headers: dict[str, str]) -> bool | None:
    base = os.getenv("APCA_API_BASE_URL", "https://paper-api.alpaca.markets").strip().rstrip("/")
    if base not in {"https://paper-api.alpaca.markets", "https://api.alpaca.markets"}:
        log.warning("Bỏ qua Market Clock do APCA_API_BASE_URL không hợp lệ")
        return None
    try:
        response = await client.get(f"{base}/v2/clock", headers=headers)
        response.raise_for_status()
        payload = response.json()
        status = payload.get("is_open") if isinstance(payload, dict) else None
        return status if isinstance(status, bool) else None
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("Alpaca Market Clock: %s", _error_type(exc))
        return None


def _number(value: object) -> float | None:
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    return float(value)


def _bar_event(
    symbol: str, bar: object, asset_type: str, market_open: bool | None, collected_at: str
) -> dict | None:
    if not isinstance(bar, dict):
        return None
    bar_at = _timestamp(bar.get("t"))
    prices = {
        "open": _number(bar.get("o")),
        "high": _number(bar.get("h")),
        "low": _number(bar.get("l")),
        "close": _number(bar.get("c")),
    }
    if not bar_at or any(price is None for price in prices.values()):
        return None
    return {
        "symbol": symbol,
        "asset_type": asset_type,
        "bar_at": bar_at,
        "collected_at": collected_at,
        **prices,
        "volume": _number(bar.get("v")),
        "source": "Alpaca IEX" if asset_type == "stock" else "Alpaca Crypto US",
        "market_open": market_open,
    }


async def _backfill_bars(
    client: httpx.AsyncClient,
    endpoint: str,
    symbols: dict[str, str],
    headers: dict[str, str],
    asset_type: str,
) -> list[dict]:
    stock = asset_type == "stock"
    now = datetime.now(UTC)
    lookback = timedelta(days=7) if stock else timedelta(hours=1)
    common = {"timeframe": "1Min", "sort": "desc", "start": _utc(now - lookback)}

    async def fetch(params: dict[str, str]) -> tuple[dict, str]:
        try:
            bars = await _bars(client, endpoint, {**common, **params}, headers)
            return bars, _utc(datetime.now(UTC))
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("Lịch sử Alpaca cho %s: %s", params["symbols"], _error_type(exc))
            return {}, _utc(datetime.now(UTC))

    if stock:
        responses = await asyncio.gather(*(
            fetch({"symbols": symbol, "limit": "60", "feed": "iex"}) for symbol in symbols
        ))
    else:
        responses = [await fetch({"symbols": ",".join(symbols), "limit": "350"})]

    events = []
    for bars, collected_at in responses:
        for symbol, rows in bars.items():
            if symbol not in symbols or not isinstance(rows, list):
                continue
            for row in rows:
                if event := _bar_event(symbol, row, asset_type, None, collected_at):
                    events.append(event)
    return sorted(events, key=lambda event: event["bar_at"])


async def _market_group(
    client: httpx.AsyncClient, asset_type: str, publish: Publish, report_status: ReportStatus, backfill: bool
) -> None:
    stock = asset_type == "stock"
    name = "stocks" if stock else "crypto"
    symbols = STOCKS if stock else CRYPTO
    headers = _alpaca_headers() if stock else {}
    if stock and not headers:
        report_status(name, "unconfigured", "Thiếu API key Alpaca cho cổ phiếu.")
        return

    params = {"symbols": ",".join(symbols)}
    if stock:
        params["feed"] = "iex"
    endpoint = "/v2/stocks" if stock else "/v1beta3/crypto/us"
    latest_endpoint = "/v2/stocks/bars/latest" if stock else "/v1beta3/crypto/us/latest/bars"

    try:
        bars = await _bars(client, latest_endpoint, params, headers)
        collected_at = _utc(datetime.now(UTC))
    except (httpx.HTTPError, ValueError) as exc:
        report_status(name, "error", f"Alpaca: {_error_type(exc)}.")
        return

    latest = []
    for symbol in symbols:
        if event := _bar_event(symbol, bars.get(symbol), asset_type, None, collected_at):
            latest.append(event)
    if backfill:
        latest_stamps = {event["symbol"]: event["bar_at"] for event in latest}
        for event in await _backfill_bars(client, f"{endpoint}/bars", symbols, headers, asset_type):
            newest = latest_stamps.get(event["symbol"])
            if not newest or event["bar_at"] < newest:
                publish("market.raw", event)

    market_open = await _clock(client, headers) if stock else None
    for event in latest:
        event["market_open"] = market_open
        publish("market.raw", event)

    valid = len(latest)
    detail = f"Alpaca trả bar mới nhất cho {valid}/{len(symbols)} mã."
    if stock:
        session = {True: "đang mở", False: "đã đóng", None: "chưa xác định"}[market_open]
        detail = f"{detail} Phiên chính Mỹ {session}."
    report_status(name, "ok" if valid else "error", detail)


async def collect_market(publish: Publish, report_status: ReportStatus, *, backfill: bool = False) -> None:
    async with httpx.AsyncClient(timeout=SOURCE_TIMEOUT) as client:
        await asyncio.gather(
            _market_group(client, "stock", publish, report_status, backfill),
            _market_group(client, "crypto", publish, report_status, backfill),
        )


def _news_query(symbol: str, name: str) -> str:
    if symbol in STOCKS:
        return f'("{symbol}" OR "{name}") stock'
    return f'"{name}" crypto'


def _matches_asset(title: str, symbol: str) -> bool:
    name = (STOCKS | CRYPTO)[symbol]
    aliases = (symbol, name) if symbol in STOCKS else (name,)
    return any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", title, re.IGNORECASE) for alias in aliases)


def _rss_items(content: bytes, scope: str, key: str, *, days=NEWS_LOOKBACK_DAYS, limit=NEWS_PER_FEED) -> list[NewsItem]:
    feed = feedparser.parse(content)
    if not feed.entries and (feed.bozo or not feed.version):
        raise ValueError("Phản hồi Google News không phải RSS hợp lệ")
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=days)
    items = []
    for row in feed.entries:
        publisher = unescape(str(row.get("source", {}).get("title", "Google News RSS"))).strip()
        title = unescape(str(row.get("title", ""))).strip().removesuffix(f" - {publisher}")
        url = row.get("link")
        if not title or not url or (scope == "asset" and not _matches_asset(title, key)):
            continue
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username is not None:
            continue
        stamp = _parse_datetime(row.get("published"), row.get("published_parsed"))
        if not stamp:
            continue
        published = datetime.fromisoformat(stamp)
        if cutoff <= published <= now:
            items.append(NewsItem(title, url, _utc(published), publisher, scope, key))
    return deduplicate(sorted(items, key=lambda item: item.published_at or "", reverse=True))[:limit]


async def _fetch_rss_news(client: httpx.AsyncClient, query: str, scope: str, key: str, days: int) -> list[NewsItem]:
    response = await client.get(
        GOOGLE_NEWS_RSS,
        params={"q": f"{query} when:{days}d", "hl": "en-US", "gl": "US", "ceid": "US:en"},
    )
    response.raise_for_status()
    return _rss_items(response.content, scope, key, days=days, limit=None)


async def _local_rss_asset_news(symbol: str, name: str, days: int) -> tuple[list[NewsItem], str]:
    async with httpx.AsyncClient(timeout=SOURCE_TIMEOUT, follow_redirects=True) as client:
        items = await _fetch_rss_news(client, _news_query(symbol, name), "asset", symbol, days)
    return items, _utc(datetime.now(UTC))


def _article_id(item: NewsItem) -> str:
    canonical = _canonical_url(item.url)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _news_event(
    article_id: str, item: NewsItem, collected_at: str, score: dict[str, float], model_id: str
) -> dict[str, Any]:
    return {
        "article_id": article_id,
        "scope": item.kind,
        "scope_key": item.symbol,
        "title": item.title,
        "url": item.url,
        "publisher": item.source,
        "published_at": item.published_at,
        "collected_at": collected_at,
        "positive": score["positive"],
        "negative": score["negative"],
        "neutral": score["neutral"],
        "model": model_id,
    }


async def _gdelt_asset_news(symbol: str, name: str, days: int) -> tuple[list[NewsItem], str]:
    if symbol in STOCKS:
        phrases = (f"{name} stock", f"{name} shares")
    else:
        phrases = (f"{name} price", f"{name} market")
    query = f'("{phrases[0]}" OR "{phrases[1]}") sourcelang:english'
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "timespan": f"{days}d",
        "maxrecords": 250,
    }

    # The public DOC endpoint asks for at least five seconds between requests.
    global _gdelt_next_request_at
    with _gdelt_request_lock:
        now = monotonic()
        earliest = max(now, _gdelt_next_request_at)
        _gdelt_next_request_at = earliest + GDELT_REQUEST_INTERVAL
    if earliest > now:
        await asyncio.sleep(earliest - now)

    async with httpx.AsyncClient(timeout=GDELT_TIMEOUT) as client:
        response = await client.get(GDELT_DOC, params=params)
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Phản hồi GDELT sai định dạng.")
    entries = payload.get("articles", [] if not payload else None)
    if not isinstance(entries, list):
        raise ValueError("Phản hồi GDELT thiếu danh sách tin.")

    now = datetime.now(UTC)
    collected_at = _utc(now)
    cutoff = _utc(now - timedelta(days=days))
    items = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        title, url = entry.get("title"), entry.get("url")
        if not isinstance(title, str) or not isinstance(url, str):
            continue
        title, url = unescape(title).strip(), url.strip()
        if not title or not _matches_asset(title, symbol):
            continue
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username is not None:
            continue
        seen_at = _timestamp(entry.get("seendate"))
        if seen_at and cutoff <= seen_at <= collected_at:
            source = parsed.hostname.removeprefix("www.")
            items.append(NewsItem(title, url, seen_at, source, "asset", symbol))
    return deduplicate(sorted(items, key=lambda item: item.published_at or "", reverse=True)), collected_at


def _select_headlines(items: list[NewsItem], days: int) -> list[NewsItem]:
    buckets: dict[str, list[NewsItem]] = {}
    seen_titles = set()
    for item in items:
        title = _normalize_title(item.title)
        if title in seen_titles:
            continue
        seen_titles.add(title)
        day = (item.published_at or "")[:10] if days > 1 else ""
        buckets.setdefault(day, []).append(item)

    selected = []
    for batch in zip_longest(*buckets.values()):
        for item in batch:
            if item is not None:
                selected.append(item)
            if len(selected) == ASSET_NEWS_LIMIT:
                return sorted(selected, key=lambda row: row.published_at or "", reverse=True)
    return sorted(selected, key=lambda row: row.published_at or "", reverse=True)


async def analyze_asset_news(
    symbol: str, days: int, model: TransformersLocalFinBERT, *, local_feed: bool = False,
) -> list[dict[str, Any]]:
    """Fetch and score distinct asset headlines from the chosen recent period."""
    assets = STOCKS | CRYPTO
    if symbol not in assets or days not in {1, 3, 7}:
        raise ValueError("Chọn một mã tài sản và khoảng thời gian 1, 3 hoặc 7 ngày.")

    fetch = _local_rss_asset_news if local_feed else _gdelt_asset_news
    provider = "Google News RSS" if local_feed else "GDELT"
    try:
        items, collected_at = await fetch(symbol, assets[symbol], days)
    except (httpx.HTTPError, ValueError) as error:
        log.warning("%s asset/%s: %s", provider, symbol, _error_type(error))
        raise AssetNewsSourceError(f"Tạm thời chưa lấy được tin từ {provider}.") from error

    return await _score_headlines(items, days, model, collected_at, provider, local_feed=local_feed)


async def analyze_global_news(topic: str | None, days: int, model: TransformersLocalFinBERT) -> list[dict[str, Any]]:
    if (topic is not None and topic not in GLOBAL_QUERIES) or days not in {1, 3, 7}:
        raise ValueError("Chọn chủ đề và khoảng thời gian 1, 3 hoặc 7 ngày.")
    queries = GLOBAL_QUERIES if topic is None else {topic: GLOBAL_QUERIES[topic]}
    try:
        async with httpx.AsyncClient(timeout=SOURCE_TIMEOUT, follow_redirects=True) as client:
            batches = await asyncio.gather(*(
                _fetch_rss_news(client, query, "global", key, days) for key, query in queries.items()
            ))
    except (httpx.HTTPError, ValueError) as error:
        log.warning("Google News RSS global/%s: %s", topic or "all", _error_type(error))
        raise AssetNewsSourceError("Tạm thời chưa lấy được tin toàn cầu.") from error
    ordered = sorted((item for batch in batches for item in batch), key=lambda item: item.published_at or "", reverse=True)
    return await _score_headlines(deduplicate(ordered), days, model, _utc(datetime.now(UTC)), "Google News RSS", local_feed=True)


async def _score_headlines(items, days, model, collected_at, provider, *, local_feed):
    selected = _select_headlines(items, days)
    if not selected:
        return []

    scores = await model.classify_many([item.title for item in selected])
    results = []
    for item, score in zip(selected, scores, strict=True):
        row = _news_event(_article_id(item), item, collected_at, score, model.model_id)
        positive, negative, neutral = score["positive"], score["negative"], score["neutral"]
        label = "neutral"
        if positive > max(negative, neutral):
            label = "positive"
        elif negative > max(positive, neutral):
            label = "negative"
        results.append({
            **row,
            "sentiment_score": positive - negative,
            "label": label,
            "date_basis": "published" if local_feed else "indexed",
            "news_source": provider,
        })
    return results


async def collect_news(
    model: TransformersLocalFinBERT,
    publish: Publish,
    report_status: ReportStatus,
    already_scored: CachedScore,
) -> None:
    assets = {key: _news_query(key, name) for key, name in (STOCKS | CRYPTO).items()}
    feeds = {"asset": assets, "global": GLOBAL_QUERIES}

    async with httpx.AsyncClient(timeout=SOURCE_TIMEOUT, follow_redirects=True) as client:
        queue = asyncio.Semaphore(RSS_LIMIT)

        async def load(scope: str, key: str, query: str) -> tuple[str, list[NewsItem] | None, str]:
            try:
                async with queue:
                    response = await client.get(
                        GOOGLE_NEWS_RSS,
                        params={"q": f"{query} when:{NEWS_LOOKBACK_DAYS}d", "hl": "en-US", "gl": "US", "ceid": "US:en"},
                    )
                response.raise_for_status()
                collected_at = _utc(datetime.now(UTC))
                return scope, _rss_items(response.content, scope, key), collected_at
            except (httpx.HTTPError, ValueError) as exc:
                log.warning("Google News RSS %s/%s: %s", scope, key, _error_type(exc))
                return scope, None, ""

        results = await asyncio.gather(*(
            load(scope, key, query) for scope, queries in feeds.items() for key, query in queries.items()
        ))

    healthy = {scope: 0 for scope in feeds}
    counts = {scope: 0 for scope in feeds}
    associations = []
    unique = {}
    for scope, items, collected_at in results:
        if items is None:
            continue
        healthy[scope] += 1
        for item in items:
            article_id = _article_id(item)
            associations.append((article_id, item, collected_at))
            unique.setdefault(article_id, item.title)

    scores = {}
    new_titles = {}
    for article_id, title in unique.items():
        cached = already_scored(article_id)
        if cached is None:
            new_titles[article_id] = title
        else:
            scores[article_id] = cached
    if new_titles:
        distinct_titles = list(dict.fromkeys(new_titles.values()))
        batch_scores = await model.classify_many(distinct_titles)
        scores_by_title = dict(zip(distinct_titles, batch_scores, strict=True))
        scores.update({article_id: scores_by_title[title] for article_id, title in new_titles.items()})

    for article_id, item, collected_at in associations:
        publish("news.scored", _news_event(article_id, item, collected_at, scores[article_id], model.model_id))
        counts[item.kind] += 1

    for scope, name in (("asset", "asset_news"), ("global", "global_news")):
        detail = f"Google News RSS phản hồi {healthy[scope]}/{len(feeds[scope])} truy vấn, nhận {counts[scope]} mục tin phù hợp."
        report_status(name, "ok" if healthy[scope] else "error", detail)
