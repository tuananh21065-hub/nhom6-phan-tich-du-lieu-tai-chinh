from __future__ import annotations

import calendar
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import feedparser
import httpx

from backend.config import (
    BBC_MIDDLE_EAST_RSS,
    EODHD_NEWS_ENDPOINT,
    GOOGLE_NEWS_RSS,
    Settings,
)


logger = logging.getLogger("equara")
EGYPT_TERMS = ("egypt", "egyptian", "cairo", "egx")
NEWS_LOOKBACK_DAYS = 90
STOCK_DIRECTORY: dict[str, dict[str, str | tuple[str, ...]]] = {
    "COMI.EGX": {
        "short": "COMI",
        "name": "Commercial International Bank",
        "aliases": ("COMI", "CIB", "Commercial International Bank"),
    },
    "ETEL.EGX": {
        "short": "ETEL",
        "name": "Telecom Egypt",
        "aliases": ("ETEL", "Telecom Egypt"),
    },
    "FWRY.EGX": {
        "short": "FWRY",
        "name": "Fawry",
        "aliases": ("FWRY", "Fawry"),
    },
    "ADIB.EGX": {
        "short": "ADIB",
        "name": "Abu Dhabi Islamic Bank Egypt",
        "aliases": ("ADIB", "Abu Dhabi Islamic Bank", "Abu Dhabi Islamic Bank Egypt"),
    },
    "EFIH.EGX": {
        "short": "EFIH",
        "name": "E-finance for Digital and Financial Investments",
        "aliases": ("EFIH", "E-finance", "E-finance for Digital and Financial Investments"),
    },
}


@dataclass
class NewsItem:
    title: str
    url: str | None
    published_at: str | None
    source: str
    kind: str
    symbol: str | None = None
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonical_url(value: str | None) -> str:
    if not value:
        return ""
    parts = urlsplit(value.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def _normalize_title(value: str) -> str:
    value = re.sub(r"\s+", " ", value.casefold()).strip()
    return re.sub(r"[^\w\s]", "", value)


def deduplicate(items: list[NewsItem]) -> list[NewsItem]:
    seen: set[str] = set()
    result: list[NewsItem] = []
    for item in items:
        key = _canonical_url(item.url) or _normalize_title(item.title)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _parse_datetime(value: str | None, parsed: Any = None) -> str | None:
    if parsed is not None:
        try:
            stamp = calendar.timegm(parsed)
            return datetime.fromtimestamp(stamp, timezone.utc).isoformat()
        except (OverflowError, OSError, TypeError, ValueError):
            pass
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            moment = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def _sort_newest(items: list[NewsItem]) -> list[NewsItem]:
    def sort_key(item: NewsItem) -> tuple[int, str]:
        return (1 if item.published_at else 0, item.published_at or "")

    return sorted(items, key=sort_key, reverse=True)


def _is_within_lookback(item: NewsItem) -> bool:
    if not item.published_at:
        return True
    try:
        published = datetime.fromisoformat(item.published_at.replace("Z", "+00:00"))
    except ValueError:
        return True
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    cutoff = datetime.now(timezone.utc) - timedelta(days=NEWS_LOOKBACK_DAYS)
    return published.astimezone(timezone.utc) >= cutoff


def _prepare_news(items: list[NewsItem], limit: int) -> list[NewsItem]:
    recent = [item for item in items if _is_within_lookback(item)]
    return deduplicate(_sort_newest(recent))[:limit]


def _is_egypt_related(text: str) -> bool:
    lowered = text.casefold()
    return any(term in lowered for term in EGYPT_TERMS)


class NewsAggregator:
    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        # Internal RSS provenance only; original NewsItem/API fields stay unchanged.
        self.google_source_hints: dict[str, str] = {}

    async def collect_stock(self, symbol: str, limit: int = 15) -> tuple[list[NewsItem], list[dict[str, str]]]:
        statuses: list[dict[str, str]] = []
        items: list[NewsItem] = []

        if self.settings.eodhd_api_token:
            try:
                candidates = await self._eodhd_stock(symbol, max(limit, 20))
                items = _prepare_news(candidates, limit)
                statuses.append({"provider": "EODHD", "kind": "micro", "status": f"ok:{len(items)}" if items else "empty:0"})
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning("provider=eodhd kind=micro status=failed error=%s", type(exc).__name__)
                statuses.append({"provider": "EODHD", "kind": "micro", "status": "failed"})
        else:
            statuses.append({"provider": "EODHD", "kind": "micro", "status": "skipped_missing_api_key"})

        if not items:
            try:
                candidates = await self._google_stock(symbol)
                items = _prepare_news(candidates, limit)
                statuses.append({"provider": "Google News RSS", "kind": "micro", "status": f"used:{len(items)}" if items else "empty:0"})
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning("provider=google_news kind=micro status=failed error=%s", type(exc).__name__)
                statuses.append({"provider": "Google News RSS", "kind": "micro", "status": "failed"})
        else:
            statuses.append({"provider": "Google News RSS", "kind": "micro", "status": "skipped_eodhd_nonempty"})

        return items, statuses

    async def collect_macro(self, limit: int = 5) -> tuple[list[NewsItem], list[dict[str, str]]]:
        statuses: list[dict[str, str]] = []
        items: list[NewsItem] = []

        if self.settings.eodhd_api_token:
            try:
                candidates = await self._eodhd_egypt_macro()
                items = _prepare_news(candidates, limit)
                statuses.append({"provider": "EODHD general news + Egypt filter", "kind": "macro", "status": f"ok:{len(items)}" if items else "empty:0"})
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning("provider=eodhd kind=macro status=failed error=%s", type(exc).__name__)
                statuses.append({"provider": "EODHD general news + Egypt filter", "kind": "macro", "status": "failed"})
        else:
            statuses.append({"provider": "EODHD general news + Egypt filter", "kind": "macro", "status": "skipped_missing_api_key"})

        if not items:
            try:
                candidates = await self._bbc_macro()
                items = _prepare_news(candidates, limit)
                statuses.append({"provider": "BBC RSS", "kind": "macro", "status": f"used:{len(items)}" if items else "empty:0"})
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning("provider=bbc_rss kind=macro status=failed error=%s", type(exc).__name__)
                statuses.append({"provider": "BBC RSS", "kind": "macro", "status": "failed"})
        else:
            statuses.append({"provider": "BBC RSS", "kind": "macro", "status": "skipped_eodhd_nonempty"})

        if not items:
            try:
                candidates = await self._google_macro()
                items = _prepare_news(candidates, limit)
                statuses.append({"provider": "Google News RSS", "kind": "macro", "status": f"used:{len(items)}" if items else "empty:0"})
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning("provider=google_news kind=macro status=failed error=%s", type(exc).__name__)
                statuses.append({"provider": "Google News RSS", "kind": "macro", "status": "failed"})
        else:
            previous_provider = "BBC RSS" if any(row.get("provider") == "BBC RSS" and row.get("status", "").startswith("used:") for row in statuses) else "EODHD"
            statuses.append({"provider": "Google News RSS", "kind": "macro", "status": f"skipped_{previous_provider.lower().replace(' ', '_')}_nonempty"})

        return items, statuses

    async def _eodhd_stock(self, symbol: str, limit: int) -> list[NewsItem]:
        response = await self.client.get(
            EODHD_NEWS_ENDPOINT,
            params={
                "s": symbol,
                "limit": min(max(limit, 1), 1000),
                "api_token": self.settings.eodhd_api_token,
                "fmt": "json",
            },
        )
        if response.status_code >= 400:
            raise httpx.HTTPStatusError("EODHD request failed", request=response.request, response=response)
        payload = response.json()
        if not isinstance(payload, list):
            return []
        items: list[NewsItem] = []
        for row in payload:
            if not isinstance(row, dict) or not row.get("title"):
                continue
            items.append(
                NewsItem(
                    title=str(row["title"]).strip(),
                    url=row.get("link"),
                    published_at=_parse_datetime(row.get("date")),
                    source="EODHD",
                    kind="micro",
                    symbol=symbol,
                    description=row.get("content"),
                )
            )
        return items

    async def _eodhd_egypt_macro(self) -> list[NewsItem]:
        response = await self.client.get(
            EODHD_NEWS_ENDPOINT,
            params={"limit": 100, "api_token": self.settings.eodhd_api_token, "fmt": "json"},
        )
        if response.status_code >= 400:
            raise httpx.HTTPStatusError("EODHD request failed", request=response.request, response=response)
        payload = response.json()
        if not isinstance(payload, list):
            return []
        items: list[NewsItem] = []
        for row in payload:
            if not isinstance(row, dict) or not row.get("title"):
                continue
            title = str(row["title"]).strip()
            description = row.get("content")
            if not _is_egypt_related(f"{title} {description or ''}"):
                continue
            items.append(
                NewsItem(
                    title=title,
                    url=row.get("link"),
                    published_at=_parse_datetime(row.get("date")),
                    source="EODHD",
                    kind="macro",
                    description=description,
                )
            )
        return items

    async def _rss(self, url: str, params: dict[str, str] | None = None) -> Any:
        response = await self.client.get(url, params=params)
        if response.status_code >= 400:
            raise httpx.HTTPStatusError("RSS request failed", request=response.request, response=response)
        parsed = feedparser.parse(response.content)
        if parsed.bozo and not parsed.entries:
            raise ValueError("RSS response could not be parsed")
        return parsed

    async def _bbc_macro(self) -> list[NewsItem]:
        parsed = await self._rss(BBC_MIDDLE_EAST_RSS)
        items: list[NewsItem] = []
        for row in parsed.entries:
            title = str(row.get("title", "")).strip()
            description = str(row.get("summary", "")).strip()
            if not title or not _is_egypt_related(f"{title} {description}"):
                continue
            items.append(
                NewsItem(
                    title=title,
                    url=row.get("link"),
                    published_at=_parse_datetime(row.get("published"), row.get("published_parsed")),
                    source="BBC RSS",
                    kind="macro",
                    description=description or None,
                )
            )
        return items

    async def _google_macro(self) -> list[NewsItem]:
        parsed = await self._rss(
            GOOGLE_NEWS_RSS,
            {"q": f"Egypt economy OR Egyptian economy OR EGX when:{NEWS_LOOKBACK_DAYS}d", "hl": "en-US", "gl": "US", "ceid": "US:en"},
        )
        return self._google_entries(parsed.entries, kind="macro", symbol=None, egypt_only=True)

    async def _google_stock(self, symbol: str) -> list[NewsItem]:
        short = symbol.removesuffix(".EGX")
        company = STOCK_DIRECTORY.get(symbol, {}).get("name", short)
        query = f'"{company}" Egypt EGX stock when:{NEWS_LOOKBACK_DAYS}d'
        parsed = await self._rss(
            GOOGLE_NEWS_RSS,
            {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        )
        aliases = STOCK_DIRECTORY.get(symbol, {}).get("aliases", (short,))
        accepted: list[NewsItem] = []
        for item in self._google_entries(parsed.entries, kind="micro", symbol=symbol, egypt_only=False):
            text = f"{item.title} {item.description or ''}".casefold()
            if any(str(alias).casefold() in text for alias in aliases):
                accepted.append(item)
        return accepted

    def _google_entries(self, entries: Any, kind: str, symbol: str | None, egypt_only: bool) -> list[NewsItem]:
        items: list[NewsItem] = []
        for row in entries:
            title = str(row.get("title", "")).strip()
            description = str(row.get("summary", "")).strip()
            if not title:
                continue
            if egypt_only and not _is_egypt_related(f"{title} {description}"):
                continue
            link = row.get("link")
            source = row.get("source", {})
            hint = source.get("href") if isinstance(source, dict) else None
            if link and hint:
                if len(self.google_source_hints) >= 256:
                    self.google_source_hints.pop(next(iter(self.google_source_hints)))
                self.google_source_hints[str(link)] = str(hint)
            items.append(
                NewsItem(
                    title=title,
                    url=row.get("link"),
                    published_at=_parse_datetime(row.get("published"), row.get("published_parsed")),
                    source="Google News RSS",
                    kind=kind,
                    symbol=symbol,
                    description=description or None,
                )
            )
        return items
