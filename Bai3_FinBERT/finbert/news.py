"""Live multi-source financial news aggregator with deduplication & recency metadata.

Works 100% free out-of-the-box via public financial RSS feeds (Yahoo Finance, Google News,
BBC Business, CNBC Finance) and optionally integrates EODHD API when EODHD_API_KEY is set.
"""

from __future__ import annotations

import html
import ipaddress
import logging
import os
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus, urlparse

import defusedxml.ElementTree as ET
import httpx

from finbert.vietnamese import (
    DEFAULT_VN_TRANSLATOR,
    VIETNAM_STOCKS,
    get_vietnam_stock_info,
    is_vietnam_ticker,
    is_vietnamese,
)

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_TICKER_RE = re.compile(r"^[A-Z0-9\^\.\-=]{1,10}$")

# Helpful market query presets for 2026 global, crypto, commodity, and Vietnam markets
MARKET_PRESETS: Dict[str, Dict[str, str]] = {
    "NVDA": {"yahoo": "NVDA", "google": "NVIDIA NVDA stock AI chips"},
    "AAPL": {"yahoo": "AAPL", "google": "Apple AAPL stock earnings"},
    "MSFT": {"yahoo": "MSFT", "google": "Microsoft MSFT stock cloud AI"},
    "TSLA": {"yahoo": "TSLA", "google": "Tesla TSLA stock EV"},
    "AMZN": {"yahoo": "AMZN", "google": "Amazon AMZN stock"},
    "GOOGL": {"yahoo": "GOOGL", "google": "Alphabet Google GOOGL stock"},
    "META": {"yahoo": "META", "google": "Meta Platforms META stock"},
    "SPY": {"yahoo": "SPY", "google": "S&P 500 stock market Wall Street"},
    "QQQ": {"yahoo": "QQQ", "google": "Nasdaq tech stocks QQQ"},
    "BTC": {"yahoo": "BTC-USD", "google": "Bitcoin BTC crypto price market"},
    "BTC-USD": {"yahoo": "BTC-USD", "google": "Bitcoin BTC crypto price market"},
    "BITCOIN": {"yahoo": "BTC-USD", "google": "Bitcoin BTC crypto price market"},
    "ETH": {"yahoo": "ETH-USD", "google": "Ethereum ETH crypto price market"},
    "ETH-USD": {"yahoo": "ETH-USD", "google": "Ethereum ETH crypto price market"},
    "GOLD": {"yahoo": "GC=F", "google": "Gold price bullion market XAU"},
    "OIL": {"yahoo": "CL=F", "google": "Crude oil WTI Brent price market"},
    "FED": {"yahoo": "", "google": "Federal Reserve interest rates inflation economy"},
    "VNINDEX": {"yahoo": "", "google": "Vietnam stock market VN-Index economy"},
    "VN-INDEX": {"yahoo": "", "google": "Vietnam stock market VN-Index economy"},
    "FPT": {"yahoo": "FPT.VN", "google": "FPT Corporation Vietnam stock"},
    "VNM": {"yahoo": "VNM", "google": "Vinamilk Vietnam stock ETF"},
    "VIC": {"yahoo": "VIC.VN", "google": "Vingroup Vietnam stock"},
    "VCB": {"yahoo": "VCB.VN", "google": "Vietcombank Vietnam stock"},
}

MACRO_FEEDS = [
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("CNBC Finance", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
    (
        "Google Finance Macro",
        "https://news.google.com/rss/search?q=global+economy+central+bank+inflation+stock+market&hl=en-US&gl=US&ceid=US:en",
    ),
]

VN_STOCK_FEEDS = [
    ("CafeF Chứng khoán", "https://cafef.vn/thi-truong-chung-khoan.rss"),
    ("VnEconomy Chứng khoán", "https://vneconomy.vn/chung-khoan.rss"),
    ("Vietstock Cổ phiếu", "https://vietstock.vn/830/chung-khoan/co-phieu.rss"),
    ("VnExpress Kinh doanh", "https://vnexpress.net/rss/kinh-doanh.rss"),
]

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Accept": "application/rss+xml, application/xml, text/xml, application/json, */*",
}


def _clean_html(raw: Optional[str]) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def _split_google_title(title: str) -> Tuple[str, Optional[str]]:
    """Google News headlines often end with ' - Publisher Name'."""
    if " - " in title:
        parts = title.rsplit(" - ", 1)
        if len(parts[1]) <= 45:
            return parts[0].strip(), parts[1].strip()
    return title.strip(), None


def _parse_published(pub_str: Optional[str]) -> Tuple[Optional[str], Optional[float]]:
    """Parse RSS/JSON timestamp into (ISO UTC string, age_hours)."""
    if not pub_str:
        return None, None

    dt: Optional[datetime] = None
    try:
        dt = parsedate_to_datetime(pub_str)
    except Exception:
        try:
            dt = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
        except Exception:
            return None, None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    now = datetime.now(timezone.utc)
    age_hours = max(0.0, (now - dt).total_seconds() / 3600.0)
    return dt.isoformat(), round(age_hours, 2)


def _title_tokens(title: str) -> set:
    return {w for w in _WORD_RE.findall(title.lower()) if len(w) > 2}


def deduplicate_articles(
    articles: List[Dict[str, Any]], similarity_threshold: float = 0.72
) -> List[Dict[str, Any]]:
    """Remove exact and near-duplicate headlines syndicated across multiple feeds."""
    unique: List[Dict[str, Any]] = []
    seen_exact: set = set()
    seen_token_sets: List[set] = []

    for art in articles:
        title = art.get("title", "").strip()
        if not title:
            continue

        norm = re.sub(r"[^\w]+", " ", title.lower(), flags=re.UNICODE).strip()
        if not norm or norm in seen_exact:
            continue

        tokens = _title_tokens(title)
        is_dup = False
        if len(tokens) >= 4:
            for prev in seen_token_sets:
                union = len(tokens | prev)
                if union and (len(tokens & prev) / union) >= similarity_threshold:
                    is_dup = True
                    break

        if is_dup:
            continue

        seen_exact.add(norm)
        if tokens:
            seen_token_sets.append(tokens)
        unique.append(art)

    return unique


class NewsAggregator:
    """Concurrent financial news fetcher with TTL cache and automatic multi-source fallback."""

    def __init__(self, cache_ttl: Optional[int] = None, timeout: float = 8.0):
        self.cache_ttl = int(cache_ttl or os.environ.get("NEWS_CACHE_TTL", "300"))
        self.timeout = float(timeout)
        self.eodhd_api_key = os.environ.get("EODHD_API_KEY", "").strip()
        self._cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _fetch_rss(self, source_name: str, url: str, limit: int = 20) -> List[Dict[str, Any]]:
        articles: List[Dict[str, Any]] = []
        try:
            with httpx.Client(
                timeout=self.timeout, follow_redirects=True, headers=DEFAULT_HEADERS
            ) as client:
                resp = client.get(url)
                if resp.status_code != 200 or not resp.content:
                    logger.debug("Feed %s returned HTTP %s", source_name, resp.status_code)
                    return []

            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:limit]:
                raw_title = _clean_html(item.findtext("title"))
                if not raw_title:
                    continue

                publisher = source_name
                title = raw_title
                if "Google" in source_name:
                    title, extracted_pub = _split_google_title(raw_title)
                    if extracted_pub:
                        publisher = extracted_pub

                desc = _clean_html(item.findtext("description"))
                # Google News descriptions often just repeat the title as an anchor
                if desc and title.lower() in desc.lower() and len(desc) < len(title) + 45:
                    desc = ""

                link = (item.findtext("link") or "").strip()
                pub_iso, age_hours = _parse_published(item.findtext("pubDate"))

                analysis_text = f"{title}. {desc}" if (desc and len(desc) >= 25) else title
                articles.append(
                    {
                        "title": title,
                        "summary": desc[:320],
                        "analysis_text": analysis_text[:600],
                        "link": link,
                        "source": source_name,
                        "publisher": publisher,
                        "published_at": pub_iso,
                        "age_hours": age_hours,
                    }
                )
        except Exception as exc:
            logger.warning("Failed fetching %s: %s", source_name, exc)
        return articles

    def _fetch_eodhd(self, symbol: str, limit: int = 15) -> List[Dict[str, Any]]:
        """Optional EODHD API micro/macro news source (when EODHD_API_KEY is configured)."""
        if not self.eodhd_api_key or not symbol:
            return []

        url = (
            f"https://eodhd.com/api/news?s={quote_plus(symbol)}"
            f"&limit={limit}&api_token={quote_plus(self.eodhd_api_key)}&fmt=json"
        )
        articles: List[Dict[str, Any]] = []
        try:
            with httpx.Client(
                timeout=self.timeout, follow_redirects=True, headers=DEFAULT_HEADERS
            ) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    return []
                payload = resp.json()
                if not isinstance(payload, list):
                    return []

            for item in payload[:limit]:
                title = _clean_html(item.get("title"))
                content = _clean_html(item.get("content"))
                if not title:
                    continue
                pub_iso, age_hours = _parse_published(item.get("date"))
                summary = content[:320] if content else ""
                analysis_text = f"{title}. {summary}" if summary else title
                articles.append(
                    {
                        "title": title,
                        "summary": summary,
                        "analysis_text": analysis_text[:600],
                        "link": item.get("link", ""),
                        "source": "EODHD API",
                        "publisher": "EODHD",
                        "published_at": pub_iso,
                        "age_hours": age_hours,
                    }
                )
        except Exception as exc:
            logger.warning("EODHD fetch failed for %s: %s", symbol, exc)
        return articles

    def _build_sources(self, query: str) -> List[Tuple[str, str, str]]:
        """Return list of (kind, source_name, url_or_symbol) for a market query."""
        q = query.strip()
        upper = q.upper()
        sources: List[Tuple[str, str, str]] = []

        preset = MARKET_PRESETS.get(upper)
        if preset:
            yahoo_sym = preset["yahoo"]
            google_q = preset["google"]
        else:
            yahoo_sym = upper if (_TICKER_RE.match(upper) and " " not in q) else ""
            google_q = f"{q} stock finance market" if yahoo_sym else f"{q} finance market"

        if self.eodhd_api_key and yahoo_sym:
            sources.append(("eodhd", "EODHD API", yahoo_sym))

        if yahoo_sym:
            sources.append(
                (
                    "rss",
                    "Yahoo Finance",
                    f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(yahoo_sym)}&region=US&lang=en-US",
                )
            )

        sources.append(
            (
                "rss",
                "Google News",
                f"https://news.google.com/rss/search?q={quote_plus(google_q)}&hl=en-US&gl=US&ceid=US:en",
            )
        )

        # For broad macro keywords, also pull BBC Business & CNBC Finance
        if upper in {"FED", "MACRO", "ECONOMY", "INFLATION", "RATES", "OIL", "GOLD", "SPY"}:
            sources.append(("rss", "BBC Business", MACRO_FEEDS[0][1]))
            sources.append(("rss", "CNBC Finance", MACRO_FEEDS[1][1]))

        return sources

    def fetch_market_news(
        self,
        query: str,
        limit: int = 15,
        force_refresh: bool = False,
        market: str = "auto",
    ) -> Dict[str, Any]:
        """Fetch, merge, deduplicate, and sort live financial news (Global EN or Vietnam VI->EN)."""
        clean_q = (query or "NVDA").strip()
        mkt = (market or "auto").strip().lower()
        use_vn = (mkt == "vn") or (mkt == "auto" and is_vietnam_ticker(clean_q))

        if use_vn:
            return self.fetch_vietnam_news(query=clean_q, limit=limit, force_refresh=force_refresh)

        cache_key = f"q::global::{clean_q.lower()}::{limit}"

        if not force_refresh:
            with self._lock:
                entry = self._cache.get(cache_key)
                if entry and (time.time() - entry[0]) < self.cache_ttl:
                    return dict(entry[1], cached=True)

        sources = self._build_sources(clean_q)
        raw_articles: List[Dict[str, Any]] = []
        active_sources: List[str] = []

        with ThreadPoolExecutor(max_workers=min(5, max(1, len(sources)))) as pool:
            futures = {}
            for kind, name, target in sources:
                if kind == "eodhd":
                    futures[pool.submit(self._fetch_eodhd, target, limit)] = name
                else:
                    futures[pool.submit(self._fetch_rss, name, target, limit + 8)] = name

            for fut in as_completed(futures):
                src_name = futures[fut]
                try:
                    items = fut.result()
                    if items:
                        active_sources.append(src_name)
                        raw_articles.extend(items)
                except Exception as exc:
                    logger.warning("Source %s error: %s", src_name, exc)

        # Sort freshest first (None ages last) before deduplicating so newer versions win
        raw_articles.sort(key=lambda a: a["age_hours"] if a["age_hours"] is not None else 1e9)
        deduped = deduplicate_articles(raw_articles)[:limit]
        for a in deduped:
            a.setdefault("language", "en")
            a.setdefault("translated_title", None)
            a.setdefault("vn_idioms", [])

        payload = {
            "query": clean_q,
            "market": "global",
            "language": "en",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "sources_used": sorted(set(active_sources)),
            "raw_count": len(raw_articles),
            "deduped_count": len(deduped),
            "articles": deduped,
            "cached": False,
        }

        with self._lock:
            self._cache[cache_key] = (time.time(), payload)

        return payload

    def fetch_vietnam_news(
        self, query: str = "VNINDEX", limit: int = 15, force_refresh: bool = False
    ) -> Dict[str, Any]:
        """Fetch live Vietnamese stock market news (Google News VN, CafeF, VnEconomy, Vietstock,
        VnExpress), filter accurately by ticker/company, and translate Vi->En for official FinBERT.
        """
        info = get_vietnam_stock_info(query)
        sym = info["symbol"]
        aliases = [a.lower() for a in info.get("aliases", []) if a]
        is_market_index = sym.upper() in {"VNINDEX", "VN-INDEX", "VN30", "VIETNAM", "VN"}

        cache_key = f"q::vn::{sym.lower()}::{limit}"
        if not force_refresh:
            with self._lock:
                entry = self._cache.get(cache_key)
                if entry and (time.time() - entry[0]) < self.cache_ttl:
                    return dict(entry[1], cached=True)

        # Build precise Vietnamese Google News query
        if is_market_index:
            g_query = '"VN-Index" OR "chứng khoán Việt Nam" OR "sàn HOSE"'
        elif len(aliases) >= 2:
            g_query = f'"{sym}" chứng khoán OR "{info["name"]}"'
        else:
            g_query = f'"{sym}" cổ phiếu OR "{sym}" chứng khoán'

        vn_google_url = (
            f"https://news.google.com/rss/search?q={quote_plus(g_query)}"
            "&hl=vi&gl=VN&ceid=VN:vi"
        )
        feed_list = [("Google News VN", vn_google_url)] + VN_STOCK_FEEDS

        raw_articles: List[Dict[str, Any]] = []
        active_sources: List[str] = []

        with ThreadPoolExecutor(max_workers=len(feed_list)) as pool:
            futures = {
                pool.submit(self._fetch_rss, name, url, 35 if "Google" in name else 40): name
                for name, url in feed_list
            }
            for fut in as_completed(futures):
                src_name = futures[fut]
                try:
                    items = fut.result()
                    if not items:
                        continue
                    # For specific stock ticker, filter articles so unrelated stocks don't pollute score
                    if not is_market_index:
                        filtered = [
                            it
                            for it in items
                            if self._matches_vn_stock(it["title"] + " " + it["summary"], sym, aliases)
                        ]
                    else:
                        filtered = items

                    if filtered:
                        active_sources.append(src_name)
                        raw_articles.extend(filtered)
                except Exception as exc:
                    logger.warning("VN feed %s error: %s", src_name, exc)

        raw_articles.sort(key=lambda a: a["age_hours"] if a["age_hours"] is not None else 1e9)
        deduped = deduplicate_articles(raw_articles)[:limit]

        # Batch-translate Vietnamese headlines & summaries -> English (with VN financial glossary!)
        texts_to_translate = [a["analysis_text"] for a in deduped]
        titles_to_translate = [a["title"] for a in deduped]
        translated_analysis = DEFAULT_VN_TRANSLATOR.translate_batch(texts_to_translate)
        translated_titles = DEFAULT_VN_TRANSLATOR.translate_batch(titles_to_translate)

        for art, tr_body, tr_title in zip(deduped, translated_analysis, translated_titles):
            art["original_vi_text"] = art["analysis_text"]
            art["analysis_text"] = tr_body["translated"]
            art["translated_title"] = tr_title["translated"] if tr_title["was_translated"] else None
            art["vn_idioms"] = sorted(
                set(tr_body.get("vn_idioms_matched", []) + tr_title.get("vn_idioms_matched", []))
            )
            art["language"] = "vi" if tr_body["was_translated"] else "en"

        payload = {
            "query": f"{sym} ({info['name']})" if info["name"].lower() != sym.lower() else sym,
            "symbol": sym,
            "market": "vn",
            "sector": info.get("sector", "Chứng khoán VN"),
            "language": "vi->en",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "sources_used": sorted(set(active_sources)),
            "raw_count": len(raw_articles),
            "deduped_count": len(deduped),
            "articles": deduped,
            "cached": False,
        }

        with self._lock:
            self._cache[cache_key] = (time.time(), payload)

        return payload

    @staticmethod
    def _matches_vn_stock(text: str, symbol: str, aliases: List[str]) -> bool:
        """Verify a Vietnamese financial article actually discusses the requested ticker/company."""
        low = (text or "").lower()
        if not low:
            return False
        # Exact ticker word-boundary match (prevents FTS matching FPT, or VNM matching VN)
        if re.search(rf"(?<![a-z0-9]){re.escape(symbol.lower())}(?![a-z0-9])", low):
            return True
        for alias in aliases:
            if len(alias) >= 4 and alias in low:
                return True
        return False

    def fetch_macro_pulse(self, limit: int = 18, force_refresh: bool = False) -> Dict[str, Any]:
        """Fetch live global macroeconomic & business headlines from BBC, CNBC, and Google News."""
        cache_key = f"macro::{limit}"
        if not force_refresh:
            with self._lock:
                entry = self._cache.get(cache_key)
                if entry and (time.time() - entry[0]) < self.cache_ttl:
                    return dict(entry[1], cached=True)

        raw_articles: List[Dict[str, Any]] = []
        active_sources: List[str] = []

        with ThreadPoolExecutor(max_workers=len(MACRO_FEEDS)) as pool:
            futures = {
                pool.submit(self._fetch_rss, name, url, max(8, limit // 2 + 4)): name
                for name, url in MACRO_FEEDS
            }
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    items = fut.result()
                    if items:
                        active_sources.append(name)
                        raw_articles.extend(items)
                except Exception as exc:
                    logger.warning("Macro feed %s error: %s", name, exc)

        raw_articles.sort(key=lambda a: a["age_hours"] if a["age_hours"] is not None else 1e9)
        deduped = deduplicate_articles(raw_articles)[:limit]

        payload = {
            "query": "Global Macro Pulse",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "sources_used": sorted(set(active_sources)),
            "raw_count": len(raw_articles),
            "deduped_count": len(deduped),
            "articles": deduped,
            "cached": False,
        }

        with self._lock:
            self._cache[cache_key] = (time.time(), payload)

        return payload


_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|svg|nav|footer|header|aside|form)[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_ARTICLE_BLOCK_RE = re.compile(r"<article[^>]*>(.*?)</article>", re.IGNORECASE | re.DOTALL)
_MAIN_BLOCK_RE = re.compile(r"<main[^>]*>(.*?)</main>", re.IGNORECASE | re.DOTALL)
_PARAGRAPH_RE = re.compile(r"<p[^>]*>(.*?)</p>", re.IGNORECASE | re.DOTALL)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_META_DESC_RE = re.compile(
    r'<meta[^>]+(?:name=["\']description["\']|property=["\']og:description["\'])[^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_META_TITLE_RE = re.compile(
    r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_META_TIME_RE = re.compile(
    r'<meta[^>]+(?:property=["\']article:published_time["\']|name=["\']pubdate["\'])[^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)

# Phrases commonly found in cookie banners / paywall prompts / footer boilerplate
_BOILERPLATE_SUBSTRS = (
    "cookie", "privacy policy", "terms of service", "subscribe to", "sign up for",
    "all rights reserved", "javascript is disabled", "enable javascript", "advertisement",
    "follow us on", "newsletter", "create a free account",
)


def _validate_public_http_url(url: str) -> str:
    """Validate URL is public http/https and does not target local/private networks (SSRF guard)."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL phải bắt đầu bằng http:// hoặc https:// hợp lệ.")

    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
        raise ValueError("Không cho phép truy cập địa chỉ nội bộ/localhost.")

    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise ValueError("URL trỏ đến dải IP nội bộ không được phép.")
    except ValueError:
        raise
    except Exception:
        pass

    return raw


def fetch_article_from_url(url: str, timeout: float = 12.0) -> Dict[str, Any]:
    """Fetch and cleanly extract title + body text from a live financial news article URL."""
    safe_url = _validate_public_http_url(url)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    }

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        resp = client.get(safe_url)
        final_url = str(resp.url)
        if resp.status_code in {401, 403, 429}:
            raise RuntimeError(
                f"Trang web từ chối truy cập tự động (HTTP {resp.status_code}). "
                "Bạn có thể copy nội dung bài báo và dán trực tiếp vào ô văn bản."
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"Không tải được bài báo (HTTP {resp.status_code}).")
        raw_html = resp.text

    og_title_m = _META_TITLE_RE.search(raw_html)
    title_m = _TITLE_RE.search(raw_html)
    title = _clean_html(og_title_m.group(1) if og_title_m else (title_m.group(1) if title_m else ""))

    desc_m = _META_DESC_RE.search(raw_html)
    meta_desc = _clean_html(desc_m.group(1)) if desc_m else ""

    pub_m = _META_TIME_RE.search(raw_html)
    published_at, age_hours = _parse_published(pub_m.group(1)) if pub_m else (None, None)

    cleaned_html = _SCRIPT_STYLE_RE.sub(" ", raw_html)

    # Prefer <article> or <main> content block when available
    art_m = _ARTICLE_BLOCK_RE.search(cleaned_html)
    main_m = _MAIN_BLOCK_RE.search(cleaned_html)
    scope_html = (
        art_m.group(1)
        if art_m and len(art_m.group(1)) > 400
        else (main_m.group(1) if main_m and len(main_m.group(1)) > 400 else cleaned_html)
    )

    paragraphs: List[str] = []
    seen_p = set()
    for p_raw in _PARAGRAPH_RE.findall(scope_html):
        p = _clean_html(p_raw)
        if len(p) < 35:
            continue
        p_low = p.lower()
        if any(bp in p_low for bp in _BOILERPLATE_SUBSTRS):
            continue
        if p_low in seen_p:
            continue
        seen_p.add(p_low)
        paragraphs.append(p)

    # Fallback if <article> had fewer paragraphs than full page
    if len(" ".join(paragraphs).split()) < 45 and scope_html is not cleaned_html:
        for p_raw in _PARAGRAPH_RE.findall(cleaned_html):
            p = _clean_html(p_raw)
            if len(p) < 40:
                continue
            p_low = p.lower()
            if any(bp in p_low for bp in _BOILERPLATE_SUBSTRS) or p_low in seen_p:
                continue
            seen_p.add(p_low)
            paragraphs.append(p)

    parts = []
    if title:
        parts.append(title)
    if paragraphs:
        parts.extend(paragraphs)
    elif meta_desc:
        parts.append(meta_desc)

    full_text = "\n\n".join(parts).strip()
    if len(full_text.split()) < 12:
        raise RuntimeError(
            "Trang web dùng JavaScript render động hoặc bị giới hạn đọc tự động (không trích xuất đủ nội dung). "
            "Hãy copy đoạn bài viết và dán trực tiếp vào ô văn bản."
        )

    domain = urlparse(final_url).netloc.replace("www.", "")
    return {
        "url": final_url,
        "domain": domain,
        "title": title or domain,
        "published_at": published_at,
        "age_hours": age_hours,
        "paragraph_count": len(paragraphs),
        "word_count": len(full_text.split()),
        "text": full_text,
    }
