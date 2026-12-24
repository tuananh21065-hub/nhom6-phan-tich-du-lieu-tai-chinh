"""FinBERT Market Intelligence Server (2026 Optimized Edition).

Features:
- 100% backward-compatible `POST /` endpoint matching original ProsusAI/finBERT schema
- Auto-detected CUDA GPU acceleration (FP16 mixed precision) with seamless CPU fallback
- Live multi-source financial news scanner (Yahoo Finance, Google News, BBC Business, CNBC, optional EODHD)
- Time-decay weighted Market Sentiment Gauge (0-100), dispersion risk & portfolio sentiment matrix
- Document analyzer supporting .txt, .csv, and .pdf financial reports
- Built-in interactive web dashboard served at GET /
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message=".*pynvml.*")

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np

from finbert.engine import (
    FinBERTService,
    compute_dispersion_metrics,
    extract_text_from_file,
    score_to_market_gauge,
    time_decay_weight,
)
from finbert.keywords import extract_latest_news_keywords
from finbert.news import MARKET_PRESETS, NewsAggregator, fetch_article_from_url
from finbert.verification import run_ground_truth_benchmark, run_live_market_crosscheck

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("finbert.server")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")


def _score_articles(
    service: FinBERTService,
    news_payload: Dict[str, Any],
    half_life_hours: float = 24.0,
) -> Dict[str, Any]:
    """Run batch FinBERT scoring over fetched articles with exponential time-decay weighting."""
    t0 = time.perf_counter()
    articles = news_payload.get("articles", [])
    if not articles:
        return {
            **news_payload,
            "summary": {
                "article_count": 0,
                "prediction": "neutral",
                "weighted_score": 0.0,
                "simple_avg_score": 0.0,
                "half_life_hours": half_life_hours,
                "counts": {"positive": 0, "negative": 0, "neutral": 0},
                "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 1.0},
                **score_to_market_gauge(0.0),
                "dispersion": compute_dispersion_metrics([]),
            },
            "articles": [],
            "latency_ms": 0.0,
        }

    texts = [a["analysis_text"] for a in articles]
    scored = service.score_texts(texts)

    enriched: List[Dict[str, Any]] = []
    raw_scores: List[float] = []
    decay_weights: List[float] = []

    for art, sc in zip(articles, scored):
        w = time_decay_weight(art.get("age_hours"), half_life_hours=half_life_hours)
        raw_scores.append(sc["sentiment_score"])
        decay_weights.append(w)
        enriched.append(
            {
                "title": art["title"],
                "translated_title": art.get("translated_title"),
                "summary": art["summary"],
                "analysis_text": art["analysis_text"],
                "language": art.get("language", "en"),
                "vn_idioms": art.get("vn_idioms", []),
                "link": art["link"],
                "source": art["source"],
                "publisher": art["publisher"],
                "published_at": art["published_at"],
                "age_hours": art["age_hours"],
                "recency_weight": round(w, 4),
                "prediction": sc["prediction"],
                "confidence": sc["confidence"],
                "sentiment_score": sc["sentiment_score"],
                "probabilities": sc["probabilities"],
            }
        )

    # Catch recency-weighted keywords across the latest news articles & score <=512 token digest
    latest_kw = extract_latest_news_keywords(enriched, service.tokenizer, max_tokens=512, top_k=24)
    for art_item, art_kws in zip(enriched, latest_kw["per_article_keywords"]):
        art_item["keywords"] = art_kws
        art_item.pop("analysis_text", None)

    digest_verdict = None
    if latest_kw["digest_text"]:
        d_scored = service.score_texts([latest_kw["digest_text"]], max_length=512)
        if d_scored:
            ds = d_scored[0]
            digest_verdict = {
                "prediction": ds["prediction"],
                "sentiment_score": round(ds["sentiment_score"], 4),
                "confidence": round(ds["confidence"], 4),
                "probabilities": ds["probabilities"],
                **score_to_market_gauge(ds["sentiment_score"]),
            }

    w_arr = np.asarray(decay_weights, dtype=np.float64)
    s_arr = np.asarray(raw_scores, dtype=np.float64)
    weighted_score = float(np.average(s_arr, weights=w_arr)) if w_arr.sum() > 0 else float(np.mean(s_arr))
    simple_avg = float(np.mean(s_arr))

    counts = {
        "positive": sum(1 for a in enriched if a["prediction"] == "positive"),
        "negative": sum(1 for a in enriched if a["prediction"] == "negative"),
        "neutral": sum(1 for a in enriched if a["prediction"] == "neutral"),
    }
    avg_probs = {
        "positive": round(float(np.mean([a["probabilities"]["positive"] for a in enriched])), 4),
        "negative": round(float(np.mean([a["probabilities"]["negative"] for a in enriched])), 4),
        "neutral": round(float(np.mean([a["probabilities"]["neutral"] for a in enriched])), 4),
    }

    if weighted_score >= 0.12:
        overall_pred = "positive"
    elif weighted_score <= -0.12:
        overall_pred = "negative"
    else:
        overall_pred = "neutral"

    return {
        "query": news_payload["query"],
        "market": news_payload.get("market", "global"),
        "sector": news_payload.get("sector"),
        "language": news_payload.get("language", "en"),
        "fetched_at": news_payload["fetched_at"],
        "sources_used": news_payload["sources_used"],
        "raw_count": news_payload["raw_count"],
        "deduped_count": len(enriched),
        "cached": news_payload.get("cached", False),
        "summary": {
            "article_count": len(enriched),
            "prediction": overall_pred,
            "weighted_score": round(weighted_score, 4),
            "simple_avg_score": round(simple_avg, 4),
            "half_life_hours": half_life_hours,
            "counts": counts,
            "probabilities": avg_probs,
            **score_to_market_gauge(weighted_score),
            "dispersion": compute_dispersion_metrics(raw_scores),
        },
        "latest_keywords": {
            "total_caught": latest_kw["total_caught"],
            "bullish": latest_kw["bullish"],
            "bearish": latest_kw["bearish"],
            "catalyst": latest_kw["catalyst"],
            "metrics": latest_kw["metrics"],
            "negations_detected": latest_kw["negations_detected"],
            "top_keywords": latest_kw["top_keywords"],
            "latest_article_title": latest_kw["latest_article_title"],
            "latest_article_age_hours": latest_kw["latest_article_age_hours"],
            "token_budget": latest_kw["token_budget"],
            "digest_text": latest_kw["digest_text"],
            "digest_verdict": digest_verdict,
        },
        "articles": enriched,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "disclaimer": "Informational market sentiment indicator only — not financial advice.",
    }


def create_app(
    service: FinBERTService | None = None,
    news_aggregator: NewsAggregator | None = None,
) -> Flask:
    """Application factory for testing and production startup."""
    app = Flask(__name__)
    CORS(app)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max upload

    svc = service or FinBERTService()
    news = news_aggregator or NewsAggregator()
    app.config["FINBERT_SERVICE"] = svc
    app.config["NEWS_AGGREGATOR"] = news

    @app.route("/", methods=["GET"])
    def index():
        if os.path.isfile(os.path.join(WEB_DIR, "index.html")):
            return send_from_directory(WEB_DIR, "index.html")
        return jsonify({"status": "ok", "message": "FinBERT API is running. Visit /api/docs"})

    @app.route("/", methods=["POST"])
    def legacy_score():
        """Backward-compatible endpoint matching original ProsusAI/finBERT main.py."""
        payload = request.get_json(silent=True) or {}
        text = payload.get("text")
        if not text or not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Missing or empty 'text' field in JSON body."}), 400
        records = svc.legacy_predict_records(text)
        return jsonify(records)

    @app.route("/api/health", methods=["GET"])
    def api_health():
        data = svc.health()
        data["news_sources"] = {
            "free_rss": ["Yahoo Finance", "Google News", "BBC Business", "CNBC Finance"],
            "eodhd_enabled": bool(news.eodhd_api_key),
        }
        data["presets"] = sorted(MARKET_PRESETS.keys())
        return jsonify(data)

    @app.route("/api/docs", methods=["GET"])
    def api_docs():
        return jsonify(
            {
                "name": "FinBERT 2026 Market Intelligence API",
                "model": svc.model_path,
                "endpoints": [
                    {"method": "GET", "path": "/", "description": "Interactive Web Dashboard"},
                    {
                        "method": "POST",
                        "path": "/",
                        "description": "Legacy FinBERT compatible endpoint: {'text': '...'}",
                    },
                    {"method": "GET", "path": "/api/health", "description": "GPU, latency & SHA-256 status"},
                    {
                        "method": "POST",
                        "path": "/api/analyze",
                        "description": "Deep sentiment + 512-token keyword compression: {'text': '...', 'mode': 'keyword_focus|keyword_only|full_sentences', 'max_tokens': 512}",
                    },
                    {
                        "method": "POST",
                        "path": "/api/analyze/keywords",
                        "description": "Dedicated financial keyword catcher & <=512 token sentiment distillation",
                    },
                    {
                        "method": "POST",
                        "path": "/api/analyze/url",
                        "description": "Fetch full text from any latest news URL, catch keywords & score <=512 tokens",
                    },
                    {
                        "method": "GET",
                        "path": "/api/market/latest-article",
                        "description": "Auto-fetch the freshest full article for a ticker/topic, catch keywords & score <=512 tokens",
                    },
                    {
                        "method": "POST",
                        "path": "/api/analyze/batch",
                        "description": "High-speed batch scoring: {'texts': ['...', '...']}",
                    },
                    {
                        "method": "POST",
                        "path": "/api/analyze/file",
                        "description": "Multipart upload (.txt, .csv, .pdf) financial document analyzer",
                    },
                    {
                        "method": "GET",
                        "path": "/api/market/news",
                        "description": "Live market news scanner (?query=NVDA&limit=15&half_life_hours=24&refresh=false)",
                    },
                    {
                        "method": "GET",
                        "path": "/api/market/macro",
                        "description": "Global macroeconomic sentiment pulse (BBC + CNBC + Google Finance)",
                    },
                    {
                        "method": "POST",
                        "path": "/api/portfolio/analyze",
                        "description": "Allocation-weighted portfolio sentiment matrix (auto-fetch live news or custom text)",
                    },
                    {
                        "method": "GET",
                        "path": "/api/verify/benchmark",
                        "description": "Run Ground-Truth benchmark (examples.csv + Financial PhraseBank), SHA-256 & 512-token self-test",
                    },
                    {
                        "method": "GET",
                        "path": "/api/verify/crosscheck",
                        "description": "Live cross-check vs Alternative.me Fear & Greed, Yahoo Finance real price & optional Alpha Vantage (?symbol=NVDA&av_key=...)",
                    },
                ],
            }
        )

    @app.route("/api/analyze", methods=["POST"])
    def api_analyze():
        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Please provide a non-empty 'text' string."}), 400
        max_length = payload.get("max_length")
        mode = str(payload.get("mode", "keyword_focus"))
        max_tokens = int(payload.get("max_tokens", 512))
        result = svc.analyze_text(text, max_length=max_length, mode=mode, max_tokens=max_tokens)
        return jsonify(result)

    @app.route("/api/analyze/keywords", methods=["POST"])
    def api_analyze_keywords():
        """Dedicated endpoint for catching financial keywords & scoring within exact <=512 tokens."""
        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Please provide a non-empty 'text' string."}), 400
        mode = str(payload.get("mode", "keyword_focus"))
        if mode not in {"keyword_focus", "keyword_only", "head_tail"}:
            mode = "keyword_focus"
        max_tokens = min(512, max(32, int(payload.get("max_tokens", 512))))
        result = svc.analyze_text(text, mode=mode, max_tokens=max_tokens)
        return jsonify(result)

    @app.route("/api/analyze/url", methods=["POST"])
    def api_analyze_url():
        """Fetch full text of a latest news article URL, catch financial keywords & score <=512 tokens."""
        payload = request.get_json(silent=True) or {}
        url = str(payload.get("url", "")).strip()
        if not url:
            return jsonify({"error": "Vui lòng nhập 'url' bài báo cần phân tích."}), 400
        mode = str(payload.get("mode", "keyword_focus"))
        max_tokens = min(512, max(32, int(payload.get("max_tokens", 512))))

        try:
            article = fetch_article_from_url(url)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 422

        analysis = svc.analyze_text(article["text"], mode=mode, max_tokens=max_tokens)
        analysis["article"] = {
            "url": article["url"],
            "domain": article["domain"],
            "title": article["title"],
            "published_at": article["published_at"],
            "age_hours": article["age_hours"],
            "word_count": article["word_count"],
            "paragraph_count": article["paragraph_count"],
        }
        return jsonify(analysis)

    @app.route("/api/market/latest-article", methods=["GET"])
    def api_market_latest_article():
        """Find the freshest accessible full news article for `query`, catch keywords & score <=512 tokens."""
        query = request.args.get("query", "NVDA").strip() or "NVDA"
        market = request.args.get("market", "auto").strip().lower()
        mode = request.args.get("mode", "keyword_focus").strip()
        max_tokens = min(512, max(32, request.args.get("max_tokens", default=512, type=int)))
        refresh = request.args.get("refresh", default="false").lower() in {"1", "true", "yes"}

        news_payload = news.fetch_market_news(
            query=query, limit=12, force_refresh=refresh, market=market
        )
        articles = news_payload.get("articles", [])
        if not articles:
            return jsonify({"error": f"Không tìm thấy bài báo mới nào cho '{query}'."}), 404

        # Prefer direct publisher links (Yahoo/BBC/CNBC) before Google News redirect wrappers
        candidates = sorted(
            articles,
            key=lambda a: (
                1 if "news.google.com" in (a.get("link") or "") else 0,
                a.get("age_hours") if a.get("age_hours") is not None else 1e9,
            ),
        )

        fetched = None
        for cand in candidates[:6]:
            link = cand.get("link", "")
            if not link:
                continue
            try:
                art = fetch_article_from_url(link, timeout=8.0)
                if art["word_count"] >= 60:
                    fetched = (cand, art)
                    break
            except Exception:
                continue

        if fetched:
            cand, art = fetched
            analysis = svc.analyze_text(art["text"], mode=mode, max_tokens=max_tokens)
            analysis["source_mode"] = "full_article"
            analysis["query"] = query
            analysis["article"] = {
                "url": art["url"],
                "domain": art["domain"],
                "title": art["title"] or cand["title"],
                "publisher": cand.get("publisher") or art["domain"],
                "published_at": art["published_at"] or cand.get("published_at"),
                "age_hours": art["age_hours"] if art["age_hours"] is not None else cand.get("age_hours"),
                "word_count": art["word_count"],
                "paragraph_count": art["paragraph_count"],
            }
            return jsonify(analysis)

        # Fallback: combine the freshest headlines + summaries into <=512 token keyword analysis
        combined = "\n".join(a["analysis_text"] for a in articles[:10])
        analysis = svc.analyze_text(combined, mode=mode, max_tokens=max_tokens)
        analysis["source_mode"] = "latest_headlines_digest"
        analysis["query"] = query
        analysis["article"] = {
            "url": articles[0].get("link", ""),
            "domain": articles[0].get("publisher", ""),
            "title": articles[0].get("title", query),
            "publisher": articles[0].get("publisher", ""),
            "published_at": articles[0].get("published_at"),
            "age_hours": articles[0].get("age_hours"),
            "word_count": len(combined.split()),
            "paragraph_count": min(10, len(articles)),
        }
        return jsonify(analysis)

    @app.route("/api/analyze/batch", methods=["POST"])
    def api_analyze_batch():
        payload = request.get_json(silent=True) or {}
        texts = payload.get("texts")
        if not isinstance(texts, list) or not texts:
            return jsonify({"error": "Please provide a non-empty 'texts' array."}), 400
        if len(texts) > 500:
            return jsonify({"error": "Batch size limit is 500 items per request."}), 400
        t0 = time.perf_counter()
        scored = svc.score_texts(texts, max_length=payload.get("max_length"))
        scores = [s["sentiment_score"] for s in scored]
        avg_score = float(np.mean(scores)) if scores else 0.0
        return jsonify(
            {
                "count": len(scored),
                "avg_sentiment_score": round(avg_score, 4),
                **score_to_market_gauge(avg_score),
                "dispersion": compute_dispersion_metrics(scores),
                "results": scored,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

    @app.route("/api/analyze/file", methods=["POST"])
    def api_analyze_file():
        if "file" not in request.files:
            return jsonify({"error": "Missing uploaded 'file' field."}), 400
        file_obj = request.files["file"]
        filename = file_obj.filename or "document.txt"
        ext = os.path.splitext(filename.lower())[1]
        if ext not in {".txt", ".csv", ".pdf", ".md"}:
            return jsonify({"error": f"Unsupported file type '{ext}'. Use .txt, .csv, .md, or .pdf."}), 400

        raw = file_obj.read()
        if not raw:
            return jsonify({"error": "Uploaded file is empty."}), 400

        try:
            text = extract_text_from_file(filename, raw)
        except Exception as exc:
            return jsonify({"error": f"Failed to parse file '{filename}': {exc}"}), 400

        if not text.strip():
            return jsonify({"error": f"No readable text found in '{filename}'."}), 400

        mode = request.form.get("mode", "keyword_focus")
        try:
            max_tokens = min(512, max(32, int(request.form.get("max_tokens", 512))))
        except ValueError:
            max_tokens = 512
        analysis = svc.analyze_text(text, mode=mode, max_tokens=max_tokens)
        analysis["filename"] = filename
        analysis["characters"] = len(text)
        return jsonify(analysis)

    @app.route("/api/market/news", methods=["GET"])
    def api_market_news():
        query = request.args.get("query", "NVDA").strip() or "NVDA"
        market = request.args.get("market", "auto").strip().lower()
        limit = min(40, max(1, request.args.get("limit", default=15, type=int)))
        half_life = max(1.0, min(720.0, request.args.get("half_life_hours", default=24.0, type=float)))
        refresh = request.args.get("refresh", default="false").lower() in {"1", "true", "yes"}

        news_payload = news.fetch_market_news(
            query=query, limit=limit, force_refresh=refresh, market=market
        )
        return jsonify(_score_articles(svc, news_payload, half_life_hours=half_life))

    @app.route("/api/market/macro", methods=["GET"])
    def api_market_macro():
        limit = min(40, max(1, request.args.get("limit", default=18, type=int)))
        half_life = max(1.0, min(720.0, request.args.get("half_life_hours", default=24.0, type=float)))
        refresh = request.args.get("refresh", default="false").lower() in {"1", "true", "yes"}

        news_payload = news.fetch_macro_pulse(limit=limit, force_refresh=refresh)
        return jsonify(_score_articles(svc, news_payload, half_life_hours=half_life))

    @app.route("/api/portfolio/analyze", methods=["POST"])
    def api_portfolio_analyze():
        """Analyze an investment portfolio with allocation weights & optional live news auto-fetch."""
        t0 = time.perf_counter()
        payload = request.get_json(silent=True) or {}
        holdings = payload.get("holdings")
        if not isinstance(holdings, list) or not holdings:
            return jsonify({"error": "Please provide a non-empty 'holdings' list."}), 400
        if len(holdings) > 25:
            return jsonify({"error": "Maximum 25 holdings per portfolio analysis request."}), 400

        limit_per_asset = min(15, max(3, int(payload.get("limit_per_asset", 8))))
        half_life = max(1.0, float(payload.get("half_life_hours", 24.0)))
        refresh = bool(payload.get("refresh", False))

        # Fetch live news concurrently for all auto_fetch items
        fetched_news: Dict[int, Dict[str, Any]] = {}
        auto_indices = [
            idx
            for idx, h in enumerate(holdings)
            if bool(h.get("auto_fetch", False)) or not str(h.get("text", "")).strip()
        ]
        if auto_indices:
            with ThreadPoolExecutor(max_workers=min(6, len(auto_indices))) as pool:
                futs = {
                    pool.submit(
                        news.fetch_market_news,
                        str(holdings[idx].get("symbol") or holdings[idx].get("name") or "SPY"),
                        limit_per_asset,
                        refresh,
                        str(holdings[idx].get("market") or payload.get("market") or "auto"),
                    ): idx
                    for idx in auto_indices
                }
                for fut in as_completed(futs):
                    idx = futs[fut]
                    try:
                        fetched_news[idx] = fut.result()
                    except Exception as exc:
                        logger.warning("Portfolio news fetch failed for idx %d: %s", idx, exc)
                        fetched_news[idx] = {"query": "", "articles": [], "sources_used": [], "raw_count": 0}

        items_out: List[Dict[str, Any]] = []
        raw_weights: List[float] = []
        asset_scores: List[float] = []

        for idx, h in enumerate(holdings):
            symbol = str(h.get("symbol") or h.get("name") or f"ASSET-{idx+1}").strip()
            weight = float(h.get("weight", 1.0))
            if weight <= 0:
                weight = 1.0
            custom_text = str(h.get("text", "")).strip()

            if custom_text and not bool(h.get("auto_fetch", False)):
                analyzed = svc.analyze_text(custom_text)
                summ = analyzed["summary"]
                score = summ["sentiment_score"]
                items_out.append(
                    {
                        "symbol": symbol,
                        "weight_input": weight,
                        "mode": "custom_text",
                        "item_count": summ["sentence_count"],
                        "prediction": summ["prediction"],
                        "sentiment_score": score,
                        "probabilities": summ["probabilities"],
                        "dispersion": summ["dispersion"],
                        **score_to_market_gauge(score),
                        "top_headlines": [
                            {
                                "title": s["sentence"][:160],
                                "prediction": s["prediction"],
                                "sentiment_score": s["sentiment_score"],
                                "link": "",
                            }
                            for s in analyzed["sentences"][:3]
                        ],
                    }
                )
            else:
                news_data = fetched_news.get(idx, {"query": symbol, "articles": [], "sources_used": [], "raw_count": 0})
                scored_news = _score_articles(svc, news_data, half_life_hours=half_life)
                summ = scored_news["summary"]
                score = summ["weighted_score"]
                items_out.append(
                    {
                        "symbol": symbol,
                        "weight_input": weight,
                        "mode": "live_news",
                        "sources": scored_news.get("sources_used", []),
                        "item_count": summ["article_count"],
                        "prediction": summ["prediction"],
                        "sentiment_score": score,
                        "probabilities": summ["probabilities"],
                        "dispersion": summ["dispersion"],
                        **score_to_market_gauge(score),
                        "top_headlines": [
                            {
                                "title": a["title"],
                                "prediction": a["prediction"],
                                "sentiment_score": a["sentiment_score"],
                                "age_hours": a["age_hours"],
                                "publisher": a["publisher"],
                                "link": a["link"],
                            }
                            for a in scored_news["articles"][:3]
                        ],
                    }
                )

            raw_weights.append(weight)
            asset_scores.append(score)

        total_w = sum(raw_weights) or 1.0
        for item, w in zip(items_out, raw_weights):
            item["weight_pct"] = round((w / total_w) * 100.0, 1)

        portfolio_score = float(np.average(asset_scores, weights=raw_weights))
        overall_gauge = score_to_market_gauge(portfolio_score)
        dispersion = compute_dispersion_metrics(asset_scores)

        best_asset = max(items_out, key=lambda x: x["sentiment_score"])
        worst_asset = min(items_out, key=lambda x: x["sentiment_score"])
        risk_alerts = [
            {
                "symbol": it["symbol"],
                "reason": (
                    "Strong negative sentiment pressure"
                    if it["sentiment_score"] <= -0.35
                    else "High headline polarization / event volatility"
                ),
                "sentiment_score": it["sentiment_score"],
                "dispersion": it["dispersion"]["std_dev"],
            }
            for it in items_out
            if it["sentiment_score"] <= -0.35 or it["dispersion"]["risk_level"] == "High"
        ]

        return jsonify(
            {
                "portfolio_summary": {
                    "asset_count": len(items_out),
                    "weighted_sentiment_score": round(portfolio_score, 4),
                    "simple_avg_score": round(float(np.mean(asset_scores)), 4),
                    **overall_gauge,
                    "dispersion": dispersion,
                    "top_bullish": {
                        "symbol": best_asset["symbol"],
                        "sentiment_score": best_asset["sentiment_score"],
                    },
                    "top_bearish": {
                        "symbol": worst_asset["symbol"],
                        "sentiment_score": worst_asset["sentiment_score"],
                    },
                    "risk_alerts": risk_alerts,
                },
                "holdings": items_out,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "disclaimer": "Informational portfolio sentiment analytics only — not investment advice.",
            }
        )

    @app.route("/api/verify/benchmark", methods=["GET"])
    def api_verify_benchmark():
        """Run Ground-Truth accuracy benchmark, SHA-256 check, canonical drift & 512-token self-test."""
        return jsonify(run_ground_truth_benchmark(svc, BASE_DIR))

    @app.route("/api/verify/crosscheck", methods=["GET"])
    def api_verify_crosscheck():
        """Cross-check FinBERT against live Alternative.me Fear & Greed, Yahoo Finance prices & optional Alpha Vantage."""
        symbol = request.args.get("symbol", "NVDA").strip() or "NVDA"
        av_key = request.args.get("av_key", "").strip()
        return jsonify(run_live_market_crosscheck(svc, news, symbol=symbol, alpha_vantage_key=av_key))

    return app


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    app = create_app()
    logger.info("Dashboard ready at http://127.0.0.1:%d/", port)
    app.run(host=host, port=port, debug=False, threaded=True)
