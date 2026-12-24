"""Verification, Ground-Truth Benchmark & External Live Market Cross-Check for FinBERT.

Provides 3 independent layers of proof that the system is running accurately:
1. Ground-Truth Academic Benchmark: ProsusAI's official `examples.csv` + Financial PhraseBank
   & negation-trap golden suite (Accuracy, Macro-F1, Per-class P/R/F1, 3x3 Confusion Matrix).
2. Technical Authenticity Audit: SHA-256 checksum vs Hugging Face Hub, canonical numerical drift
   on reference sentence, and 512-token keyword compression end-to-end self-test.
3. Live External Market Cross-Check:
   - Alternative.me Crypto Fear & Greed Index (0-100, free, no key) vs FinBERT BTC Gauge
   - Yahoo Finance Live Price & 5-Day Momentum (free, no key) vs FinBERT Ticker Gauge
   - Alpha Vantage News Sentiment API (optional free key) vs FinBERT Ticker Gauge
"""

from __future__ import annotations

import csv
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

import httpx
import numpy as np

from finbert.engine import FinBERTService, score_to_market_gauge, time_decay_weight
from finbert.news import DEFAULT_HEADERS, MARKET_PRESETS, NewsAggregator
from finbert.vietnamese import get_vietnam_stock_info, is_vietnam_ticker

logger = logging.getLogger(__name__)

# Official Hugging Face ProsusAI/finbert reference output on "The stock price surged today."
CANONICAL_SENTENCE = "The stock price surged today."
CANONICAL_REF_SCORE = 0.915734
CANONICAL_REF_PROBS = {"positive": 0.932361, "negative": 0.016626, "neutral": 0.051013}

# Published FinBERT paper benchmarks (Araci, 2019 - arXiv:1908.10063)
PAPER_BENCHMARK = {
    "paper": "Araci (2019), FinBERT: Financial Sentiment Analysis with Pre-trained Language Models (arXiv:1908.10063)",
    "dataset": "Financial PhraseBank (Malo et al., 2014)",
    "all_agree_accuracy_pct": 97.0,
    "full_dataset_accuracy_pct": 86.0,
    "full_dataset_macro_f1": 0.84,
}

# Curated Financial PhraseBank & hard financial-logic golden test cases
GOLDEN_CASES: List[Dict[str, str]] = [
    {
        "source": "PhraseBank-Style (Bullish)",
        "sentence": "Net sales increased by 18.5% year-on-year to EUR 142 million while operating profit rose sharply.",
        "expected": "positive",
    },
    {
        "source": "PhraseBank-Style (Bullish)",
        "sentence": "The company raised its full-year earnings guidance after beating Wall Street consensus estimates.",
        "expected": "positive",
    },
    {
        "source": "PhraseBank-Style (Bullish)",
        "sentence": "Strong enterprise demand for AI data center chips drove gross margin expansion of 210 basis points.",
        "expected": "positive",
    },
    {
        "source": "Negation/Contrast Trap (Bullish)",
        "sentence": "Despite higher marketing costs, quarterly operating profit surged 24% to an all-time high.",
        "expected": "positive",
    },
    {
        "source": "PhraseBank-Style (Bearish)",
        "sentence": "Operating profit fell sharply to EUR 1.2 million from EUR 8.5 million in the prior year period.",
        "expected": "negative",
    },
    {
        "source": "PhraseBank-Style (Bearish)",
        "sentence": "The retailer issued a profit warning and announced 1,200 layoffs amid declining consumer demand.",
        "expected": "negative",
    },
    {
        "source": "PhraseBank-Style (Bearish)",
        "sentence": "Quarterly revenue missed analyst expectations as supply chain disruptions and tariffs pressured margins.",
        "expected": "negative",
    },
    {
        "source": "Negation/Contrast Trap (Bearish)",
        "sentence": "The company did not meet quarterly revenue estimates and cut its annual dividend payout.",
        "expected": "negative",
    },
    {
        "source": "PhraseBank-Style (Neutral)",
        "sentence": "The annual general meeting of shareholders will be held on April 15 in Helsinki.",
        "expected": "neutral",
    },
    {
        "source": "PhraseBank-Style (Neutral)",
        "sentence": "The company employs approximately 3,400 people across twelve manufacturing sites in Europe.",
        "expected": "neutral",
    },
    {
        "source": "PhraseBank-Style (Neutral)",
        "sentence": "The central bank left its benchmark policy interest rate unchanged at its scheduled meeting.",
        "expected": "neutral",
    },
    {
        "source": "PhraseBank-Style (Neutral)",
        "sentence": "Board members appointed Jane Doe as Chief Financial Officer effective next Monday.",
        "expected": "neutral",
    },
]

LABELS = ["positive", "negative", "neutral"]


def _load_examples_csv(repo_root: str) -> List[Dict[str, str]]:
    """Load ProsusAI's official `examples.csv` labeled sentences if present."""
    csv_path = os.path.join(repo_root, "examples.csv")
    rows: List[Dict[str, str]] = []
    if not os.path.isfile(csv_path):
        return rows
    try:
        with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sent = (row.get("sentence") or "").strip()
                lbl = (row.get("sentiment") or "").strip().lower()
                if sent and lbl in LABELS:
                    rows.append(
                        {
                            "source": "ProsusAI examples.csv (Gốc)",
                            "sentence": sent,
                            "expected": lbl,
                        }
                    )
    except Exception as exc:
        logger.warning("Failed reading examples.csv: %s", exc)
    return rows


def _classification_metrics(
    y_true: List[str], y_pred: List[str]
) -> Tuple[float, Dict[str, Dict[str, float]], Dict[str, Dict[str, int]]]:
    """Compute Macro-F1, per-class precision/recall/F1, and 3x3 confusion matrix."""
    matrix = {actual: {pred: 0 for pred in LABELS} for actual in LABELS}
    for t, p in zip(y_true, y_pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    for lbl in LABELS:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[other][lbl] for other in LABELS if other != lbl)
        fn = sum(matrix[lbl][other] for other in LABELS if other != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }
        if (tp + fn) > 0:
            f1s.append(f1)

    macro_f1 = round(float(np.mean(f1s)) if f1s else 0.0, 4)
    return macro_f1, per_class, matrix


def run_ground_truth_benchmark(service: FinBERTService, repo_root: str) -> Dict[str, Any]:
    """Run full Ground-Truth Benchmark + Integrity & 512-Token Self-Test."""
    t0 = time.perf_counter()

    official_rows = _load_examples_csv(repo_root)
    all_cases = official_rows + GOLDEN_CASES
    sentences = [c["sentence"] for c in all_cases]
    scored = service.score_texts(sentences)

    items: List[Dict[str, Any]] = []
    y_true: List[str] = []
    y_pred: List[str] = []
    official_correct = 0

    for idx, (case, res) in enumerate(zip(all_cases, scored)):
        exp = case["expected"]
        pred = res["prediction"]
        matched = pred == exp
        y_true.append(exp)
        y_pred.append(pred)
        if idx < len(official_rows) and matched:
            official_correct += 1
        items.append(
            {
                "source": case["source"],
                "sentence": case["sentence"],
                "expected": exp,
                "predicted": pred,
                "matched": matched,
                "confidence": res["confidence"],
                "sentiment_score": res["sentiment_score"],
                "probabilities": res["probabilities"],
            }
        )

    exact_matches = sum(1 for it in items if it["matched"])
    total = len(items)
    accuracy_pct = round((exact_matches / max(1, total)) * 100.0, 1)
    official_acc_pct = (
        round((official_correct / len(official_rows)) * 100.0, 1) if official_rows else None
    )
    macro_f1, per_class, confusion = _classification_metrics(y_true, y_pred)

    # Layer 2A: Canonical numerical drift check vs Hugging Face published ProsusAI/finbert
    canon_res = service.score_texts([CANONICAL_SENTENCE])[0]
    drift = round(abs(canon_res["sentiment_score"] - CANONICAL_REF_SCORE), 6)
    canonical_check = {
        "sentence": CANONICAL_SENTENCE,
        "reference_score": CANONICAL_REF_SCORE,
        "actual_score": canon_res["sentiment_score"],
        "abs_drift": drift,
        "tolerance": 0.015,
        "passed": drift <= 0.015 and canon_res["prediction"] == "positive",
    }

    # Layer 2B: 512-Token Keyword Compression Self-Test (>600 words with boilerplate)
    filler = (
        "Regional office coordinators reviewed standard seating charts and routine building access badges. "
    ) * 45
    long_sample = (
        "Apex Technologies delivered record revenue of $38.4 billion in Q3, surging 28% YoY "
        "and beating consensus estimates. "
        + filler
        + "Management raised full-year guidance and authorized a $10 billion share buyback."
    )
    long_eval = service.analyze_text(long_sample, mode="keyword_focus", max_tokens=512)
    tb = long_eval["token_budget"]
    keyword_selftest = {
        "original_words": tb["original_words"],
        "original_tokens": tb["original_tokens"],
        "compressed_tokens": tb["compressed_tokens"],
        "max_tokens": tb["max_tokens"],
        "keywords_caught": long_eval["keywords"]["total_caught"],
        "prediction": long_eval["summary"]["prediction"],
        "sentiment_score": long_eval["summary"]["sentiment_score"],
        "passed": (
            tb["original_tokens"] > 512
            and tb["compressed_tokens"] <= 512
            and long_eval["summary"]["prediction"] == "positive"
            and long_eval["summary"]["sentiment_score"] > 0.5
        ),
    }

    health = service.health()
    sha_ok = bool(health["integrity"].get("verified"))
    overall_passed = (
        sha_ok
        and canonical_check["passed"]
        and keyword_selftest["passed"]
        and accuracy_pct >= 85.0
    )

    return {
        "overall_passed": overall_passed,
        "verdict": "PASS — Hệ thống chạy chuẩn xác theo bản gốc FinBERT" if overall_passed else "WARNING — Cần kiểm tra chi tiết bên dưới",
        "metrics": {
            "total_cases": total,
            "exact_matches": exact_matches,
            "accuracy_pct": accuracy_pct,
            "macro_f1": macro_f1,
            "examples_csv_matches": official_correct,
            "examples_csv_total": len(official_rows),
            "examples_csv_accuracy_pct": official_acc_pct,
            "per_class": per_class,
            "confusion_matrix": confusion,
        },
        "paper_reference": PAPER_BENCHMARK,
        "integrity": health["integrity"],
        "device": {
            "device": health["device"],
            "device_name": health["device_name"],
            "fp16": health["fp16"],
        },
        "canonical_check": canonical_check,
        "keyword_512_selftest": keyword_selftest,
        "items": items,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _fetch_alternative_me_fng(timeout: float = 8.0) -> Dict[str, Any]:
    """Fetch live Crypto Fear & Greed Index (0-100) from Alternative.me (100% free, no key)."""
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=DEFAULT_HEADERS) as client:
            resp = client.get("https://api.alternative.me/fng/?limit=7")
            if resp.status_code != 200:
                return {"status": "error", "error": f"HTTP {resp.status_code}"}
            data = resp.json().get("data", [])
            if not data:
                return {"status": "error", "error": "Empty data"}
            latest = data[0]
            val = int(latest["value"])
            prev = int(data[1]["value"]) if len(data) > 1 else val
            history = [int(d["value"]) for d in reversed(data)]
            return {
                "status": "ok",
                "source": "Alternative.me Crypto Fear & Greed",
                "url": "https://alternative.me/crypto/fear-and-greed-index/",
                "value": val,
                "classification": latest.get("value_classification", ""),
                "delta_1d": val - prev,
                "history_7d": history,
            }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def _resolve_yahoo_chart_symbol(query: str) -> str:
    upper = (query or "NVDA").strip().upper()
    if is_vietnam_ticker(upper):
        vn_yahoo = get_vietnam_stock_info(upper).get("yahoo")
        if vn_yahoo:
            return vn_yahoo
    preset = MARKET_PRESETS.get(upper)
    if preset and preset.get("yahoo"):
        return preset["yahoo"]
    if upper in {"VNINDEX", "VN-INDEX"}:
        return "VNM"
    if upper == "FED":
        return "^GSPC"
    return upper


def _fetch_yahoo_price_momentum(query: str, timeout: float = 8.0) -> Dict[str, Any]:
    """Fetch real-time market price & 1D/5D % return from Yahoo Finance Chart API (free, no key)."""
    symbol = _resolve_yahoo_chart_symbol(query)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(symbol)}?range=5d&interval=1d"
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=DEFAULT_HEADERS) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return {"status": "unavailable", "symbol": symbol, "error": f"HTTP {resp.status_code}"}
            payload = resp.json()
            results = payload.get("chart", {}).get("result") or []
            if not results:
                return {"status": "unavailable", "symbol": symbol, "error": "Ticker not found on Yahoo Finance"}

            res0 = results[0]
            meta = res0.get("meta", {})
            closes = [
                float(c)
                for c in (res0.get("indicators", {}).get("quote", [{}])[0].get("close") or [])
                if c is not None
            ]
            price = meta.get("regularMarketPrice") or (closes[-1] if closes else None)
            prev_close = meta.get("chartPreviousClose") or (closes[0] if closes else None)
            if price is None:
                return {"status": "unavailable", "symbol": symbol, "error": "No price data"}

            price = float(price)
            change_5d_pct = (
                round(((price - float(prev_close)) / float(prev_close)) * 100.0, 2)
                if prev_close and float(prev_close) > 0
                else 0.0
            )
            if len(closes) >= 2 and closes[-2] > 0:
                change_1d_pct = round(((closes[-1] - closes[-2]) / closes[-2]) * 100.0, 2)
            else:
                change_1d_pct = change_5d_pct

            if change_5d_pct >= 1.2:
                price_trend = "Bullish"
                price_trend_vi = "Tăng giá"
            elif change_5d_pct <= -1.2:
                price_trend = "Bearish"
                price_trend_vi = "Giảm giá"
            else:
                price_trend = "Neutral"
                price_trend_vi = "Đi ngang"

            return {
                "status": "ok",
                "source": "Yahoo Finance Live Chart",
                "symbol": meta.get("symbol", symbol),
                "currency": meta.get("currency", "USD"),
                "price": round(price, 2),
                "change_1d_pct": change_1d_pct,
                "change_5d_pct": change_5d_pct,
                "price_trend": price_trend,
                "price_trend_vi": price_trend_vi,
                "closes_5d": [round(c, 2) for c in closes],
            }
    except Exception as exc:
        return {"status": "unavailable", "symbol": symbol, "error": str(exc)}


def _fetch_alpha_vantage_sentiment(symbol: str, api_key: str, timeout: float = 10.0) -> Dict[str, Any]:
    """Optional external AI sentiment cross-check via Alpha Vantage NEWS_SENTIMENT (free key: 25 req/day)."""
    key = (api_key or "").strip()
    if not key:
        return {
            "status": "not_configured",
            "source": "Alpha Vantage News Sentiment",
            "setup_url": "https://www.alphavantage.co/support/#api-key",
            "note": "Tùy chọn: Lấy key miễn phí (25 lượt/ngày) để đối chiếu thêm AI thứ 2.",
        }

    av_ticker = symbol.upper().replace("-USD", "")
    if av_ticker in {"BTC", "ETH"}:
        av_ticker = f"CRYPTO:{av_ticker}"

    url = (
        f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT"
        f"&tickers={quote_plus(av_ticker)}&limit=20&apikey={quote_plus(key)}"
    )
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=DEFAULT_HEADERS) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return {"status": "error", "error": f"HTTP {resp.status_code}"}
            data = resp.json()
            if "Information" in data or "Note" in data:
                return {"status": "rate_limited", "error": data.get("Information") or data.get("Note")}
            feed = data.get("feed") or []
            if not feed:
                return {"status": "empty", "error": f"Không có bài viết Alpha Vantage cho {av_ticker}"}

            scores: List[float] = []
            for item in feed[:20]:
                ts = None
                for t_info in item.get("ticker_sentiment") or []:
                    if t_info.get("ticker", "").upper() == av_ticker.upper():
                        ts = float(t_info.get("ticker_sentiment_score", 0.0))
                        break
                if ts is None:
                    ts = float(item.get("overall_sentiment_score", 0.0))
                scores.append(ts)

            avg_score = float(np.mean(scores))
            # Alpha Vantage scores typically live in [-0.5, +0.5]; normalize smoothly to [0, 100]
            gauge = round(max(0.0, min(100.0, (avg_score + 0.5) * 100.0)), 1)
            label = "Bullish" if avg_score >= 0.15 else ("Bearish" if avg_score <= -0.15 else "Neutral")
            return {
                "status": "ok",
                "source": "Alpha Vantage News Sentiment AI",
                "ticker": av_ticker,
                "article_count": len(scores),
                "raw_score": round(avg_score, 4),
                "gauge": gauge,
                "label": label,
            }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def _score_live_query_gauge(
    service: FinBERTService, news: NewsAggregator, query: str, limit: int = 10
) -> Dict[str, Any]:
    """Quick time-decay FinBERT gauge calculation for a ticker/topic."""
    payload = news.fetch_market_news(query=query, limit=limit, force_refresh=False)
    articles = payload.get("articles", [])
    if not articles:
        return {
            "query": query,
            "article_count": 0,
            "weighted_score": 0.0,
            "sources": [],
            **score_to_market_gauge(0.0),
        }

    scored = service.score_texts([a["analysis_text"] for a in articles])
    weights = [time_decay_weight(a.get("age_hours"), 24.0) for a in articles]
    scores = [s["sentiment_score"] for s in scored]
    w_score = float(np.average(scores, weights=weights)) if sum(weights) > 0 else float(np.mean(scores))
    return {
        "query": query,
        "article_count": len(articles),
        "weighted_score": round(w_score, 4),
        "sources": payload.get("sources_used", []),
        **score_to_market_gauge(w_score),
    }


def _compare_alignment(gauge_a: float, gauge_b: float) -> Dict[str, Any]:
    delta = round(abs(float(gauge_a) - float(gauge_b)), 1)
    if delta <= 15:
        status, label_vi = "aligned", "Đồng thuận cao"
    elif delta <= 30:
        status, label_vi = "moderate", "Tương đối khớp / Lệch nhẹ"
    else:
        status, label_vi = "divergent", "Phân kỳ (Tin tức đang lệch pha chỉ số)"
    return {"delta_points": delta, "status": status, "label_vi": label_vi}


def _compare_sentiment_vs_price(finbert_zone: str, price_trend: str) -> Dict[str, str]:
    fb_dir = "Bullish" if "Bullish" in finbert_zone else ("Bearish" if "Bearish" in finbert_zone else "Neutral")
    if fb_dir == "Neutral" or price_trend == "Neutral":
        return {"status": "neutral", "label_vi": "Trung lập / Chờ tín hiệu xác nhận"}
    if fb_dir == price_trend:
        return {"status": "aligned", "label_vi": "Đồng pha (Tin tức & Giá cùng chiều)"}
    return {
        "status": "divergent",
        "label_vi": "Phân kỳ Tin tức vs Giá (Thị trường đã chiết khấu trước hoặc sắp đảo chiều)",
    }


def run_live_market_crosscheck(
    service: FinBERTService,
    news: NewsAggregator,
    symbol: str = "NVDA",
    alpha_vantage_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Cross-check FinBERT against live external market indices, real prices & optional 2nd AI."""
    t0 = time.perf_counter()
    clean_sym = (symbol or "NVDA").strip().upper()
    av_key = (alpha_vantage_key or os.environ.get("ALPHAVANTAGE_API_KEY", "")).strip()

    with ThreadPoolExecutor(max_workers=5) as pool:
        fut_fng = pool.submit(_fetch_alternative_me_fng)
        fut_price = pool.submit(_fetch_yahoo_price_momentum, clean_sym)
        fut_av = pool.submit(_fetch_alpha_vantage_sentiment, clean_sym, av_key)
        fut_fb_sym = pool.submit(_score_live_query_gauge, service, news, clean_sym, 10)
        fut_fb_btc = (
            fut_fb_sym
            if clean_sym in {"BTC", "BTC-USD", "BITCOIN"}
            else pool.submit(_score_live_query_gauge, service, news, "BTC", 10)
        )

        fng = fut_fng.result()
        price = fut_price.result()
        av = fut_av.result()
        fb_sym = fut_fb_sym.result()
        fb_btc = fut_fb_btc.result()

    crypto_alignment = (
        _compare_alignment(fb_btc["gauge"], fng["value"]) if fng.get("status") == "ok" else None
    )
    price_alignment = (
        _compare_sentiment_vs_price(fb_sym["zone"], price["price_trend"])
        if price.get("status") == "ok"
        else None
    )
    av_alignment = (
        _compare_alignment(fb_sym["gauge"], av["gauge"]) if av.get("status") == "ok" else None
    )

    return {
        "symbol": clean_sym,
        "finbert_ticker": fb_sym,
        "price_crosscheck": {
            "market_data": price,
            "alignment": price_alignment,
        },
        "crypto_fng_crosscheck": {
            "finbert_btc": fb_btc,
            "alternative_me": fng,
            "alignment": crypto_alignment,
        },
        "alpha_vantage_crosscheck": {
            "external_ai": av,
            "alignment": av_alignment,
        },
        "manual_references": [
            {
                "name": "CNN Fear & Greed Index (Chứng khoán Mỹ)",
                "url": "https://edition.cnn.com/markets/fear-and-greed",
            },
            {
                "name": "Alternative.me Crypto Fear & Greed",
                "url": "https://alternative.me/crypto/fear-and-greed-index/",
            },
            {
                "name": "Hugging Face ProsusAI/finbert SHA-256",
                "url": "https://huggingface.co/ProsusAI/finbert/blob/main/model.safetensors",
            },
            {
                "name": "Bài báo gốc FinBERT (Araci, 2019)",
                "url": "https://arxiv.org/abs/1908.10063",
            },
        ],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
