"""Automated test suite for FinBERT 2026 Market Intelligence."""

import io
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from finbert.engine import (
    FinBERTService,
    compute_dispersion_metrics,
    score_to_market_gauge,
    time_decay_weight,
)
from finbert.finbert import split_sentences
from finbert.keywords import compress_to_token_budget, count_model_tokens, extract_financial_keywords
from finbert.news import NewsAggregator, deduplicate_articles
from finbert.vietnamese import apply_vn_financial_glossary, is_vietnam_ticker, is_vietnamese
from main import create_app


@pytest.fixture(scope="module")
def service():
    return FinBERTService()


@pytest.fixture(scope="module")
def client(service):
    app = create_app(service=service, news_aggregator=NewsAggregator())
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_sentence_splitter_handles_financial_abbreviations():
    text = (
        "U.S. shares in Naspers Inc. surged 25% to $105.50 on Wednesday. "
        "Revenue hit EUR86.4m in Q3. Investors reacted positively!"
    )
    sents = split_sentences(text)
    assert len(sents) == 3
    assert "Naspers Inc." in sents[0]
    assert "EUR86.4m" in sents[1]


def test_time_decay_and_gauge_math():
    assert time_decay_weight(0, half_life_hours=24) == pytest.approx(1.0)
    assert time_decay_weight(24, half_life_hours=24) == pytest.approx(0.5, rel=1e-3)
    assert time_decay_weight(48, half_life_hours=24) == pytest.approx(0.25, rel=1e-3)

    bull = score_to_market_gauge(0.9)
    bear = score_to_market_gauge(-0.9)
    neu = score_to_market_gauge(0.0)
    assert bull["gauge"] == 95.0 and bull["zone"] == "Strong Bullish"
    assert bear["gauge"] == 5.0 and bear["zone"] == "Strong Bearish"
    assert neu["gauge"] == 50.0 and neu["zone"] == "Neutral"

    disp = compute_dispersion_metrics([0.9, -0.8, 0.85, -0.75])
    assert disp["risk_level"] == "High"


def test_news_deduplication():
    articles = [
        {"title": "Nvidia stock surges after record quarterly AI chip revenue", "age_hours": 1.0},
        {"title": "Nvidia stock surges after record quarterly AI chip revenue!", "age_hours": 2.0},
        {"title": "Nvidia stock surges following record quarterly AI chip revenue", "age_hours": 2.5},
        {"title": "Federal Reserve holds benchmark interest rates steady", "age_hours": 3.0},
    ]
    deduped = deduplicate_articles(articles)
    assert len(deduped) == 2


def test_model_integrity_and_core_predictions(service):
    health = service.health()
    assert health["status"] == "ok"
    assert health["integrity"]["verified"] is True

    scored = service.score_texts(
        [
            "The stock price surged today.",
            "Company reported massive losses and plunging revenue this quarter.",
            "The company will hold its annual shareholder meeting next Tuesday.",
        ]
    )
    assert scored[0]["prediction"] == "positive"
    assert scored[0]["sentiment_score"] == pytest.approx(0.9158, abs=0.015)
    assert scored[1]["prediction"] == "negative"
    assert scored[1]["sentiment_score"] < -0.5
    assert scored[2]["prediction"] == "neutral"


def test_legacy_post_endpoint_backward_compatible(client):
    resp = client.post("/", json={"text": "The stock price surged today."})
    assert resp.status_code == 200
    assert resp.is_json
    data = resp.get_json()
    assert isinstance(data, list) and len(data) == 1
    assert set(data[0].keys()) == {"sentence", "logit", "prediction", "sentiment_score"}
    assert data[0]["prediction"] == "positive"


def test_dashboard_and_health_routes(client):
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"FinBERT Market Intelligence" in r_home.data

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.get_json()
    assert h["integrity"]["verified"] is True

    r_docs = client.get("/api/docs")
    assert r_docs.status_code == 200


def test_analyze_and_file_upload_endpoints(client):
    resp = client.post(
        "/api/analyze",
        json={
            "text": "Quarterly operating profit jumped 22% year-over-year. "
            "However, management warned of slight margin pressure next quarter."
        },
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["summary"]["sentence_count"] == 2
    assert 0 <= body["summary"]["gauge"] <= 100

    # Test TXT file upload
    fake_file = (io.BytesIO(b"Operating profit rose strongly. Sales declined slightly."), "report.txt")
    resp_file = client.post(
        "/api/analyze/file",
        data={"file": fake_file},
        content_type="multipart/form-data",
    )
    assert resp_file.status_code == 200
    fbody = resp_file.get_json()
    assert fbody["filename"] == "report.txt"
    assert fbody["summary"]["sentence_count"] == 2


def test_portfolio_custom_and_live_news_endpoints(client):
    # Custom text portfolio test (deterministic, offline-safe)
    resp = client.post(
        "/api/portfolio/analyze",
        json={
            "holdings": [
                {
                    "symbol": "NVDA",
                    "weight": 60,
                    "auto_fetch": False,
                    "text": "Nvidia posted record AI chip revenue and raised full-year guidance.",
                },
                {
                    "symbol": "XYZ",
                    "weight": 40,
                    "auto_fetch": False,
                    "text": "XYZ Corp suffered severe losses and cut its annual dividend.",
                },
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["portfolio_summary"]["asset_count"] == 2
    assert data["holdings"][0]["weight_pct"] == 60.0
    assert data["holdings"][0]["prediction"] == "positive"
    assert data["holdings"][1]["prediction"] == "negative"

    # Live market news scan test (real RSS feed)
    r_mkt = client.get("/api/market/news?query=NVDA&limit=6")
    assert r_mkt.status_code == 200
    mdata = r_mkt.get_json()
    assert mdata["summary"]["article_count"] > 0
    assert 0 <= mdata["summary"]["gauge"] <= 100


def test_long_650_word_document_keyword_compression_under_512_tokens(service, client):
    # Build a ~660-word financial article containing neutral filler + strong bullish thesis & metrics
    filler = (
        "The regional administrative office in Austin hosted an annual staff seminar with routine "
        "facility updates, cafeteria menu surveys, and standard workspace orientation schedules. "
        "Local parking permits and badge renewals proceeded according to the usual calendar. "
    ) * 18  # ~576 words of neutral corporate filler

    long_bullish_doc = (
        "Global semiconductor leader Apex Corp. reported record revenue of $38.4 billion in Q3, "
        "surging 28% YoY and beating Wall Street expectations. Operating profit jumped 31% while "
        "gross margin expanded by 190 bps on strong demand for AI chips. "
        + filler
        + "Management raised guidance by $4.5 billion and announced a $15 billion share buyback "
        "and a 12% dividend hike, driving shares higher as multiple analysts issued upgrades."
    )

    assert len(long_bullish_doc.split()) > 600
    orig_tokens = count_model_tokens(long_bullish_doc, service.tokenizer)
    assert orig_tokens > 512

    # 1. Test keyword_focus mode via API
    r1 = client.post(
        "/api/analyze/keywords",
        json={"text": long_bullish_doc, "mode": "keyword_focus", "max_tokens": 512},
    )
    assert r1.status_code == 200
    d1 = r1.get_json()
    assert d1["token_budget"]["was_compressed"] is True
    assert d1["token_budget"]["original_tokens"] > 512
    assert d1["token_budget"]["compressed_tokens"] <= 512
    assert d1["keywords"]["total_caught"] >= 15
    assert len(d1["keywords"]["bullish"]) >= 5
    assert len(d1["keywords"]["metrics"]) >= 4
    assert d1["summary"]["prediction"] == "positive"
    assert d1["summary"]["sentiment_score"] > 0.5

    # 2. Test keyword_only mode via API
    r2 = client.post(
        "/api/analyze/keywords",
        json={"text": long_bullish_doc, "mode": "keyword_only", "max_tokens": 512},
    )
    assert r2.status_code == 200
    d2 = r2.get_json()
    assert d2["token_budget"]["compressed_tokens"] <= 512
    assert d2["summary"]["prediction"] == "positive"


def test_negation_preservation_in_long_bearish_document(service, client):
    filler = (
        "Regional branch managers met on Tuesday to review standard administrative checklists, "
        "office lease renewals, and annual compliance documentation across regional sites. "
    ) * 20

    long_bearish_doc = (
        "Retail group Beta Holdings did not beat expectations and failed to deliver revenue growth "
        "in Q4 as operating profit plunged 34% amid weak demand and tariff headwinds. "
        + filler
        + "Management issued a profit warning and cut guidance sharply due to margin pressure, "
        "rising debt, and widespread layoffs, sending the stock tumbling."
    )

    r = client.post(
        "/api/analyze/keywords",
        json={"text": long_bearish_doc, "mode": "keyword_focus", "max_tokens": 512},
    )
    assert r.status_code == 200
    data = r.get_json()
    assert data["token_budget"]["original_tokens"] > 512
    assert data["token_budget"]["compressed_tokens"] <= 512
    assert data["keywords"]["negations_detected"] >= 2
    assert data["summary"]["prediction"] == "negative"
    assert data["summary"]["sentiment_score"] < -0.5


def test_latest_news_keywords_and_url_ssrf_guard(client):
    # Live market news must include recency-weighted latest_keywords + <=512 token digest
    r = client.get("/api/market/news?query=AAPL&limit=6")
    assert r.status_code == 200
    body = r.get_json()
    assert "latest_keywords" in body
    lkw = body["latest_keywords"]
    assert lkw["token_budget"]["compressed_tokens"] <= 512
    assert isinstance(lkw["top_keywords"], list)
    assert lkw["digest_verdict"] is not None
    assert "keywords" in body["articles"][0]

    # Auto latest article endpoint works for AAPL
    r_latest = client.get("/api/market/latest-article?query=AAPL&max_tokens=512")
    assert r_latest.status_code == 200
    ldata = r_latest.get_json()
    assert ldata["token_budget"]["compressed_tokens"] <= 512
    assert ldata["article"]["title"]

    # SSRF guard blocks localhost/private URLs
    r_bad = client.post("/api/analyze/url", json={"url": "http://127.0.0.1:8080/api/health"})
    assert r_bad.status_code == 400


def test_verification_benchmark_and_live_crosscheck_endpoints(client):
    r_bench = client.get("/api/verify/benchmark")
    assert r_bench.status_code == 200
    b = r_bench.get_json()
    assert b["overall_passed"] is True
    assert b["metrics"]["examples_csv_total"] == 6
    assert b["metrics"]["examples_csv_matches"] == 6
    assert b["metrics"]["accuracy_pct"] >= 85.0
    assert b["canonical_check"]["passed"] is True
    assert b["keyword_512_selftest"]["passed"] is True

    r_xc = client.get("/api/verify/crosscheck?symbol=NVDA")
    assert r_xc.status_code == 200
    xc = r_xc.get_json()
    assert xc["symbol"] == "NVDA"
    assert xc["crypto_fng_crosscheck"]["alternative_me"]["status"] == "ok"
    assert xc["price_crosscheck"]["market_data"]["status"] == "ok"


def test_vietnamese_glossary_and_auto_translation_scoring(client):
    assert is_vietnamese("Cổ phiếu FPT tăng trần sau khi báo lãi kỷ lục.") is True
    assert is_vietnamese("Apple revenue beat expectations.") is False
    assert is_vietnam_ticker("FPT") is True
    assert is_vietnam_ticker("HPG") is True
    assert is_vietnam_ticker("NVDA") is False

    norm, idioms = apply_vn_financial_glossary("Khối ngoại mua ròng mạnh giúp cổ phiếu tăng trần.")
    assert len(idioms) >= 2
    assert "upper price limit" in norm

    # Bullish Vietnamese financial news -> auto-translated -> positive FinBERT verdict
    r_pos = client.post(
        "/api/analyze",
        json={"text": "Lợi nhuận quý 3 của FPT báo lãi kỷ lục tăng 25%, khối ngoại mua ròng mạnh giúp cổ phiếu tăng trần."},
    )
    assert r_pos.status_code == 200
    dp = r_pos.get_json()
    assert dp["translation"]["was_translated"] is True
    assert dp["summary"]["prediction"] == "positive"
    assert dp["summary"]["sentiment_score"] > 0.6

    # Bearish Vietnamese financial news -> auto-translated -> negative FinBERT verdict
    r_neg = client.post(
        "/api/analyze",
        json={"text": "Cổ phiếu bất động sản nằm sàn do bán tháo, chậm trả trái phiếu và nợ xấu tăng mạnh."},
    )
    assert r_neg.status_code == 200
    dn = r_neg.get_json()
    assert dn["translation"]["was_translated"] is True
    assert dn["summary"]["prediction"] == "negative"
    assert dn["summary"]["sentiment_score"] < -0.5


def test_live_vietnam_stock_news_and_price_crosscheck(client):
    r_vn = client.get("/api/market/news?query=FPT&market=vn&limit=5")
    assert r_vn.status_code == 200
    v = r_vn.get_json()
    assert v["market"] == "vn"
    assert v["summary"]["article_count"] > 0
    assert "latest_keywords" in v

    r_xc = client.get("/api/verify/crosscheck?symbol=FPT")
    assert r_xc.status_code == 200
    xc = r_xc.get_json()
    assert xc["price_crosscheck"]["market_data"]["status"] == "ok"
    assert xc["price_crosscheck"]["market_data"]["symbol"] == "FPT.VN"
