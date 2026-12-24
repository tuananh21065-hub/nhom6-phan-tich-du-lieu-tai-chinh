"""Streamlit views over the Equara streaming SQLite output."""

import asyncio
from contextlib import closing, contextmanager
import csv
from datetime import datetime, timedelta, timezone
from html import escape
from io import StringIO
import logging
import os
from pathlib import Path
import sqlite3
from threading import BoundedSemaphore
from urllib.parse import urlsplit

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from backend.providers.transformers_local import TransformersLocalFinBERT
from collectors import AssetNewsSourceError, CRYPTO, GLOBAL_TOPICS, STOCKS, analyze_asset_news, analyze_global_news


PROJECT_DIR = Path(__file__).resolve().parent
APP_NAME = "Nhịp Tài Chính"
load_dotenv(PROJECT_DIR / ".env")
MODE = os.getenv("EQUARA_MODE", "replay").strip().lower()
if MODE not in {"live", "replay"}:
    MODE = "replay"

DB_PATH = Path(os.getenv("EQUARA_DB_PATH") or PROJECT_DIR / "data" / f"{MODE}.sqlite3")
VIETNAM_TZ = timezone(timedelta(hours=7))
WATCHLIST = (*STOCKS, *CRYPTO)
ALL_TOPICS = "all"
TOPIC_LABELS = {ALL_TOPICS: "Tất cả chủ đề", **GLOBAL_TOPICS}
SOURCE_NAMES = {
    "stocks": "Cổ phiếu Mỹ",
    "crypto": "Crypto",
    "asset_news": "Tin theo tài sản",
    "global_news": "Tin toàn cầu",
}
LABELS = {
    "positive": "Tích cực",
    "neutral": "Trung lập",
    "negative": "Tiêu cực",
}
PERIODS = {"24 giờ": 1, "7 ngày": 7, "Tất cả": None}
ASSET_PERIODS = {"24 giờ": 1, "3 ngày": 3, "7 ngày": 7, "Tất cả": None}
SENTIMENT_FORMULA = "Điểm mỗi bài = P(tích cực) − P(tiêu cực)."
log = logging.getLogger(__name__)


STYLES = """
<style>
  .stApp { background: #0b1320; color: #edf4f8; }
  .stApp header[data-testid="stHeader"] { background: transparent; }
  .block-container { padding-top: 2.25rem; max-width: 1330px; }
  .stApp h1, .stApp h2, .stApp h3 { color: #edf4f8; letter-spacing: -.025em; }
  .stApp [data-testid="stCaptionContainer"] p { color: #a3b7c8; }
  .stApp [role="tablist"] { gap: 1.25rem; border-bottom: 1px solid #26364a; }
  .stApp [role="tab"] p { color: #a3b7c8; font-weight: 600; }
  .stApp [role="tab"][aria-selected="true"] p { color: #72e5cc; }
  .stApp [data-baseweb="tab-highlight"] { background: #61d8bb; }
  .stApp [data-testid="stWidgetLabel"] p { color: #b4cad9; font-weight: 600; }
  .stApp [data-baseweb="select"] > div { background: #142134; color: #edf4f8; }
  .stApp [data-testid="stExpander"] details { border-color: #26364a; }
  .stApp [data-testid="stExpander"] summary { color: #c6d7e6; }
  .eq-header { display: flex; align-items: center; justify-content: space-between; gap: 1rem;
               padding: 0 0 .65rem; }
  .eq-header h1 { font-size: clamp(2.15rem,4.5vw,3.4rem); margin: 0; padding: 0; }
  .eq-header p { margin: .35rem 0 0; color: #a3b7c8; }
  .eq-mode { flex-shrink: 0; align-self: flex-start; border: 1px solid #42546a;
             border-radius: 6px; color: #c6d7e6; font-size: .8rem; font-weight: 650;
             padding: .38rem .7rem; margin-top: .45rem; }
  .eq-mode.live { color: #72e5cc; border-color: #397a70; }
  .eq-mode.replay { color: #ffcf85; border-color: #765e42; }
  .eq-stat { background: #111e30; border: 1px solid #26364a; border-radius: 10px;
             min-height: 5.5rem; padding: .8rem 1rem; margin: .15rem 0; }
  .eq-stat span, .eq-meta { color: #a3b7c8; font-size: .79rem; }
  .eq-stat strong { display: block; font-weight: 650; color: #f1f8fc; font-size: 1.4rem;
                   margin-top: .15rem; font-variant-numeric: tabular-nums; }
  .eq-table-wrap { overflow-x: auto; border: 1px solid #26364a; border-radius: 10px; }
  table.eq-table { width: 100%; min-width: 600px; border-collapse: collapse; white-space: nowrap;
                   font-size: .84rem; font-variant-numeric: tabular-nums; }
  .eq-table th { text-align: left; background: #142134; font-size: .76rem; color: #aec2d3; }
  .eq-table th, .eq-table td { border: 0; padding: .62rem .7rem; }
  .eq-table td { border-top: 1px solid #223145; background: #101b2b; color: #e7f0f6; }
  .eq-table td small { color: #a3b7c8; display: block; font-size: .72rem; }
  .eq-table .eq-number { text-align: right; }
  .eq-positive { color: #72e5cc !important; }
  .eq-negative { color: #ff9ca4 !important; }
  .eq-neutral { color: #a3b7c8 !important; }
  .eq-news { padding: .85rem .95rem; border: 1px solid #26364a; border-radius: 10px;
             background: #111e30; margin: 0 0 .6rem; overflow-wrap: anywhere; }
  .eq-headline, .eq-headline:visited { color: #edf4f8 !important; font-size: .97rem;
             font-weight: 650; text-decoration: none; display: block; margin: .24rem 0 .35rem; }
  a.eq-headline:hover { text-decoration: underline; }
  .eq-chip { font-size: .73rem; font-weight: 650; margin-left: .4rem; white-space: nowrap; }
  .eq-summary { background: #111e30; border: 1px solid #26364a; border-radius: 10px;
                padding: .85rem .95rem; margin: 0 0 .85rem; }
  .eq-summary strong { color: #edf4f8; font-size: 1.05rem; }
  .eq-bar { display: flex; overflow: hidden; height: 7px; background: #26364a;
            border-radius: 5px; margin: .65rem 0 .5rem; }
  .eq-bar .positive { background: #61d8bb; }
  .eq-bar .neutral { background: #8199ae; }
  .eq-bar .negative { background: #ee8291; }
  .eq-legend { display: flex; flex-wrap: wrap; gap: .25rem .8rem; }
  @media (max-width: 640px) {
    .block-container { padding: 1.5rem .8rem; }
    .stApp [role="tablist"] { gap: .7rem; }
    .eq-header { gap: .4rem; }
  }
</style>
"""


@contextmanager
def read_database():
    """Open an existing SQLite file without creating or modifying it."""
    if not DB_PATH.is_file():
        yield None
        return
    try:
        connection = sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
    except sqlite3.OperationalError:
        yield None
        return
    with closing(connection):
        connection.row_factory = sqlite3.Row
        yield connection


def read_rows(connection, sql, parameters=()):
    if connection is None:
        return []
    try:
        return connection.execute(sql, parameters).fetchall()
    except sqlite3.OperationalError as error:
        if any(hint in str(error) for hint in ("no such table", "database is locked")):
            return []
        raise


def latest_bars(connection):
    return {
        row["symbol"]: row
        for row in read_rows(
            connection,
            """
            WITH latest AS (
                SELECT symbol, MAX(bar_at) AS bar_at FROM market_bars GROUP BY symbol
            )
            SELECT market.*, (
                SELECT previous.close FROM market_bars AS previous
                WHERE previous.symbol = market.symbol AND previous.bar_at < market.bar_at
                ORDER BY previous.bar_at DESC LIMIT 1
            ) AS previous_close
            FROM market_bars AS market JOIN latest USING (symbol, bar_at)
            """,
        )
    }


def news_rows(connection, scope=None, scope_key=None, days=None, limit=18):
    cutoff = None
    if days is not None:
        reference = datetime.now(timezone.utc)
        if MODE == "replay":
            latest = read_rows(connection, "SELECT MAX(published_at) AS most_recent FROM news_scores")
            reference = parse_date(latest[0]["most_recent"]) if latest else None
        if reference:
            cutoff = (reference - timedelta(days=days)).isoformat().replace("+00:00", "Z")

    return read_rows(
        connection,
        """
        WITH selected AS (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY article_id ORDER BY published_at DESC, scope, scope_key
            ) AS occurrence
            FROM news_scores
            WHERE (? IS NULL OR scope = ?)
              AND (? IS NULL OR scope_key = ?)
              AND (? IS NULL OR published_at >= ?)
        )
        SELECT *, COUNT(*) OVER () AS total, AVG(sentiment_score) OVER () AS mean_score,
            COUNT(CASE WHEN label = 'positive' THEN 1 END) OVER () AS positive_count,
            COUNT(CASE WHEN label = 'neutral' THEN 1 END) OVER () AS neutral_count,
            COUNT(CASE WHEN label = 'negative' THEN 1 END) OVER () AS negative_count
        FROM selected WHERE occurrence = 1
        ORDER BY published_at DESC, article_id LIMIT ?
        """,
        (scope, scope, scope_key, scope_key, cutoff, cutoff, limit),
    )


def status_rows(connection):
    return {row["name"]: row for row in read_rows(connection, "SELECT * FROM source_status")}


def parse_date(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc)
    except ValueError:
        return None


def display_date(value, pattern="%d/%m %H:%M"):
    parsed = parse_date(value)
    return parsed.astimezone(VIETNAM_TZ).strftime(pattern) if parsed else "—"


def display_price(value):
    digits = 4 if value < 1 else 2
    return f"{value:,.{digits}f}"


def price_delta(row):
    if row is None or not row["previous_close"]:
        return None
    return (row["close"] / row["previous_close"] - 1) * 100


def signed_delta(value):
    if value is None:
        return "—", "neutral"
    state = {1: "positive", 0: "neutral", -1: "negative"}[(value > 0) - (value < 0)]
    return f"{value:+.2f}%", state


def age_seconds(value):
    parsed = parse_date(value)
    return (datetime.now(timezone.utc) - parsed).total_seconds() if parsed else None


def feed_state(status):
    if status is None:
        return "Chờ dữ liệu"
    if status["state"] == "unconfigured":
        return "Thiếu cấu hình"
    if status["state"] != "ok":
        return "Nguồn lỗi"
    wait = age_seconds(status["last_success_at"])
    stale_seconds = 180 if status["name"] in {"stocks", "crypto"} else 660
    if MODE == "live" and wait is not None and wait > stale_seconds:
        return "Chậm cập nhật"
    return "Đã cập nhật"


def bar_state(symbol, row, statuses):
    group = "stocks" if symbol in STOCKS else "crypto"
    state = feed_state(statuses.get(group))
    if row is None:
        return "Chưa có giá" if state == "Đã cập nhật" else state
    if state in {"Nguồn lỗi", "Thiếu cấu hình", "Chậm cập nhật"}:
        return state
    if group == "stocks" and row["market_open"] == 0:
        return "Phiên đã đóng"
    age = age_seconds(row["bar_at"])
    if MODE == "live" and age is not None and age > 180:
        return "Bar gần nhất cũ"
    if group == "stocks":
        return "Đang mở phiên" if row["market_open"] == 1 else "Chưa rõ phiên"
    return "Có giá"


def market_table(bars, statuses, symbols):
    entries = []
    for symbol in symbols:
        row = bars.get(symbol)
        change, tone = signed_delta(price_delta(row))
        price = display_price(row["close"]) if row else "—"
        moment = display_date(row["bar_at"]) if row else "—"
        source = escape(row["source"]) if row and row["source"] else "—"
        volume = f'{row["volume"]:,.3f}'.rstrip("0").rstrip(".") if row and row["volume"] is not None else "—"
        status = bar_state(symbol, row, statuses)
        entries.append(
            f'<tr><td><strong>{escape(symbol)}</strong></td><td class="eq-number">{price}</td>'
            f'<td class="eq-number eq-{tone}">{change}</td><td class="eq-number">{volume}</td>'
            f'<td>{moment}<small>{source}</small></td><td>{status}</td></tr>'
        )
    st.html(
        '<div class="eq-table-wrap"><table class="eq-table"><thead><tr>'
        '<th>Mã</th><th class="eq-number">Giá USD</th><th class="eq-number">Δ bar</th>'
        '<th class="eq-number">Khối lượng</th><th>Giờ bar / Nguồn</th><th>Trạng thái</th>'
        "</tr></thead><tbody>" + "".join(entries) + "</tbody></table></div>"
    )


def render_stat(label, value):
    st.html(f'<div class="eq-stat"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>')


def render_sentiment(rows):
    if not rows:
        st.info("Chưa có tin đã chấm cho khoảng thời gian này.")
        return
    summary = rows[0]
    total = summary["total"]
    score = summary["mean_score"]
    score_text = f"{score:+.2f}" if score is not None else "—"
    bars = []
    legend = []
    for label, caption in LABELS.items():
        count = summary[f"{label}_count"]
        bars.append(f'<span class="{label}" style="width:{count / total:.4%}"></span>')
        legend.append(f'<span class="eq-meta eq-{label}">{caption} {count}</span>')
    st.html(
        f'<div class="eq-summary"><strong>{score_text}</strong> '
        f'<span class="eq-meta">điểm trung bình · {total} bài</span>'
        '<div class="eq-bar" aria-hidden="true">' + "".join(bars) + '</div>'
        '<div class="eq-legend">' + "".join(legend) + "</div></div>"
    )


def safe_url(value):
    if not value:
        return None
    try:
        parsed = urlsplit(value)
        if (parsed.scheme in {"http", "https"} and parsed.hostname
                and parsed.hostname != "example.invalid" and not parsed.username):
            return escape(value, quote=True)
    except ValueError:
        pass
    return None


def render_news(rows, *, probabilities=False):
    cards = []
    for row in rows:
        title = escape(row["title"])
        link = safe_url(row["url"])
        headline = f'<span class="eq-headline">{title}</span>'
        if link:
            headline = f'<a class="eq-headline" href="{link}" target="_blank" rel="noopener noreferrer">{title}</a>'
        label = row["label"] if row["label"] in LABELS else "neutral"
        score = row["sentiment_score"]
        score_text = f" {score:+.2f}" if score is not None else ""
        publisher = escape(row["publisher"] or "Nguồn tin")
        published = display_date(row["published_at"])
        details = ""
        if probabilities:
            details = " · ".join(f"{caption} {row[key]:.0%}" for key, caption in LABELS.items())
        cards.append(
            f'<article class="eq-news"><span class="eq-meta">{publisher} · {published}</span>'
            f'<span class="eq-chip eq-{label}">{LABELS[label]}{score_text}</span>{headline}'
            f'<div class="eq-meta">{details}</div></article>'
        )
    if cards:
        st.html("".join(cards))


@st.cache_resource(show_spinner=False)
def asset_news_resources():
    return TransformersLocalFinBERT(), BoundedSemaphore(1)


class AssetNewsBusyError(Exception):
    """The shared FinBERT worker did not become available in time."""


@contextmanager
def asset_news_worker():
    model, slot = asset_news_resources()
    if not slot.acquire(timeout=20):
        raise AssetNewsBusyError
    try:
        yield model
    finally:
        slot.release()


def summarize_scored_news(rows):
    if rows:
        summary = {f"{label}_count": sum(row["label"] == label for row in rows) for label in LABELS}
        summary["total"] = len(rows)
        summary["mean_score"] = sum(row["sentiment_score"] for row in rows) / len(rows)
        rows[0] = {**rows[0], **summary}
    return rows


def download_news(rows, scope_key):
    if not rows:
        return
    fields = ("scope", "scope_key", "title", "publisher", "url", "published_at", "date_basis",
              "label", "sentiment_score", "positive", "neutral", "negative", "model")
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(fields)
    for row in rows:
        values = {**dict(row), "date_basis": dict(row).get("date_basis", "published")}
        cells = [values.get(field, "") for field in fields]
        writer.writerow([
            "'" + value if isinstance(value, str) and (
                value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))
            ) else value for value in cells
        ])
    name = (scope_key or "global").replace("/", "-")
    st.download_button("Tải CSV tin tức", output.getvalue().encode("utf-8-sig"),
                       file_name=f"equara-{name}.csv", mime="text/csv", on_click="ignore")


@st.cache_data(ttl=300, max_entries=30, show_spinner=False)
def analyze_asset_news_cached(symbol, days):
    if symbol not in WATCHLIST or days not in (1, 3, 7):
        raise ValueError("Invalid asset news filter")
    with asset_news_worker() as model:
        rows = asyncio.run(analyze_asset_news(symbol, days, model))
    return summarize_scored_news(rows), datetime.now(timezone.utc)


def fetch_local_news(scope, selection, days):
    with asset_news_worker() as model:
        request = (analyze_asset_news(selection, days, model, local_feed=True) if scope == "asset"
                   else analyze_global_news(selection, days, model))
        rows = asyncio.run(request)
    return summarize_scored_news(rows), datetime.now(timezone.utc)


def reset_news_analysis(scope):
    st.session_state.pop(f"{scope}-analysis-runs", None)
    if scope == "asset":
        st.session_state["asset-news-symbol"] = WATCHLIST[0]
    else:
        st.session_state["global-news-topic"] = ALL_TOPICS
    st.session_state[f"news-{scope}-window"] = next(iter(ASSET_PERIODS))


def score_stored_headlines(rows):
    with asset_news_worker() as model:
        scores = asyncio.run(model.classify_many([row["title"] for row in rows]))
    scored = []
    for row, score in zip(rows, scores, strict=True):
        highest = max(score.values())
        winners = [label for label in LABELS if score[label] == highest]
        scored.append({
            **dict(row),
            **score,
            "label": winners[0] if len(winners) == 1 else "neutral",
            "sentiment_score": score["positive"] - score["negative"],
        })
    return summarize_scored_news(scored), datetime.now(timezone.utc)


def render_news_analysis(scope, selection, period, days, stored_rows):
    """Show on-demand results only for the currently selected filter."""
    runs = st.session_state.setdefault(f"{scope}-analysis-runs", {})
    key = selection, days
    label = selection if scope == "asset" else TOPIC_LABELS.get(selection or ALL_TOPICS, selection)
    result, message = runs.get(key, (None, None))
    with st.container(horizontal=True, gap="small"):
        fetch = st.button(
            "Lấy tin" if MODE == "live" else "Phân tích tin thực",
            key=f"{scope}-rss-fetch", type="primary", disabled=days is None,
        )
        stored = st.button(
            "Chấm tin mẫu" if MODE == "replay" else "Chấm lại tin Live",
            key=f"{scope}-stored-score", disabled=days is None or not stored_rows,
        )
        if MODE == "live":
            st.button("Đặt lại", key=f"{scope}-analysis-reset", on_click=reset_news_analysis, args=(scope,))
    if fetch or stored:
        source = ("rss" if MODE == "live" else "gdelt") if fetch else MODE
        if result and result[0] != source:
            result = None
        progress = "Đang lấy tin và chấm bằng FinBERT…" if fetch else "Đang chấm lại tiêu đề bằng FinBERT…"
        with st.spinner(progress):
            try:
                if not fetch:
                    analysis = score_stored_headlines(stored_rows)
                elif MODE == "live":
                    analysis = fetch_local_news(scope, selection, days)
                else:
                    analysis = analyze_asset_news_cached(selection, days)
                result = (source, *analysis)
                message = None
            except AssetNewsSourceError:
                message = "Nguồn tin đang gặp lỗi. Bạn có thể thử lại sau."
            except AssetNewsBusyError:
                message = "FinBERT đang xử lý yêu cầu khác. Bạn có thể thử lại sau."
            except Exception:
                log.exception("On-demand news analysis failed for %s", scope)
                message = "Phiên này chưa phân tích được tin bằng FinBERT. Bạn có thể thử lại sau."
        runs[key] = result, message

    if days is None:
        st.caption("Chọn 24 giờ, 3 ngày hoặc 7 ngày để lấy tin theo yêu cầu.")
    elif result is None and message is None and MODE == "replay":
        st.caption("Chấm tin mẫu chạy FinBERT trên các tiêu đề minh họa trong khoảng đã chọn.")
    if message:
        st.warning(message)
    if result is None:
        return False

    source, rows, analyzed_at = result
    if source == "replay":
        st.subheader("Kết quả chấm tin mẫu")
        st.caption(f"{label} · {period} Replay · {len(rows)} tiêu đề minh họa")
    elif source == "live":
        st.subheader("Kết quả chấm lại tin Live")
        st.caption(f"{label} · {period} · {len(rows)} tiêu đề đã thu thập · giờ đăng theo UTC+7")
    else:
        start = analyzed_at - timedelta(days=days)
        start_label, end_label = (stamp.astimezone(VIETNAM_TZ).strftime("%d/%m/%Y %H:%M") for stamp in (start, analyzed_at))
        st.subheader("Tin thực")
        st.caption(f"{label} · {period} · {start_label} đến {end_label} (giờ Việt Nam)")
        if source == "rss":
            st.caption(f"Google News RSS · {len(rows)} tiêu đề phù hợp · giờ đăng theo UTC+7")
        else:
            st.caption("Mốc giờ trên thẻ tin là lúc GDELT ghi nhận (UTC+7). [GDELT Project](https://www.gdeltproject.org/)")
    if rows:
        render_sentiment(rows)
        download_news(rows, selection)
        st.caption(f"{SENTIMENT_FORMULA} FinBERT chấm cảm xúc theo tiêu đề.")
        render_news(rows, probabilities=True)
    else:
        st.info("Nguồn tin chưa có bài phù hợp cho mã này trong khoảng đã chọn.")
    return True


def render_feed_status(statuses, names):
    for name in names:
        status = statuses.get(name)
        last = display_date(status["last_success_at"]) if status else "—"
        st.caption(f"{SOURCE_NAMES[name]} · {feed_state(status)} · Lần thành công cuối {last}")
        if status and status["detail"]:
            st.text(status["detail"])


@st.fragment(run_every="15s")
def overview_view():
    with read_database() as connection:
        bars = latest_bars(connection)
        statuses = status_rows(connection)
        recent_news = news_rows(connection, limit=3)
        global_news = news_rows(connection, scope="global", days=1, limit=1)

    replay_status = statuses.get("stocks") if MODE == "replay" else None
    if replay_status and replay_status["detail"]:
        st.caption(replay_status["detail"])

    stock_count, crypto_count, news_count = st.columns(3)
    with stock_count:
        render_stat("Cổ phiếu có giá", f"{sum(symbol in bars for symbol in STOCKS)} / {len(STOCKS)}")
    with crypto_count:
        render_stat("Crypto có giá", f"{sum(symbol in bars for symbol in CRYPTO)} / {len(CRYPTO)}")
    with news_count:
        render_stat("Tin toàn cầu · 24 giờ", str(global_news[0]["total"] if global_news else 0))

    prices, headline_list = st.columns([1.7, 1], gap="medium")
    with prices:
        st.subheader("Bảng giá")
        market_table(bars, statuses, WATCHLIST)
        st.caption("Giá đóng bar một phút · Δ so với bar trước của cùng mã · Giờ Việt Nam (UTC+7)")
        with st.expander("Nguồn dữ liệu"):
            render_feed_status(statuses, SOURCE_NAMES)
    with headline_list:
        st.subheader("Cảm xúc tin toàn cầu")
        render_sentiment(global_news)
        st.subheader("Tin mới")
        if recent_news:
            render_news(recent_news)
        else:
            st.caption("Chưa có tin đã chấm trong SQLite.")


def price_chart(rows):
    points = []
    for row in reversed(rows):
        stamp = parse_date(row["bar_at"])
        if stamp:
            points.append((stamp.astimezone(VIETNAM_TZ).replace(tzinfo=None), row["close"]))
    if not points:
        st.info("Chưa có bar để vẽ biểu đồ cho mã này.")
        return
    times, values = zip(*points)
    figure = go.Figure(go.Scatter(
        x=times,
        y=values,
        mode="lines+markers" if len(points) <= 3 else "lines",
        line={"color": "#61d8bb", "width": 2},
        marker={"size": 7},
        hovertemplate="%{x|%d/%m %H:%M}<br>%{y:.4f} USD<extra></extra>",
    ))
    figure.update_layout(
        height=340,
        paper_bgcolor="#111e30",
        plot_bgcolor="#111e30",
        font={"color": "#afc3d4"},
        margin={"l": 18, "r": 18, "t": 20, "b": 22},
        xaxis={"title": "Giờ Việt Nam (UTC+7)", "gridcolor": "#24364c", "automargin": True},
        yaxis={"title": "USD", "gridcolor": "#24364c", "automargin": True},
    )
    st.plotly_chart(figure, theme=None, width="stretch", config={"displaylogo": False})


@st.fragment(run_every="15s")
def market_view():
    market, asset, history = st.columns([1, 1, 1])
    with market:
        group = st.selectbox("Thị trường", ("Cổ phiếu Mỹ", "Crypto"), key="market-group")
    symbols = tuple(STOCKS if group == "Cổ phiếu Mỹ" else CRYPTO)
    with asset:
        symbol = st.selectbox("Mã tài sản", symbols, key=f"market-symbol-{symbols[0]}")
    with history:
        count = st.selectbox("Số bar gần nhất", (60, 240, 720), key="market-window")

    with read_database() as connection:
        bars = latest_bars(connection)
        statuses = status_rows(connection)
        rows = read_rows(connection,
                         "SELECT * FROM market_bars WHERE symbol = ? ORDER BY bar_at DESC LIMIT ?",
                         (symbol, count))

    st.subheader(f"{symbol} · Giá đóng")
    price_chart(rows)
    st.caption("Giá đóng bar một phút · Δ so với bar trước của cùng mã · Giờ Việt Nam (UTC+7)")
    market_table(bars, statuses, symbols)
    with st.expander("Trạng thái nguồn giá"):
        render_feed_status(statuses, ("stocks", "crypto"))


@st.fragment(run_every="15s")
def news_view(scope):
    is_asset = scope == "asset"
    periods = ASSET_PERIODS if is_asset or MODE == "live" else PERIODS
    with read_database() as connection:
        picker, window = st.columns([1, 1])
        with picker:
            if is_asset:
                selection = st.selectbox("Mã tài sản", WATCHLIST, key="asset-news-symbol")
            else:
                topics = read_rows(connection, "SELECT DISTINCT scope_key FROM news_scores "
                                               "WHERE scope = 'global' ORDER BY scope_key")
                topic_keys = GLOBAL_TOPICS if MODE == "live" else [topic["scope_key"] for topic in topics]
                choices = (ALL_TOPICS, *topic_keys)
                selected_topic = st.selectbox("Chủ đề", choices,
                                              format_func=lambda item: TOPIC_LABELS.get(item, item),
                                              key="global-news-topic")
                selection = None if selected_topic == ALL_TOPICS else selected_topic
        with window:
            window_label = "Khoảng thời gian" if is_asset else "Thời gian đăng"
            period = st.selectbox(window_label, tuple(periods), key=f"news-{scope}-window")
        days = periods[period]
        all_rows = news_rows(connection, scope=scope, scope_key=selection, days=days, limit=-1)
        rows = all_rows[:18]
        statuses = status_rows(connection)

    if is_asset or MODE == "live":
        if render_news_analysis(scope, selection, period, days, rows):
            return
        st.caption("Tin minh họa trong bộ Replay." if MODE == "replay" else "Tin đã lưu từ luồng Live.")
    st.subheader("Cảm xúc FinBERT")
    render_sentiment(rows)
    download_news(all_rows, selection)
    note = f"{SENTIMENT_FORMULA} Giờ đăng hiển thị theo UTC+7."
    if MODE == "replay" and days is not None:
        note += " Khoảng thời gian tính từ tin mới nhất trong bộ Replay."
    st.caption(note)
    render_news(rows, probabilities=True)
    if rows and rows[0]["total"] > len(rows):
        st.caption(f"Hiển thị {len(rows)} bài mới nhất trong kết quả lọc.")
    with st.expander("Trạng thái nguồn tin"):
        render_feed_status(statuses, ("asset_news" if is_asset else "global_news",))


st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="collapsed")
st.html(STYLES)
mode_text = "Live" if MODE == "live" else "Giá Replay"
st.html(
    f'<div class="eq-header"><div><h1>{APP_NAME}</h1>'
    '<p>Giá thị trường và cảm xúc tin tài chính</p></div>'
    f'<span class="eq-mode {MODE}">{mode_text}</span></div>'
)

overview, market, assets, global_news = st.tabs(("Tổng quan", "Thị trường", "Tin theo tài sản", "Tin toàn cầu"))
with overview:
    overview_view()
with market:
    market_view()
with assets:
    news_view("asset")
with global_news:
    news_view("global")
