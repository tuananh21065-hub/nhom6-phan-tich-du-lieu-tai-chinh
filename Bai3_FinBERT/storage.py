"""SQLite storage for market bars, scored news, and collector status."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4


SCHEMA = """
CREATE TABLE IF NOT EXISTS market_bars (
    symbol TEXT NOT NULL,
    asset_type TEXT NOT NULL CHECK (asset_type IN ('stock', 'crypto')),
    bar_at TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL,
    source TEXT NOT NULL,
    market_open INTEGER CHECK (market_open IN (0, 1)),
    persisted_at TEXT NOT NULL,
    PRIMARY KEY (symbol, bar_at)
);

CREATE TABLE IF NOT EXISTS news_scores (
    article_id TEXT NOT NULL,
    scope TEXT NOT NULL CHECK (scope IN ('asset', 'global')),
    scope_key TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    publisher TEXT NOT NULL,
    published_at TEXT,
    collected_at TEXT NOT NULL,
    positive REAL NOT NULL CHECK (positive BETWEEN 0 AND 1),
    negative REAL NOT NULL CHECK (negative BETWEEN 0 AND 1),
    neutral REAL NOT NULL CHECK (neutral BETWEEN 0 AND 1),
    model TEXT NOT NULL,
    sentiment_score REAL NOT NULL,
    label TEXT NOT NULL CHECK (label IN ('positive', 'negative', 'neutral')),
    persisted_at TEXT NOT NULL,
    PRIMARY KEY (scope, scope_key, article_id)
);
CREATE INDEX IF NOT EXISTS news_scores_article_id ON news_scores(article_id);

CREATE TABLE IF NOT EXISTS source_status (
    name TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    last_attempt_at TEXT NOT NULL,
    last_success_at TEXT,
    detail TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stream_metadata (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    stream_id TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('live', 'replay'))
);
"""

INSERT_BAR = """
INSERT INTO market_bars (
    symbol, asset_type, bar_at, collected_at, open, high, low, close,
    volume, source, market_open, persisted_at
) VALUES (
    :symbol, :asset_type, :bar_at, :collected_at, :open, :high, :low, :close,
    :volume, :source, :market_open, :persisted_at
)
ON CONFLICT (symbol, bar_at) DO UPDATE SET
    asset_type = excluded.asset_type,
    collected_at = excluded.collected_at,
    open = excluded.open,
    high = excluded.high,
    low = excluded.low,
    close = excluded.close,
    volume = excluded.volume,
    source = excluded.source,
    market_open = excluded.market_open,
    persisted_at = excluded.persisted_at
WHERE excluded.collected_at > market_bars.collected_at;
"""

INSERT_NEWS = """
INSERT INTO news_scores (
    article_id, scope, scope_key, title, url, publisher, published_at,
    collected_at, positive, negative, neutral, model, sentiment_score, label,
    persisted_at
) VALUES (
    :article_id, :scope, :scope_key, :title, :url, :publisher, :published_at,
    :collected_at, :positive, :negative, :neutral, :model, :sentiment_score, :label,
    :persisted_at
)
ON CONFLICT (scope, scope_key, article_id) DO NOTHING;
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _enable_wal(connection):
    # A journal mode change can report SQLITE_BUSY immediately on a fresh database.
    deadline = monotonic() + 10
    while True:
        try:
            connection.execute("PRAGMA journal_mode = WAL").fetchone()
            return
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or monotonic() >= deadline:
                raise
            sleep(0.05)


def open_database(path):
    """Open a connection owned by its calling thread and initialize its tables."""
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        _enable_wal(connection)
        connection.executescript(SCHEMA)
    except Exception:
        connection.close()
        raise
    return connection


def bind_stream(connection, mode):
    """Bind a database to a mode and return its persistent consumer identity."""
    if mode not in {"live", "replay"}:
        raise ValueError(f"Unknown stream mode: {mode}")
    with connection:
        connection.execute(
            """
            INSERT INTO stream_metadata (id, stream_id, mode) VALUES (1, ?, ?)
            ON CONFLICT (id) DO NOTHING
            """,
            (str(uuid4()), mode),
        )
        row = connection.execute("SELECT stream_id, mode FROM stream_metadata WHERE id = 1").fetchone()
        if row["mode"] != mode:
            raise ValueError(f"SQLite database is bound to {row['mode']}, not {mode}")
        return row["stream_id"]


def write_event(connection, topic, event):
    """Commit a processed Kafka message before its consumer commits the offset."""
    statements = {"market.processed": INSERT_BAR, "sentiment.processed": INSERT_NEWS}
    values = {**event, "persisted_at": utc_now()}
    with connection:
        result = connection.execute(statements[topic], values)
    return result.rowcount > 0


def update_status(connection, name, state, detail):
    attempt = utc_now()
    with connection:
        connection.execute(
            """
            INSERT INTO source_status (name, state, last_attempt_at, last_success_at, detail)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (name) DO UPDATE SET
                state = excluded.state,
                last_attempt_at = excluded.last_attempt_at,
                last_success_at = COALESCE(excluded.last_success_at, source_status.last_success_at),
                detail = excluded.detail
            """,
            (name, state, attempt, attempt if state == "ok" else None, detail),
        )


def get_article_scores(connection, article_id):
    row = connection.execute(
        """
        SELECT positive, negative, neutral FROM news_scores
        WHERE article_id = ? ORDER BY collected_at LIMIT 1
        """,
        (article_id,),
    ).fetchone()
    return dict(row) if row else None
