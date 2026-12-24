"""Collect or replay events through Redpanda and persist Flink output in SQLite."""

import argparse
import asyncio
from collections import defaultdict
from contextlib import closing
import json
import logging
import os
from pathlib import Path
from threading import Event
from time import monotonic

from confluent_kafka import Consumer, Producer
from confluent_kafka.admin import AdminClient
from dotenv import load_dotenv

from storage import bind_stream, get_article_scores, open_database, update_status, write_event


ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("equara.realtime")
INPUT_TOPICS = ("market.raw", "news.scored")
OUTPUT_TOPICS = ("market.processed", "sentiment.processed")
IDENTITY_FIELDS = {
    "market.raw": ("symbol", "bar_at"),
    "news.scored": ("scope", "scope_key", "article_id"),
}


class Publisher:
    def __init__(self, broker, prefix, track_events=False):
        self.client = Producer({
            "bootstrap.servers": broker,
            "enable.idempotence": True,
            "message.timeout.ms": 15000,
        })
        self.prefix = prefix
        self.track_events = track_events
        self.sent = defaultdict(set)
        self.errors = []

    def delivered(self, error, message):
        if error is not None:
            self.errors.append(f"{message.topic()}: {error}")

    def publish(self, topic, event):
        identity = tuple(event[field] for field in IDENTITY_FIELDS[topic])
        self.client.produce(
            self.prefix + topic,
            key=json.dumps(identity, ensure_ascii=False).encode("utf-8"),
            value=json.dumps(event, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            on_delivery=self.delivered,
        )
        self.client.poll(0)
        if self.track_events:
            self.sent[topic].add(identity)

    def flush(self):
        remaining = self.client.flush(16)
        errors, self.errors = self.errors, []
        if errors or remaining:
            reason = errors[0] if errors else f"{remaining} message chưa gửi"
            raise RuntimeError(f"Redpanda chưa xác nhận toàn bộ dữ liệu: {reason}")


def check_topics(broker, prefix):
    metadata = AdminClient({"bootstrap.servers": broker}).list_topics(timeout=5)
    missing = [
        prefix + topic for topic in INPUT_TOPICS + OUTPUT_TOPICS
        if prefix + topic not in metadata.topics or metadata.topics[prefix + topic].error
    ]
    if missing:
        raise RuntimeError(f"Thiếu topic {', '.join(missing)}. Chạy streaming/start-job.ps1 cho đúng chế độ.")


def consume(broker, prefix, database, stream_id, stop):
    consumer = Consumer({
        "bootstrap.servers": broker,
        "group.id": f"equara-sqlite-{prefix.rstrip('.')}-{stream_id}",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })
    try:
        consumer.subscribe([prefix + topic for topic in OUTPUT_TOPICS])
        with closing(open_database(database)) as connection:
            while not stop.is_set():
                message = consumer.poll(0.5)
                if message is None:
                    continue
                if message.error():
                    LOGGER.warning("Redpanda consumer: %s", message.error())
                    continue
                topic = message.topic().removeprefix(prefix)
                event = json.loads(message.value())
                if write_event(connection, topic, event):
                    LOGGER.debug("Đã lưu %s offset %s", topic, message.offset())
                consumer.commit(message=message, asynchronous=False)
    finally:
        consumer.close()


async def collect_every(action, seconds, once):
    first = True
    while True:
        started = monotonic()
        try:
            await action(first)
        except Exception:
            if once:
                raise
            LOGGER.exception("Lượt thu thập lỗi, sẽ thử lại ở lượt sau")
        else:
            first = False
        if once:
            return
        await asyncio.sleep(max(0, seconds - (monotonic() - started)))


async def live(args, connection, publishers):
    from backend.providers.hf_inference import InferenceProviderError
    from backend.providers.transformers_local import TransformersLocalFinBERT
    from collectors import collect_market, collect_news

    market, news = publishers
    model = None

    def report(name, state, detail):
        update_status(connection, name, state, detail)
        if state in {"error", "unconfigured"}:
            LOGGER.warning("%s · %s", name, detail)
        else:
            LOGGER.info("%s · %s", name, detail)

    async def market_cycle(first):
        await collect_market(market.publish, report, backfill=first and not args.no_backfill)
        await asyncio.to_thread(market.flush)

    async def news_cycle(_first):
        nonlocal model
        if model is None:
            try:
                model = await asyncio.to_thread(TransformersLocalFinBERT)
            except Exception as error:
                report("asset_news", "error", f"FinBERT local: {error}")
                report("global_news", "error", f"FinBERT local: {error}")
                return
        try:
            await collect_news(model, news.publish, report, lambda article: get_article_scores(connection, article))
        except InferenceProviderError as error:
            report("asset_news", "error", f"FinBERT local: {error}")
            report("global_news", "error", f"FinBERT local: {error}")
            return
        await asyncio.to_thread(news.flush)

    async with asyncio.TaskGroup() as group:
        group.create_task(collect_every(market_cycle, 60, args.once))
        group.create_task(collect_every(news_cycle, 300, args.once))


async def replay(args, connection, publisher):
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    bursts = defaultdict(list)
    for event in fixture["market_bars"]:
        bursts[event["collected_at"]].append(("market.raw", event))
    for event in fixture["news_scored"]:
        bursts[event["collected_at"]].append(("news.scored", event))
    for index, timestamp in enumerate(sorted(bursts)):
        if index:
            await asyncio.sleep(args.interval)
        for topic, event in bursts[timestamp]:
            publisher.publish(topic, event)
        await asyncio.to_thread(publisher.flush)
    for name in ("stocks", "crypto", "asset_news", "global_news"):
        update_status(connection, name, "ok", fixture["description"])


async def wait_until_written(connection, publishers, timeout=60):
    bars, articles = set(), set()
    for publisher in publishers:
        bars.update(publisher.sent["market.raw"])
        articles.update(publisher.sent["news.scored"])
    if not bars and not articles:
        raise RuntimeError("Không có dữ liệu nào được publish trong lượt này")

    started = monotonic()
    while bars or articles:
        bars.difference_update(tuple(row) for row in connection.execute("SELECT symbol, bar_at FROM market_bars"))
        articles.difference_update(tuple(row) for row in connection.execute(
            "SELECT scope, scope_key, article_id FROM news_scores"
        ))
        if not bars and not articles:
            break
        if monotonic() - started >= timeout:
            raise RuntimeError(f"Chưa thấy đầu ra Flink trong SQLite: {len(bars)} bar, {len(articles)} tin")
        await asyncio.sleep(0.25)
    counts = [sum(len(publisher.sent[topic]) for publisher in publishers) for topic in INPUT_TOPICS]
    LOGGER.info("Đã xác nhận trong SQLite: %s bar và %s mục tin", *counts)


async def run(args):
    mode = args.mode
    prefix = f"{mode}."
    short_run = mode == "replay" or args.once
    broker = args.broker
    check_topics(broker, prefix)
    publishers = [Publisher(broker, prefix, short_run) for _ in range(1 if mode == "replay" else 2)]
    stop = Event()

    with closing(open_database(args.database)) as connection:
        stream_id = bind_stream(connection, mode)

        async def send():
            if mode == "replay":
                await replay(args, connection, publishers[0])
            else:
                await live(args, connection, publishers)
            if short_run:
                await wait_until_written(connection, publishers)

        sink = asyncio.create_task(asyncio.to_thread(consume, broker, prefix, args.database, stream_id, stop))
        source = asyncio.create_task(send())
        try:
            done, _ = await asyncio.wait((source, sink), return_when=asyncio.FIRST_COMPLETED)
            if sink in done:
                await sink
                raise RuntimeError("Consumer SQLite đã dừng khi ứng dụng còn chạy")
            await source
        finally:
            stop.set()
            if not source.done():
                source.cancel()
                await asyncio.gather(source, return_exceptions=True)
            await asyncio.gather(sink, return_exceptions=True)


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default=os.getenv("EQUARA_BROKER", "127.0.0.1:19092"))
    parser.add_argument("--database", type=Path, default=os.getenv("EQUARA_DB_PATH"))
    parser.add_argument("--verbose", action="store_true")
    modes = parser.add_subparsers(dest="mode", required=True)
    live_parser = modes.add_parser("live", help="Lấy giá và tin theo lịch")
    live_parser.add_argument("--once", action="store_true", help="Lấy một lượt và đợi kết quả trong SQLite")
    live_parser.add_argument("--no-backfill", action="store_true", help="Chỉ lấy bar mới nhất từ nguồn")
    replay_parser = modes.add_parser("replay", help="Phát lại dữ liệu mẫu qua Redpanda và Flink")
    replay_parser.add_argument("--fixture", type=Path, default=ROOT / "fixtures" / "replay.json")
    replay_parser.add_argument("--interval", type=float, default=1, help="Giây giữa các đợt phát lại")
    args = parser.parse_args()
    args.database = args.database or ROOT / "data" / f"{args.mode}.sqlite3"
    if args.mode == "replay" and not 0 <= args.interval <= 60:
        parser.error("--interval phải thuộc [0, 60]")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        LOGGER.info("Đã dừng Equara AI")
    except Exception as error:
        LOGGER.error("%s", error, exc_info=args.verbose)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
