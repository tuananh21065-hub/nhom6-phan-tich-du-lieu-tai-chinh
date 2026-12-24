from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from collectors import GLOBAL_QUERIES, AssetNewsSourceError, analyze_asset_news, analyze_global_news


class AssetNewsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch("collectors.GDELT_REQUEST_INTERVAL", 0.0))

    async def test_day_selection_fetches_only_requested_period_and_keeps_older_headlines(self):
        now = datetime.now(UTC)

        def article(number, title, age):
            return {
                "title": title,
                "url": f"https://example.org/news/{number}",
                "seendate": (now - age).strftime("%Y%m%dT%H%M%SZ"),
            }

        entries = [article(index, f"Apple stock update {index}", timedelta(minutes=index + 5))
                   for index in range(25)]
        entries.extend([
            article(30, "AAPL shares rose four days ago", timedelta(days=4)),
            article(31, "Apple stock update 0!", timedelta(minutes=4)),
            article(32, "Apple stock older than requested", timedelta(days=8)),
            article(33, "Apple shares postdated", timedelta(days=-1)),
            article(34, "Tesla stock only", timedelta(days=2)),
        ])
        score = {"positive": 0.7, "negative": 0.2, "neutral": 0.1}
        expected_older = "AAPL shares rose four days ago"

        for days in (1, 7):
            with self.subTest(days=days):
                def handle(request):
                    self.assertEqual(request.url.host, "api.gdeltproject.org")
                    self.assertEqual(request.url.path, "/api/v2/doc/doc")
                    self.assertEqual(request.url.params["timespan"], f"{days}d")
                    self.assertEqual(request.url.params["mode"], "ArtList")
                    return httpx.Response(200, json={"articles": entries})

                model = SimpleNamespace(model_id="example-finbert", classify_many=AsyncMock(return_value=[score] * 20))
                client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
                with patch("collectors.httpx.AsyncClient", return_value=client):
                    results = await analyze_asset_news("AAPL", days, model)

                titles = [item["title"] for item in results]
                self.assertEqual(len(titles), 20)
                self.assertEqual(expected_older in titles, days == 7)
                self.assertNotIn("Apple stock update 0", titles)
                self.assertNotIn("Apple stock older than requested", titles)
                self.assertNotIn("Apple shares postdated", titles)
                self.assertNotIn("Tesla stock only", titles)
                self.assertEqual(titles[0], "Apple stock update 0!")
                self.assertEqual(results[0]["label"], "positive")
                self.assertAlmostEqual(results[0]["sentiment_score"], 0.5)
                self.assertEqual(results[0]["date_basis"], "indexed")
                self.assertEqual(results[0]["news_source"], "GDELT")
                model.classify_many.assert_awaited_once_with(titles)

    async def test_empty_feed_and_source_failure_have_distinct_results(self):
        model = SimpleNamespace(classify_many=AsyncMock())
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})))
        with patch("collectors.httpx.AsyncClient", return_value=client):
            self.assertEqual(await analyze_asset_news("AAPL", 7, model), [])

        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(429)))
        with patch("collectors.httpx.AsyncClient", return_value=client):
            with self.assertRaises(AssetNewsSourceError):
                await analyze_asset_news("AAPL", 7, model)
        model.classify_many.assert_not_awaited()

    async def test_local_fetch_uses_rss_and_can_return_more_than_the_streaming_batch(self):
        now = datetime.now(UTC)
        entries = [(f"Bitcoin market update {i}", timedelta(hours=i + 1)) for i in range(5)]
        entries += [("Bitcoin update from last week", timedelta(days=2)), ("Tesla shares rise", timedelta(hours=2))]
        feed = '<?xml version="1.0"?><rss version="2.0"><channel>'
        for index, (title, age) in enumerate(entries):
            feed += (f"<item><title>{title}</title><link>https://example.org/{index}</link>"
                     f"<pubDate>{format_datetime(now - age)}</pubDate></item>")
        feed += "</channel></rss>"

        def handle(request):
            self.assertEqual(request.url.host, "news.google.com")
            self.assertIn("when:1d", request.url.params["q"])
            return httpx.Response(200, text=feed)

        model = SimpleNamespace(model_id="example-finbert", classify_many=AsyncMock(
            return_value=[{"positive": 0.6, "negative": 0.1, "neutral": 0.3}] * 5))
        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        with patch("collectors.httpx.AsyncClient", return_value=client):
            results = await analyze_asset_news("BTC/USD", 1, model, local_feed=True)

        titles = [title for title, _ in entries[:5]]
        self.assertEqual([row["title"] for row in results], titles)
        self.assertTrue(all(row["date_basis"] == "published" for row in results))
        model.classify_many.assert_awaited_once_with(titles)

    async def test_global_fetch_filters_topics_and_deduplicates_all_topics(self):
        stamp = format_datetime(datetime.now(UTC) - timedelta(hours=1))
        feed = ('<rss version="2.0"><channel><item><title>World markets react</title>'
                f'<link>https://example.org/story</link><pubDate>{stamp}</pubDate></item></channel></rss>')
        for topic in ("economy", None):
            with self.subTest(topic=topic):
                queries = []

                def handle(request):
                    queries.append(request.url.params["q"])
                    return httpx.Response(200, text=feed)

                score = {"positive": 0.6, "negative": 0.1, "neutral": 0.3}
                model = SimpleNamespace(model_id="example-finbert", classify_many=AsyncMock(return_value=[score]))
                client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
                with patch("collectors.httpx.AsyncClient", return_value=client):
                    rows = await analyze_global_news(topic, 7, model)

                expected = GLOBAL_QUERIES.values() if topic is None else [GLOBAL_QUERIES[topic]]
                self.assertCountEqual(queries, [f"{query} when:7d" for query in expected])
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["scope"], "global")
                if topic is not None:
                    self.assertEqual(rows[0]["scope_key"], topic)
                model.classify_many.assert_awaited_once_with(["World markets react"])
