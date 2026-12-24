import os
import unittest
from unittest.mock import patch

import httpx

from collectors import collect_market


class AlpacaMarketEndpointTest(unittest.IsolatedAsyncioTestCase):
    async def test_market_cycle_uses_the_distinct_stock_and_crypto_paths(self):
        stock_symbols = {"AAPL", "NVDA", "TSLA", "MSFT", "AMZN"}
        crypto_symbols = {"BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "DOGE/USD"}
        stock_route = ("data.alpaca.markets", "/v2/stocks/bars/latest")
        crypto_route = ("data.alpaca.markets", "/v1beta3/crypto/us/latest/bars")
        clock_route = ("paper-api.alpaca.markets", "/v2/clock")
        routes = (stock_route, crypto_route, clock_route)
        fake_env = {
            "APCA_API_KEY_ID": "example-paper-id",
            "APCA_API_SECRET_KEY": "example-paper-secret",
            "APCA_API_BASE_URL": "https://paper-api.alpaca.markets",
        }
        bar = {"t": "2026-12-22T15:00:00Z", "o": 1, "h": 3, "l": 1, "c": 2, "v": 10}
        requests = []
        events = []
        statuses = []

        def handle(request):
            route = (request.url.host, request.url.path)
            requests.append(route)
            self.assertIn(route, routes)
            self.assertEqual(request.method, "GET")
            if route == crypto_route:
                self.assertNotIn("APCA-API-KEY-ID", request.headers)
                self.assertNotIn("APCA-API-SECRET-KEY", request.headers)
            else:
                self.assertEqual(request.headers["APCA-API-KEY-ID"], fake_env["APCA_API_KEY_ID"])
                self.assertEqual(request.headers["APCA-API-SECRET-KEY"], fake_env["APCA_API_SECRET_KEY"])

            if route == clock_route:
                return httpx.Response(200, json={"is_open": True})

            expected = stock_symbols if route == stock_route else crypto_symbols
            self.assertEqual(set(request.url.params["symbols"].split(",")), expected)
            self.assertEqual(request.url.params.get("feed"), "iex" if route == stock_route else None)
            return httpx.Response(200, json={"bars": {symbol: bar for symbol in expected}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        with patch.dict(os.environ, fake_env), patch("collectors.httpx.AsyncClient", return_value=client):
            await collect_market(
                lambda topic, event: events.append((topic, event)),
                lambda group, state, detail: statuses.append((group, state)),
            )

        self.assertCountEqual(requests, routes)
        self.assertCountEqual(statuses, [("stocks", "ok"), ("crypto", "ok")])
        self.assertCountEqual(
            [(topic, event["symbol"], event["asset_type"], event["market_open"]) for topic, event in events],
            [("market.raw", symbol, "stock", True) for symbol in stock_symbols]
            + [("market.raw", symbol, "crypto", None) for symbol in crypto_symbols],
        )
