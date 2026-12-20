import asyncio
import logging
import time
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from backend import main

client = TestClient(main.app)


def test_unsupported_ticker_rejected_across_all_routes():
    bad_tickers = ["FAKE", "..\\secret", "AAPL2"]
    for bad in bad_tickers:
        assert client.get(f"/api/stocks/{bad}").status_code in (400, 404)
        assert client.get(f"/api/stocks/{bad}/prediction").status_code in (400, 404)
        assert client.get(f"/api/stocks/{bad}/intelligence").status_code in (400, 404)
        assert client.get(f"/api/stocks/{bad}/backtest").status_code in (400, 404)
        assert client.get(f"/api/sentiment/{bad}").status_code in (400, 404)
        assert client.get(f"/api/news/headlines?ticker={bad}").status_code == 400

    # Explicit non-traversal unsupported ticker must be 400 everywhere
    assert client.get("/api/stocks/FAKE").status_code == 400
    assert client.get("/api/stocks/FAKE/prediction").status_code == 400
    assert client.get("/api/stocks/FAKE/intelligence").status_code == 400
    assert client.get("/api/stocks/FAKE/backtest").status_code == 400
    assert client.get("/api/sentiment/FAKE").status_code == 400


def test_rate_limiter_uses_x_forwarded_for_and_read_write_limits(monkeypatch):
    counts = {}

    class FakePipe:
        def __init__(self):
            self.keys = []

        def incr(self, key):
            self.keys.append(key)

        def ttl(self, key):
            self.keys.append(key)

        def execute(self):
            key = self.keys[0]
            counts[key] = counts.get(key, 0) + 1
            return counts[key], 60

    fake_redis = MagicMock()
    fake_redis.pipeline.side_effect = lambda: FakePipe()
    monkeypatch.setattr(main, "redis_client", fake_redis)
    monkeypatch.setattr(main, "RATE_LIMIT_MAX_REQUESTS", 2)

    # Uvicorn accepts forwarded headers only from the explicitly trusted proxy.
    proxied = TestClient(ProxyHeadersMiddleware(main.app, trusted_hosts=["testclient", "10.0.0.1"]))
    # Same client IP via trusted proxy hits 429 on 3rd read
    headers_a = {"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}
    assert proxied.get("/api/stocks/AAPL/backtest", headers=headers_a).status_code in (200, 404)
    assert proxied.get("/api/stocks/AAPL/backtest", headers=headers_a).status_code in (200, 404)
    res_429 = proxied.get("/api/stocks/AAPL/backtest", headers=headers_a)
    assert res_429.status_code == 429

    # Different client IP behind the same proxy still has its own bucket
    headers_b = {"X-Forwarded-For": "198.51.100.25, 10.0.0.1"}
    assert proxied.get("/api/stocks/AAPL/backtest", headers=headers_b).status_code in (200, 404)

    # Untrusted direct connections cannot escape the limit by changing headers.
    assert client.get("/api/stocks/AAPL/backtest", headers=headers_a).status_code == 200
    assert client.get("/api/stocks/AAPL/backtest", headers=headers_b).status_code == 200
    response = client.get("/api/stocks/AAPL/backtest", headers={"X-Real-IP": "192.0.2.7"})
    assert response.status_code == 429


def test_slow_redis_does_not_block_other_requests(monkeypatch):
    """The rate limiter's Redis round trip must not freeze the event loop."""

    class SlowPipe:
        def incr(self, key):
            pass

        def ttl(self, key):
            pass

        def execute(self):
            time.sleep(0.5)  # a slow or unreachable Redis
            return 1, 60

    fake_redis = MagicMock()
    fake_redis.pipeline.side_effect = lambda: SlowPipe()
    monkeypatch.setattr(main, "redis_client", fake_redis)

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            # Both times are measured from the same starting point. If the limiter blocks the
            # loop, even the sleep below cannot wake up until the Redis call has finished.
            start = time.perf_counter()

            async def timed(path):
                response = await ac.get(path)
                return response.status_code, time.perf_counter() - start

            # Start the rate-limited request first, then an exempt one while it waits on Redis
            slow_task = asyncio.create_task(timed("/api/stocks/AAPL/backtest"))
            await asyncio.sleep(0.05)
            fast = await timed("/openapi.json")
            slow = await slow_task
            return fast, slow

    (fast_status, fast_done_at), (slow_status, slow_done_at) = asyncio.run(scenario())
    assert fast_status == 200
    assert slow_status in (200, 404)
    assert slow_done_at >= 0.5
    # Before the fix the exempt request could not finish until the 0.5 s Redis call ended
    assert fast_done_at < 0.4


def test_redis_outage_fails_open_and_logs_warning(monkeypatch, caplog):
    fake_redis = MagicMock()
    fake_redis.pipeline.side_effect = ConnectionError("redis down")
    monkeypatch.setattr(main, "redis_client", fake_redis)
    monkeypatch.setattr(main, "_last_redis_warning", float("-inf"))

    with caplog.at_level(logging.WARNING, logger="streamquant.api"):
        assert client.get("/api/stocks/AAPL/backtest").status_code in (200, 404)
        assert client.get("/api/stocks/AAPL/backtest").status_code in (200, 404)

    warnings = [r for r in caplog.records if "Rate limiter unavailable" in r.getMessage()]
    assert len(warnings) == 1  # logged once, not on every request


def test_warns_once_when_forwarded_header_is_not_trusted(monkeypatch, caplog):
    fake_redis = MagicMock()
    fake_redis.pipeline.return_value.execute.return_value = (1, 60)
    monkeypatch.setattr(main, "redis_client", fake_redis)
    monkeypatch.setattr(main, "_proxy_warning_logged", False)
    headers = {"X-Forwarded-For": "203.0.113.10"}

    with caplog.at_level(logging.WARNING, logger="streamquant.api"):
        client.get("/api/stocks/AAPL/backtest", headers=headers)
        client.get("/api/stocks/AAPL/backtest", headers=headers)

    warnings = [r for r in caplog.records if "FORWARDED_ALLOW_IPS" in r.getMessage()]
    assert len(warnings) == 1


def test_no_proxy_warning_when_forwarded_header_is_trusted(monkeypatch, caplog):
    fake_redis = MagicMock()
    fake_redis.pipeline.return_value.execute.return_value = (1, 60)
    monkeypatch.setattr(main, "redis_client", fake_redis)
    monkeypatch.setattr(main, "_proxy_warning_logged", False)
    proxied = TestClient(ProxyHeadersMiddleware(main.app, trusted_hosts=["testclient"]))

    with caplog.at_level(logging.WARNING, logger="streamquant.api"):
        proxied.get("/api/stocks/AAPL/backtest", headers={"X-Forwarded-For": "203.0.113.10"})

    assert not [r for r in caplog.records if "FORWARDED_ALLOW_IPS" in r.getMessage()]


def test_cors_allows_configured_origin_and_options_not_rate_limited():
    origin = main.CORS_ORIGINS[0]
    res = client.options(
        "/api/stocks/AAPL/backtest",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == origin


@patch("backend.main.refresh_news_headlines_task.delay")
@patch("backend.main.redis_client")
def test_headlines_cache_miss_does_not_scrape_synchronously(mock_redis, mock_delay, monkeypatch):
    monkeypatch.setenv("ENABLE_CELERY", "true")
    mock_redis.get.return_value = None
    mock_redis.set.return_value = True

    res = client.get("/api/news/headlines?ticker=AAPL&limit=5")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "WARMING_UP"
    assert data["headlines"] == []
    mock_delay.assert_called_once_with("AAPL", 5)
