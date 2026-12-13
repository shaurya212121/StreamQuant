from celery import Celery
from celery.schedules import crontab
from typing import Optional
import random
import sys
import time
import ssl  
import os
from pathlib import Path
from dotenv import load_dotenv

# Explicitly load root .env file
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)


def resolve_redis_url() -> str:
    """Resolve Redis connection URI from REDIS_URL or Upstash REST credentials."""
    explicit = os.getenv("REDIS_URL", "").strip().strip('"').strip("'")
    if explicit:
        return explicit

    upstash_url = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().strip('"').strip("'")
    upstash_token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip().strip('"').strip("'")
    if upstash_url and upstash_token:
        host = upstash_url.replace("https://", "").replace("http://", "").rstrip("/")
        return f"rediss://default:{upstash_token}@{host}:6379"

    return "redis://localhost:6379"


REDIS_URL = resolve_redis_url()


def redis_ssl_settings(url: str) -> dict:
    """Celery TLS settings for the given Redis URL.

    TLS is enabled only for rediss:// URLs (e.g. Upstash), with certificate
    verification on. Plain redis:// (local Docker Redis) gets no TLS settings,
    because Celery refuses to start when SSL options are paired with redis://.
    """
    if not url.startswith("rediss://"):
        return {}
    tls = {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    return {"broker_use_ssl": tls, "redis_backend_use_ssl": tls}


celery_app = Celery(
    "streamquant_worker",
    broker=REDIS_URL,
    backend=REDIS_URL
)

celery_app.conf.update(
    **redis_ssl_settings(REDIS_URL),
    # Fail fast when broker or result backend is unreachable instead of stalling FastAPI on .delay()
    task_publish_retry=False,
    broker_connection_retry=False,
    broker_connection_retry_on_startup=False,
    broker_transport_options={
        "socket_connect_timeout": 1,
        "socket_timeout": 1,
        "retry_on_timeout": False,
    },
    result_backend_transport_options={
        "retry_policy": {"timeout": 1.0, "max_retries": 0},
    },
    # Daily market-close ingestion (US equities close 4:00 PM New York time, DST-aware)
    timezone="America/New_York",
    enable_utc=True,
    beat_schedule={
        "daily-market-close-ingestion": {
            "task": "backend.worker.run_daily_data_pipeline",
            # FLAW #9 FIX: Shifted minute=0 to minute=15 to bypass the 4:00 PM closing auction data race
            "schedule": crontab(hour=16, minute=15, day_of_week="mon-fri"),
        },
        "daily-sentiment-batch-processing": {
            "task": "backend.worker.run_all_symbols_sentiment",
            # Run nightly to pre-compute FinBERT sentiment for the next day
            "schedule": crontab(hour=2, minute=0),
        }
    },
)

# Ingestion retry policy: 60s, 120s, 240s, 480s, 960s (plus jitter) ≈ 31 min worst case,
# long enough to ride out a Yahoo Finance rate-limit window.
INGEST_MAX_RETRIES = 5
INGEST_BACKOFF_BASE_SECONDS = 60
INGEST_BACKOFF_MAX_SECONDS = 30 * 60


def retry_countdown(retries: int) -> float:
    """Exponential backoff with jitter for the given number of retries so far.

    The delay doubles each attempt (capped), and half of it is randomised so
    tickers throttled at the same moment don't all retry in lock-step.
    """
    delay = min(INGEST_BACKOFF_BASE_SECONDS * (2 ** retries), INGEST_BACKOFF_MAX_SECONDS)
    return delay / 2 + random.uniform(0, delay / 2)


def _ensure_backend_on_path():
    # data_engine uses top-level imports (cleaner, stock), so backend/ must be on sys.path
    backend_dir = str(Path(__file__).resolve().parent)
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)


@celery_app.task(bind=True, max_retries=INGEST_MAX_RETRIES)
def ingest_ticker_task(self, symbol: str):
    """Fetch and store missing bars for one ticker, retrying transient failures with backoff."""
    _ensure_backend_on_path()
    from data_engine import TRANSIENT_ERRORS, ingest_ticker

    try:
        return {"ticker": symbol, "result": ingest_ticker(symbol)}
    except TRANSIENT_ERRORS as exc:
        countdown = retry_countdown(self.request.retries)
        print(
            f"[WORKER] ⏳ {symbol} ingestion failed ({exc}); retry "
            f"{self.request.retries + 1}/{INGEST_MAX_RETRIES} in {countdown:.0f}s"
        )
        raise self.retry(exc=exc, countdown=countdown)


@celery_app.task
def run_daily_data_pipeline():
    """Market-close job: queue one independently-retried ingestion task per ticker.

    Splitting per ticker means a throttled or failing ticker retries on its own
    schedule without blocking or re-running the tickers that already succeeded.
    """
    _ensure_backend_on_path()
    from data_engine import TICKERS

    return {symbol: ingest_ticker_task.delay(symbol).id for symbol in TICKERS}

# FLAW #11 FIX: Decoupled FinBERT execution background task
@celery_app.task(bind=True, max_retries=3, default_retry_delay=60)
def run_batch_sentiment(self, ticker: str):
    """
    Executes the heavy FinBERT sentiment model entirely in the background,
    saving the result to PostgreSQL to avoid blocking the FastAPI event loop.
    """
    ml_dir = str(Path(__file__).resolve().parent.parent / "ml_models")
    if ml_dir not in sys.path:
        sys.path.insert(0, ml_dir)
    from ml_models.sentiment import analyze_and_store
    
    print(f"\n[WORKER] 🚀 Starting Background Sentiment Analysis for {ticker}...")
    try:
        # Executes ML inference and directly writes to DB
        result = analyze_and_store(ticker)
        print(f"[WORKER] ✅ Finished Sentiment Analysis for {ticker}!")
        return {"ticker": ticker, "status": "SENTIMENT_COMPLETE"}
    except Exception as exc:
        print(f"[WORKER] ❌ Failed Sentiment Analysis for {ticker}: {exc}")
        raise self.retry(exc=exc)

@celery_app.task
def run_all_symbols_sentiment():
    active_symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA"]
    for sym in active_symbols:
        run_batch_sentiment.delay(sym)

@celery_app.task
def refresh_news_headlines_task(ticker: Optional[str] = None, limit: int = 5):
    """
    Asynchronously fetches live headlines and scores FinBERT sentiment in Celery,
    caching the final result in Redis so the FastAPI web thread remains completely non-blocking.
    """
    ml_dir = str(Path(__file__).resolve().parent.parent / "ml_models")
    if ml_dir not in sys.path:
        sys.path.insert(0, ml_dir)
    from ml_models.sentiment import fetch_headlines, analyze_headlines_with_method
    import redis
    import json

    active_symbols = [ticker.upper()] if ticker else ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA"]
    all_headlines = []

    for sym in active_symbols:
        try:
            sample_limit = limit if ticker else max(2, (limit // len(active_symbols)) + 1)
            hl = fetch_headlines(sym, limit=sample_limit)
            for h in hl:
                all_headlines.append({"ticker": sym, "text": h})
        except Exception:
            pass

    unique_items = []
    seen = set()
    for item in all_headlines:
        clean_text = item["text"].strip()
        if clean_text not in seen:
            seen.add(clean_text)
            unique_items.append(item)
        if len(unique_items) >= limit:
            break

    texts = [item["text"] for item in unique_items]
    try:
        sentiments, method = analyze_headlines_with_method(texts)
    except Exception:
        sentiments, method = [], "lexicon_fallback"

    headlines_payload = []
    for i, item in enumerate(unique_items):
        if i < len(sentiments):
            s = sentiments[i]
            score = round(float(s.score), 3)
            pos = round(float(s.positive), 3)
            neg = round(float(s.negative), 3)
            neu = round(float(s.neutral), 3)
        else:
            score, pos, neg, neu = 0.0, 0.0, 0.0, 1.0

        badge = "POSITIVE" if score > 0.15 else "NEGATIVE" if score < -0.15 else "NEUTRAL"
        color = "green" if score > 0.15 else "red" if score < -0.15 else "gray"

        headlines_payload.append({
            "ticker": item["ticker"],
            "headline": item["text"],
            "sentiment_score": score,
            "sentiment_label": badge,
            "badge_color": color,
            "positive_prob": pos,
            "negative_prob": neg,
            "neutral_prob": neu,
            "method": method
        })

    payload = {
        "ticker": ticker or "ALL",
        "count": len(headlines_payload),
        "headlines": headlines_payload[:limit]
    }

    cache_key = f"headlines_sentiment_{ticker or 'ALL'}_{limit}"
    try:
        r = redis.from_url(REDIS_URL, socket_timeout=1.0)
        r.setex(cache_key, 600, json.dumps(payload))
    except Exception as e:
        print(f"[WORKER] Failed to cache headlines in Redis: {e}")

    return payload