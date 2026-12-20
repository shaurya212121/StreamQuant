from fastapi import FastAPI, Depends, HTTPException, Query, Request, Header
from typing import Optional
from sqlalchemy.orm import Session
from sqlalchemy import text
import sys
import threading
from pathlib import Path
import xgboost as xgb
import pandas as pd
from celery.result import AsyncResult
import redis
import json
import logging
import math
import secrets
import time
from datetime import datetime, timezone
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
sys.path.append(str(Path(__file__).resolve().parent.parent))
from db.database import SessionLocal
from db.models import StockPrice, StockNewsSentiment, OrderAudit
from backend.worker import REDIS_URL, celery_app, run_batch_sentiment, refresh_news_headlines_task
from pydantic import BaseModel, Field, field_validator
from backend.execution import alpaca_executor
import os
from dotenv import load_dotenv

# Explicitly load root .env file
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

logger = logging.getLogger("streamquant.api")

app = FastAPI(title="StreamQuant API", version="1.0")

# Canonical source of truth for supported model tickers across the platform
SUPPORTED_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA"]

# --- DISTRIBUTED RATE LIMITER (Atomic Redis Fixed Window Counter) ---
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "180"))  # Read requests/min per client IP
RATE_LIMIT_WRITE_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_WRITE_MAX_REQUESTS", "30"))  # Write requests/min per client IP
RATE_LIMIT_WINDOW_SECONDS = 60  # Time window (1 minute)


def _get_client_ip(request: Request) -> str:
    """Use the ASGI client address after Uvicorn's trusted proxy processing."""
    return request.client.host if request.client else "unknown"


# Warn (once per process) when a forwarded client address arrives but Uvicorn did not
# trust it. Behind a hosting proxy that means FORWARDED_ALLOW_IPS is wrong, and every
# visitor is counted under the proxy's address, sharing a single rate-limit bucket.
_proxy_warning_logged = False


def _warn_if_forwarded_header_ignored(request: Request, client_ip: str) -> None:
    global _proxy_warning_logged
    if _proxy_warning_logged:
        return
    forwarded_for = request.headers.get("x-forwarded-for")
    if not forwarded_for:
        return
    forwarded_ips = {part.strip() for part in forwarded_for.split(",")}
    if client_ip not in forwarded_ips:
        _proxy_warning_logged = True
        logger.warning(
            "Received X-Forwarded-For from untrusted peer %s; rate limits count it as the client. "
            "If this server runs behind a reverse proxy, set FORWARDED_ALLOW_IPS to the proxy's "
            "addresses, otherwise all visitors share one rate-limit bucket.",
            client_ip,
        )


# Log Redis failures at most once a minute so an outage is visible without flooding logs
_REDIS_WARNING_INTERVAL_SECONDS = 60.0
_last_redis_warning = float("-inf")


def _check_rate_limit(rate_key: str) -> tuple[int, int]:
    """Increment the fixed-window counter and return (count, ttl).

    Uses the blocking Redis client, so the middleware runs it in a worker thread
    to keep the event loop free while waiting on the network.
    """
    pipe = redis_client.pipeline()
    pipe.incr(rate_key)
    pipe.ttl(rate_key)
    requests_count, ttl = pipe.execute()
    if ttl == -1:
        redis_client.expire(rate_key, RATE_LIMIT_WINDOW_SECONDS)
        ttl = RATE_LIMIT_WINDOW_SECONDS
    return requests_count, ttl


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    # Protect API and trading endpoints from burst/broker exhaustion while supporting high-frequency cached reads
    global _last_redis_warning
    exempt_paths = {"/", "/docs", "/redoc", "/openapi.json"}
    if request.method != "OPTIONS" and request.url.path not in exempt_paths:
        client_ip = _get_client_ip(request)
        _warn_if_forwarded_header_ignored(request, client_ip)
        is_write = request.method in {"POST", "PUT", "PATCH", "DELETE"}
        limit = RATE_LIMIT_WRITE_MAX_REQUESTS if is_write else RATE_LIMIT_MAX_REQUESTS
        bucket = "write" if is_write else "read"
        rate_key = f"rate_limit:{bucket}:{client_ip}"

        try:
            requests_count, ttl = await run_in_threadpool(_check_rate_limit, rate_key)
            if requests_count > limit:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Too Many Requests",
                        "message": f"Rate limit exceeded ({limit} req/min). Try again in {max(1, ttl)} seconds."
                    }
                )
        except Exception as exc:
            # Fail-open: If Redis is down, don't block legitimate user traffic, but say so
            now = time.monotonic()
            if now - _last_redis_warning >= _REDIS_WARNING_INTERVAL_SECONDS:
                _last_redis_warning = now
                logger.warning("Rate limiter unavailable, allowing requests through: %s", exc)

    response = await call_next(request)
    return response


# Register CORS after rate_limit_middleware so CORS headers apply even to 429/4xx responses
_raw_cors_origins = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
if _raw_cors_origins:
    CORS_ORIGINS = [origin.strip().rstrip("/") for origin in _raw_cors_origins.split(",") if origin.strip()]
else:
    CORS_ORIGINS = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-KEY"],
)
# Connect to Redis using shared resolution helper (supports REDIS_URL or Upstash REST vars)
redis_client = redis.from_url(REDIS_URL, socket_timeout=0.5, socket_connect_timeout=0.5)

# In-memory cache to load model files once into RAM instead of reading from disk on every HTTP request
LOADED_MODELS = {}
_model_cache_lock = threading.Lock()

def get_loaded_model(ticker: str):
    ticker = ticker.upper()
    if ticker in LOADED_MODELS:
        return LOADED_MODELS[ticker]
    with _model_cache_lock:
        if ticker not in LOADED_MODELS:
            model_path = Path(__file__).resolve().parent.parent / "ml_models" / f"{ticker}_xgb_model.json"
            if not model_path.exists():
                return None
            m = xgb.XGBClassifier()
            m.load_model(str(model_path))
            LOADED_MODELS[ticker] = m
    return LOADED_MODELS.get(ticker)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def validate_supported_ticker(ticker: str) -> str:
    """Restrict ticker parameters to SUPPORTED_TICKERS to block arbitrary paths/tasks."""
    clean = ticker.strip().upper()
    if clean not in SUPPORTED_TICKERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported ticker '{ticker}'. Supported: {', '.join(SUPPORTED_TICKERS)}"
        )
    return clean


def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """Constant-time API key verification preventing timing attacks and public defaults."""
    expected_key = os.getenv("STREAMQUANT_API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=500,
            detail="Server security configuration error: STREAMQUANT_API_KEY is not configured."
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Missing or invalid X-API-KEY header."
        )


# Volume spikes beyond this many standard deviations are flagged as anomalies (all endpoints)
ANOMALY_Z_THRESHOLD = 3.0

# The direction model behind the BUY/SELL labels did not beat an "always up" baseline in
# the 8,958-call audit (README). Labels are kept because order checks depend on them, but
# every response that carries them is marked experimental.
DIRECTION_SIGNAL_DISCLAIMER = (
    "Experimental: the direction model did not beat an always-up baseline in historical "
    "testing. Not investment advice."
)

# Feature order the models were trained on (ml_models/train_xgb.py). Only used if a
# model file has no saved feature names; normally the model's own names are used.
MODEL_FEATURES = [
    "sma_ratio", "macd", "rsi", "daily_return",
    "volume_z_score", "rolling_sharpe", "rolling_max_drawdown", "atr_20",
]


def build_feature_frame(record, model) -> tuple[Optional[pd.DataFrame], list[str]]:
    """One-row feature frame for `model` from a StockPrice row, in the model's trained order.

    Strict: if any feature is NULL or non-finite, returns (None, missing_names) instead
    of substituting a default, so callers report UNAVAILABLE rather than predicting
    on made-up inputs.
    """
    feature_names = model.get_booster().feature_names or MODEL_FEATURES
    values = {name: getattr(record, name, None) for name in feature_names}
    missing = [
        name for name, value in values.items()
        if value is None or not math.isfinite(float(value))
    ]
    if missing:
        return None, missing
    return pd.DataFrame([{name: float(v) for name, v in values.items()}], columns=feature_names), []


def predict_trend(model, features: pd.DataFrame) -> tuple[bool, float]:
    """(is_bullish, confidence %) for a feature frame from build_feature_frame."""
    pred = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    return pred == 1, round(float(probabilities[pred] * 100), 2)


def confluence_decision(
    is_bullish: bool,
    news_score: float,
    is_anomaly: bool,
    vol_z: Optional[float],
    confidence_pct: Optional[float] = None,
    sentiment_method: str = "finbert",
    is_sentiment_stale: bool = False
) -> tuple[str, str]:
    """
    Combine ML trend, news sentiment, statistical volume anomaly, and confidence into one (signal, summary).
    - C4 Guard: Keyword lexicon fallback scores are not permitted to trigger STRONG BUY.
    - M3 Guard: Model confidence below 65% caps the signal to CAUTIOUS BUY.
    - Freshness Guard: Sentiment older than 3 days suppresses STRONG BUY to CAUTIOUS BUY (STALE SENTIMENT).
    """
    min_confidence = 65.0
    has_high_confidence = confidence_pct is None or confidence_pct >= min_confidence
    is_verified_finbert = (sentiment_method == "finbert")

    if is_bullish and news_score > 0.15 and not is_anomaly:
        if not is_verified_finbert:
            return "CAUTIOUS BUY", "Technical trend is Bullish, but sentiment is unverified (lexicon fallback). Evidence is limited."
        if is_sentiment_stale:
            return "CAUTIOUS BUY (STALE SENTIMENT)", "Technical trend is Bullish, but news sentiment is older than 3 days. Evidence is limited."
        if not has_high_confidence:
            return "CAUTIOUS BUY", f"Technical trend is Bullish, but model confidence ({confidence_pct:.1f}%) is below 65% threshold."
        return "STRONG BUY", "Technical trend is Bullish with supportive FinBERT sentiment and stable liquidity."

    if is_bullish and news_score < -0.15:
        return "CAUTIOUS BUY (DIVERGENCE)", "Model predicts upward trend, but news sentiment is Negative. Watch for headline risk."
    if not is_bullish and news_score < -0.15:
        return "STRONG SELL", "Technical trend is Bearish aligned with negative financial news sentiment."
    if not is_bullish and news_score > 0.15:
        return "CAUTIOUS SELL (DIVERGENCE)", "Technical trend is Bearish despite positive news sentiment."
    if is_anomaly:
        z_str = f"{vol_z:.2f}σ" if vol_z is not None else "threshold"
        return "HIGH VOLATILITY ALERT", f"Statistically abnormal volume spike detected ({z_str})."
    return "NEUTRAL / HOLD", "Mixed or balanced indicators across technical and sentiment layers."

@app.get("/")
def health_check():
    checks = {"postgres": "unknown", "redis": "unknown"}
    overall_status = "Online"
    try:
        redis_client.ping()
        checks["redis"] = "connected"
    except Exception:
        checks["redis"] = "disconnected"
        overall_status = "Degraded"
    try:
        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db.close()
        checks["postgres"] = "connected"
    except Exception:
        checks["postgres"] = "disconnected"
        overall_status = "Degraded"
    return {"status": overall_status, "message": "StreamQuant API is operational!", "checks": checks}

@app.get("/api/stocks/{ticker}")
def get_stock_data(ticker: str, limit: int = Query(30, ge=1, le=500), db: Session = Depends(get_db)):
    ticker = validate_supported_ticker(ticker)
    records = (
        db.query(StockPrice)
        .filter(StockPrice.ticker == ticker)
        .order_by(StockPrice.date.desc())
        .limit(limit)
        .all()
    )

    if not records:
        raise HTTPException(
            status_code=404, 
            detail=f"No data found in the database for ticker {ticker}."
        )

    return {"ticker": ticker, "data": records}

# FLAW #11 FIX: Non-blocking DB lookup for FinBERT Sentiment
def worker_enabled() -> bool:
    return os.getenv("ENABLE_CELERY", "false").strip().lower() == "true"


def queue_sentiment(ticker: str) -> bool:
    if not worker_enabled():
        return False
    try:
        run_batch_sentiment.delay(ticker)
        return True
    except Exception:
        logger.warning("Could not queue sentiment for %s", ticker)
        return False


def research_signal(signal: str) -> str:
    if "BUY" in signal:
        return "EXPERIMENTAL UPWARD LEAN"
    if "SELL" in signal:
        return "EXPERIMENTAL DOWNWARD LEAN"
    if signal == "NEUTRAL / HOLD":
        return "NEUTRAL"
    return signal


@app.get("/api/sentiment/{ticker}")
def get_stock_sentiment(ticker: str, db: Session = Depends(get_db)):
    """
    Fast, non-blocking DB lookup. Returns pre-computed FinBERT sentiment in ~2ms.
    Replaces the previous architecture where ML inference blocked the web request.
    """
    ticker = validate_supported_ticker(ticker)
    
    # Query the pre-calculated result written by the background Celery worker
    record = (
        db.query(StockNewsSentiment)
        .filter(StockNewsSentiment.ticker == ticker)
        .order_by(StockNewsSentiment.date.desc())
        .first()
    )
    
    if not record:
        queued = queue_sentiment(ticker)
        detail = "Background analysis queued." if queued else "No analysis available for this close."
        raise HTTPException(status_code=404, detail=f"Sentiment unavailable for {ticker}. {detail}")

    return {
        "ticker": ticker,
        "sentiment_score": record.sentiment_score,
        "positive_prob": record.positive_prob,
        "negative_prob": record.negative_prob,
        "neutral_prob": record.neutral_prob,
        "headline_count": record.headline_count,
        "sentiment_date": str(record.date),
        "cached_db_result": True
    }

@app.post("/api/sentiment/{ticker}/refresh", dependencies=[Depends(verify_api_key)])
def refresh_stock_sentiment(ticker: str):
    """Manually push a symbol to the Celery queue for an out-of-cycle ML sentiment update."""
    clean = validate_supported_ticker(ticker)
    if not worker_enabled():
        raise HTTPException(status_code=503, detail="Background tasks are disabled.")
    task = run_batch_sentiment.delay(clean)
    return {
        "message": f"Background sentiment analysis triggered for {clean}.",
        "task_id": task.id
    }



@app.get("/api/stocks/{ticker}/prediction")
def get_stock_prediction(ticker: str, db: Session = Depends(get_db)):
    ticker = validate_supported_ticker(ticker)
    cache_key = f"prediction:{ticker}"

    try:
        cached_data = redis_client.get(cache_key)
        if cached_data:
            print(f"[CACHE HIT] Returning cached prediction for {ticker} directly from Redis!")
            return json.loads(cached_data)
    except Exception as e:
        print(f"[CACHE WARNING] Redis lookup failed: {e}")

    model_path = Path(__file__).resolve().parent.parent / "ml_models" / f"{ticker}_xgb_model.json"
    
    if not model_path.exists():
        raise HTTPException(
            status_code=404, 
            detail=f"No trained model found for {ticker}. Available models: AAPL, AMZN, GOOGL, MSFT, NVDA, TSLA"
        )
    
    latest_record = (
        db.query(StockPrice)
        .filter(StockPrice.ticker == ticker)
        .order_by(StockPrice.date.desc())
        .first()
    )
    if not latest_record:
        raise HTTPException(
            status_code=404, 
            detail=f"No stock data found in database for {ticker}."
        )
        
    model = get_loaded_model(ticker)
    if not model:
        raise HTTPException(
            status_code=404, 
            detail=f"No trained model found for {ticker}."
        )

    features, missing = build_feature_frame(latest_record, model)
    if features is None:
        # Not cached, so the prediction appears as soon as the features are ingested
        return {
            "ticker": ticker,
            "status": "UNAVAILABLE",
            "reason": f"Insufficient historical data: missing features {missing}",
            "missing_features": missing,
            "latest_close": latest_record.close,
            "trend_prediction": "UNAVAILABLE",
            "confidence_pct": None,
            "volume_z_score": latest_record.volume_z_score,
            "is_volume_anomaly": None,
            "date": str(latest_record.date),
            "cached": False
        }

    is_bullish, confidence = predict_trend(model, features)
    is_anomaly = bool(latest_record.volume_z_score > ANOMALY_Z_THRESHOLD)

    result = {
        "ticker": ticker,
        "status": "OK",
        "reason": None,
        "latest_close": latest_record.close,
        "trend_prediction": "BULLISH" if is_bullish else "BEARISH",
        "confidence_pct": confidence,
        "volume_z_score": latest_record.volume_z_score,
        "is_volume_anomaly": is_anomaly,
        "date": str(latest_record.date),
        "cached": False
    }

    try:
        cached_payload = result.copy()
        cached_payload["cached"] = True
        redis_client.setex(cache_key, 300, json.dumps(cached_payload))
        print(f"[CACHE SAVED] Saved {ticker} prediction in Redis for 300 seconds.")
    except Exception as e:
        print(f"[CACHE WARNING] Redis save failed: {e}")

    return result

@app.get("/api/tasks/{task_id}", dependencies=[Depends(verify_api_key)])
def get_task_status(task_id: str):
    """
    Check the live status and result of any background Celery ML task.
    """
    if not worker_enabled():
        raise HTTPException(status_code=503, detail="Background tasks are disabled.")
    task_result = AsyncResult(task_id, app=celery_app)
    
    response = {
        "task_id": task_id,
        "status": task_result.status,
    }
    
    if task_result.status == "SUCCESS":
        response["result"] = task_result.result
    elif task_result.status == "FAILURE":
        response["error"] = "Task execution failed" 
        
    return response

# =====================================================================
# UNIFIED INTELLIGENCE GATEWAY (Aggregated AI + Quant + Sentiment)
# =====================================================================
# =====================================================================
# UNIFIED INTELLIGENCE GATEWAY (Aggregated AI + Quant + Sentiment)
# =====================================================================
def compute_unified_intelligence_data(ticker: str, db: Session, use_cache: bool = True) -> dict:
    """
    Consolidates XGBoost trend prediction, SHAP feature drivers, Volume Z-Score 
    anomaly alerts, and FinBERT news sentiment into a single unified payload.
    Used by both the GET /intelligence API route and POST /execute-trade validation.
    """
    ticker = validate_supported_ticker(ticker)
    cache_key = f"intelligence:{worker_enabled()}:{ticker}"

    # 1. Check Upstash Redis Cache First (< 10ms response)
    if use_cache:
        try:
            cached_data = redis_client.get(cache_key)
            if cached_data:
                print(f"[CACHE HIT] Returning unified intelligence for {ticker} from Redis!")
                return json.loads(cached_data)
        except Exception as e:
            print(f"[CACHE WARNING] Redis lookup failed: {e}")

    # 2. Query Latest Price & Technical Features from PostgreSQL
    latest_price = (
        db.query(StockPrice)
        .filter(StockPrice.ticker == ticker)
        .order_by(StockPrice.date.desc())
        .first()
    )
    if not latest_price:
        raise HTTPException(
            status_code=404,
            detail=f"No price records found for ticker '{ticker}' in database."
        )

    # 3. Load Trained XGBoost Model
    model = get_loaded_model(ticker)
    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"No trained XGBoost model found for '{ticker}'. Available: {', '.join(SUPPORTED_TICKERS)}."
        )

    # 4. Build the feature vector exactly as the model was trained (strict: no defaults)
    features_df, missing = build_feature_frame(latest_price, model)
    ml_available = features_df is not None

    # 5-6. XGBoost inference and SHAP top-3 drivers (only on real features)
    top_drivers = []
    confidence_pct = None
    is_bullish = False
    if ml_available:
        is_bullish, confidence_pct = predict_trend(model, features_df)
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(features_df)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]
            shap_vals = shap_vals[0] if shap_vals.ndim > 1 else shap_vals

            contributions = []
            for name, val, s_val in zip(features_df.columns, features_df.iloc[0], shap_vals):
                contributions.append({
                    "feature": name,
                    "current_value": round(float(val), 4),
                    "shap_impact": round(float(s_val), 4)
                })
            contributions.sort(key=lambda x: abs(x["shap_impact"]), reverse=True)
            top_drivers = contributions[:3]
        except Exception as e:
            # No made-up drivers: an empty list means explainability is unavailable
            print(f"[SHAP NOTICE] Explainability unavailable: {e}")

    # 7. Evaluate Statistical Volume Anomaly (Z > ANOMALY_Z_THRESHOLD)
    vol_z = latest_price.volume_z_score
    if vol_z is None:
        is_anomaly = None
        anomaly_alert = "Unavailable: volume z-score not computed yet"
    else:
        is_anomaly = bool(vol_z > ANOMALY_Z_THRESHOLD)
        anomaly_alert = (
            f"VOLUME ANOMALY DETECTED: Volume is +{vol_z:.2f}σ above 20-day mean"
            if is_anomaly else "Normal institutional liquidity"
        )

    # 8. Query Pre-Computed FinBERT News Sentiment with Provenance and Freshness
    sentiment_record = (
        db.query(StockNewsSentiment)
        .filter(StockNewsSentiment.ticker == ticker)
        .order_by(StockNewsSentiment.date.desc())
        .first()
    )
    current_date_val = datetime.now(timezone.utc).date()
    is_sentiment_stale = False
    if sentiment_record:
        sent_method = getattr(sentiment_record, "method", "finbert")
        sent_date = sentiment_record.date
        sent_date_val = sent_date.date() if hasattr(sent_date, "date") else sent_date
        sent_age_days = (current_date_val - sent_date_val).days if sent_date_val else 0
        if sent_age_days > 3:
            is_sentiment_stale = True

        sentiment_data = {
            "sentiment_score": round(float(sentiment_record.sentiment_score), 4),
            "positive_prob": round(float(sentiment_record.positive_prob), 4),
            "negative_prob": round(float(sentiment_record.negative_prob), 4),
            "neutral_prob": round(float(sentiment_record.neutral_prob), 4),
            "headline_count": sentiment_record.headline_count,
            "method": sent_method,
            "age_days": sent_age_days,
            "is_stale": is_sentiment_stale,
            "status": "AVAILABLE"
        }
    else:
        queued = queue_sentiment(ticker)
        sent_method = "pending" if queued else "unavailable"
        sentiment_data = {
            "sentiment_score": 0.0,
            "positive_prob": 0.33,
            "negative_prob": 0.33,
            "neutral_prob": 0.34,
            "headline_count": 0,
            "method": sent_method,
            "age_days": 0,
            "is_stale": False,
            "status": "PROCESSING_IN_BACKGROUND" if queued else "UNAVAILABLE"
        }

    # 9. Compute Unified Confluence Signal (Combining ML + NLP + Volume)
    if ml_available:
        signal, summary = confluence_decision(
            is_bullish=is_bullish,
            news_score=sentiment_data["sentiment_score"],
            is_anomaly=bool(is_anomaly),
            vol_z=vol_z,
            confidence_pct=confidence_pct,
            sentiment_method=sent_method,
            is_sentiment_stale=is_sentiment_stale
        )
        # Freshness Check 2: Market Price Freshness
        price_date = latest_price.date
        price_date_val = price_date.date() if hasattr(price_date, "date") else price_date
        price_age_days = (current_date_val - price_date_val).days if price_date_val else 0
        if price_age_days > 7:
            summary += f" [Caution: Market price data is {price_age_days} days old]."

        ml_layer = {
            "status": "OK",
            "prediction": "BULLISH" if is_bullish else "BEARISH",
            "confidence_pct": confidence_pct,
            "top_drivers": top_drivers
        }
    else:
        signal = "UNAVAILABLE"
        summary = f"ML trend layer unavailable: insufficient historical data (missing features {missing})."
        ml_layer = {
            "status": "UNAVAILABLE",
            "prediction": "UNAVAILABLE",
            "confidence_pct": None,
            "top_drivers": [],
            "missing_features": missing
        }

    # 10. Construct Final Unified Payload
    response_payload = {
        "ticker": ticker,
        "status": "OK" if ml_available else "UNAVAILABLE",
        "as_of_date": str(latest_price.date),
        "latest_close": round(float(latest_price.close), 2),
        "confluence_decision": {
            "signal": signal,
            "summary": summary,
            "experimental": True,
            "disclaimer": DIRECTION_SIGNAL_DISCLAIMER,
        },
        "ml_trend_layer": ml_layer,
        "statistical_anomaly_layer": {
            "volume_z_score": round(float(vol_z), 2) if vol_z is not None else None,
            "is_anomaly": is_anomaly,
            "alert": anomaly_alert
        },
        "nlp_sentiment_layer": sentiment_data,
        "cached": False
    }

    # 11. Save in Redis with TTL; short TTL for pending background jobs, standard 300s otherwise
    if not ml_available:
        return response_payload

    ttl = 10 if sentiment_data.get("status") == "PROCESSING_IN_BACKGROUND" else 300
    try:
        redis_payload = response_payload.copy()
        redis_payload["cached"] = True
        redis_client.setex(cache_key, ttl, json.dumps(redis_payload))
        print(f"[CACHE SAVED] Cached unified intelligence for {ticker} (TTL: {ttl}s).")
    except Exception as e:
        print(f"[CACHE WARNING] Failed to cache in Redis: {e}")

    return response_payload


@app.get("/api/stocks/{ticker}/intelligence")
def get_unified_stock_intelligence(ticker: str, db: Session = Depends(get_db)):
    """API Gateway endpoint exposing unified cross-layer intelligence."""
    result = compute_unified_intelligence_data(ticker, db)
    decision = result["confluence_decision"]
    internal = decision["signal"]
    public = {**decision, "signal": research_signal(internal), "paper_buy_eligible": internal == "STRONG BUY"}
    return {**result, "confluence_decision": public}


class TradeRequest(BaseModel):
    symbol: str = Field(..., json_schema_extra={"example": "AAPL"})
    side: Optional[str] = Field("BUY", json_schema_extra={"example": "BUY"}, description="Order side: 'BUY' or 'SELL'.")
    qty: Optional[float] = Field(None, gt=0, json_schema_extra={"example": 10.0}, description="Manual share count. If None or sizing_mode='auto', dynamic risk sizing is used.")
    sizing_mode: Optional[str] = Field("auto", json_schema_extra={"example": "auto"}, description="Execution mode: 'auto' (AI conviction-weighted risk sizing) or 'manual'.")
    signal: Optional[str] = Field(None, description="DEPRECATED: Signal is verified server-side from live intelligence.")
    confidence_pct: Optional[float] = Field(None, description="DEPRECATED: Conviction is verified server-side from live model.")

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, v: str) -> str:
        clean = v.strip().upper()
        if clean not in SUPPORTED_TICKERS:
            raise ValueError(f"Invalid stock ticker '{v}'. Execution strictly restricted to model assets: {', '.join(SUPPORTED_TICKERS)}")
        return clean

    @field_validator("side")
    @classmethod
    def validate_side(cls, v: Optional[str]) -> str:
        clean = (v or "BUY").strip().upper()
        if clean not in ["BUY", "SELL"]:
            raise ValueError(f"Invalid order side '{v}'. Must be 'BUY' or 'SELL'.")
        return clean


@app.get("/portfolio-summary", dependencies=[Depends(verify_api_key)])
def get_portfolio_summary():
    """
    Exposes paper account metrics (cash balance, total equity, buying power) 
    to the Streamlit frontend portfolio dashboard.
    """
    return alpaca_executor.get_account_portfolio()


@app.get("/recent-orders", dependencies=[Depends(verify_api_key)])
def get_recent_orders():
    """
    Exposes recent filled and active order logs for compliance audit trails.
    """
    return alpaca_executor.get_recent_orders()


@app.post("/execute-trade", dependencies=[Depends(verify_api_key)])
def execute_trade(request: TradeRequest, db: Session = Depends(get_db)):
    """
    Executes a paper market order based on server-verified model confluence.
    Client-provided signals and confidence percentages are discarded; verified values
    are strictly calculated on the server using live XGBoost and FinBERT data.
    """
    clean_symbol = request.symbol.upper()
    order_side = (request.side or "BUY").upper()

    # 1. Server-side confluence verification (eliminates C1 & C2 risk)
    intel = compute_unified_intelligence_data(clean_symbol, db, use_cache=False)
    if intel.get("status") != "OK":
        raise HTTPException(
            status_code=400,
            detail=f"Trade rejected: Model intelligence for {clean_symbol} is currently UNAVAILABLE."
        )

    verified_signal = intel["confluence_decision"]["signal"]
    verified_conf = float(intel["ml_trend_layer"]["confidence_pct"] or 0.0)
    sentiment_score = float(intel.get("nlp_sentiment_layer", {}).get("sentiment_score", 0.0))
    sentiment_method = str(intel.get("nlp_sentiment_layer", {}).get("method", "finbert"))

    # 2. Risk Gate: BUY orders require verified STRONG BUY with >=65% confidence
    if order_side == "BUY":
        if verified_signal != "STRONG BUY":
            raise HTTPException(
                status_code=400,
                detail=f"Trade rejected: Verified server signal is '{verified_signal}'. Execution strictly requires STRONG BUY."
            )
        if verified_conf < 65.0:
            raise HTTPException(
                status_code=400,
                detail=f"Trade rejected: Verified confidence ({verified_conf:.1f}%) is below 65% institutional threshold."
            )
        if sentiment_method == "lexicon_fallback":
            raise HTTPException(
                status_code=400,
                detail="Trade rejected: Sentiment was derived from unverified keyword fallback; STRONG BUY execution blocked."
            )

    # 3. Route through execution engine (position-aware, market-hours checked, idempotency keyed)
    result = alpaca_executor.execute_trade_signal(
        symbol=clean_symbol,
        signal=verified_signal,
        side=order_side,
        qty=request.qty,
        sizing_mode=request.sizing_mode or "auto",
        confidence_pct=verified_conf
    )

    if not result.get("success", False):
        status_code = result.get("status_code", 400)
        raise HTTPException(status_code=status_code, detail=result.get("error", "Trade execution failed."))

    # 4. Institutional Audit Trail Logging to DB
    try:
        audit_record = OrderAudit(
            client_order_id=result.get("client_order_id", ""),
            broker_order_id=result.get("order_id", ""),
            ticker=clean_symbol,
            side=order_side,
            qty=float(result.get("qty", 0.0)),
            executed_price=float(result.get("executed_price", 0.0)),
            signal=verified_signal,
            confidence_pct=verified_conf,
            sentiment_score=sentiment_score,
            sentiment_method=sentiment_method,
            status=result.get("status", "SUBMITTED")
        )
        db.add(audit_record)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"[AUDIT WARNING] Failed to persist order audit record: {e}")

    return result

# =====================================================================
# BACKTEST RESULTS ENDPOINT (Reads pre-computed OOS metrics & curves)
# =====================================================================
@app.get("/api/stocks/{ticker}/backtest")
def get_backtest_results(ticker: str):
    """
    Return pre-computed out-of-sample backtest metrics and equity curve
    data for the given ticker. Data is generated by ml_models/backtest.py.
    """
    ticker = validate_supported_ticker(ticker)
    results_dir = (Path(__file__).resolve().parent.parent / "ml_models" / "backtest_results").resolve()

    # Load metrics JSON
    metrics_path = (results_dir / f"{ticker}_backtest_metrics.json").resolve()
    if not metrics_path.is_relative_to(results_dir):
        raise HTTPException(status_code=400, detail="Invalid ticker path.")
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No backtest results found for {ticker}. Run backtest.py first."
        )

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    # Load equity curve CSV
    curve_path = (results_dir / f"{ticker}_equity_curve.csv").resolve()
    equity_curve = []
    if curve_path.is_relative_to(results_dir) and curve_path.exists():
        import csv
        with open(curve_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                equity_curve.append({
                    "date": row["date"],
                    "strategy_equity": round(float(row["strategy_equity"]), 2),
                    "buyhold_equity": round(float(row["buyhold_equity"]), 2),
                })

    return {
        "ticker": ticker,
        "metrics": metrics,
        "equity_curve": equity_curve
    }


# =====================================================================
# MULTI-STOCK MARKET OVERVIEW GRID ENDPOINT (Side-by-side all 6 tickers)
# =====================================================================
@app.get("/api/market/overview")
def get_market_overview(db: Session = Depends(get_db)):
    """
    Multi-Stock Comparison Table endpoint:
    Returns overview grid data for all 6 tickers (AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA) side-by-side:
    Ticker | Latest Price | 1-Day Change ($ and %) | AI Confluence Signal | Confidence % | Anomaly Alert
    """
    cache_key = "market_overview_research_v2"
    try:
        cached = redis_client.get(cache_key)
        if cached:
            return json.loads(cached)
    except Exception:
        pass

    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA"]
    overview_list = []
    for sym in tickers:
        try:
            overview_list.append(_overview_row(sym, db))
        except Exception as e:
            print(f"[OVERVIEW ERROR] {sym}: {e}")
            overview_list.append(_unavailable_overview_row(sym, "Unexpected error while computing market overview"))

    # Only cache a fully available grid, so it recovers as soon as data or models are back
    if all(row["status"] == "OK" for row in overview_list):
        try:
            redis_client.setex(cache_key, 60, json.dumps(overview_list))
        except Exception:
            pass

    return overview_list


def _price_fields(latest_close: float, prev_close: float, as_of_date: str, source: str) -> dict:
    latest_price = round(float(latest_close), 2)
    prev_price = round(float(prev_close), 2)
    dollar_change = round(latest_price - prev_price, 2)
    return {
        "latest_price": latest_price,
        "dollar_change": dollar_change,
        "pct_change": round((dollar_change / prev_price) * 100, 2) if prev_price > 0 else None,
        "as_of_date": as_of_date,
        "price_source": source,
    }


def _yfinance_price_fields(sym: str) -> Optional[dict]:
    """Real prices from Yahoo when the database has none. Prices only, never signals."""
    try:
        import yfinance as yf
        hist = yf.Ticker(sym).history(period="5d")
    except Exception as e:
        print(f"[OVERVIEW] yfinance price fallback failed for {sym}: {e}")
        return None
    if len(hist) < 2:
        return None
    return _price_fields(
        hist["Close"].iloc[-1], hist["Close"].iloc[-2], str(hist.index[-1].date()), "yfinance"
    )


def _unavailable_overview_row(sym: str, reason: str, price_fields: Optional[dict] = None) -> dict:
    """Overview row with no signal. Price fields are filled only if real prices are known."""
    row = {
        "ticker": sym,
        "status": "UNAVAILABLE",
        "reason": reason,
        "latest_price": None,
        "dollar_change": None,
        "pct_change": None,
        "confluence_signal": "UNAVAILABLE",
        "signal_experimental": True,
        "confidence_pct": None,
        "anomaly_alert": "Unavailable",
        "is_anomaly": None,
        "volume_z_score": None,
        "as_of_date": None,
        "price_source": None,
    }
    if price_fields:
        row.update(price_fields)
    return row


def _overview_row(sym: str, db: Session) -> dict:
    """One market-overview row: real prediction from all trained features, or UNAVAILABLE."""
    try:
        records = (
            db.query(StockPrice)
            .filter(StockPrice.ticker == sym)
            .order_by(StockPrice.date.desc())
            .limit(2)
            .all()
        )
    except Exception as e:
        db.rollback()
        print(f"[OVERVIEW] Database query failed for {sym}: {e}")
        records = []

    if len(records) < 2:
        return _unavailable_overview_row(
            sym, "No price history in database", _yfinance_price_fields(sym)
        )

    latest, prev = records
    price = _price_fields(latest.close, prev.close, str(latest.date), "database")

    model = get_loaded_model(sym)
    if model is None:
        return _unavailable_overview_row(sym, f"No trained model for {sym}", price)

    features, missing = build_feature_frame(latest, model)
    if features is None:
        return _unavailable_overview_row(
            sym, f"Insufficient historical data: missing features {missing}", price
        )

    try:
        is_bullish, confidence_pct = predict_trend(model, features)
    except Exception as e:
        print(f"[OVERVIEW] Model inference failed for {sym}: {e}")
        return _unavailable_overview_row(sym, f"Model inference failed: {e}", price)

    # Same stored feature the model was trained on, and the same threshold as other endpoints
    vol_z = float(latest.volume_z_score)
    is_anomaly = vol_z > ANOMALY_Z_THRESHOLD

    sent_score = 0.0
    sent_method = "finbert"
    try:
        sent_record = (
            db.query(StockNewsSentiment)
            .filter(StockNewsSentiment.ticker == sym)
            .order_by(StockNewsSentiment.date.desc())
            .first()
        )
        if sent_record:
            sent_score = float(sent_record.sentiment_score)
            sent_method = getattr(sent_record, "method", "finbert")
    except Exception:
        db.rollback()

    signal, _ = confluence_decision(
        is_bullish=is_bullish,
        news_score=sent_score,
        is_anomaly=is_anomaly,
        vol_z=vol_z,
        confidence_pct=confidence_pct,
        sentiment_method=sent_method
    )

    return {
        "ticker": sym,
        "status": "OK",
        "reason": None,
        **price,
        "confluence_signal": research_signal(signal),
        "signal_experimental": True,
        "confidence_pct": confidence_pct,
        "anomaly_alert": f"🚨 Volume Spike ({vol_z:+.2f}σ)" if is_anomaly else f"Normal ({vol_z:+.2f}σ)",
        "is_anomaly": is_anomaly,
        "volume_z_score": round(vol_z, 2),
    }


# =====================================================================
# FINBERT NEWS TICKER ENDPOINT (Top 5 headlines with sentiment badges)
# =====================================================================
@app.get("/api/news/headlines")
def get_news_headlines(ticker: Optional[str] = None, limit: int = Query(5, ge=1, le=20)):
    """
    Returns latest news headlines scored with FinBERT sentiment.
    Non-blocking: reads directly from Redis cache and triggers asynchronous Celery refresh
    behind a cooldown without running synchronous external fetches on public cache misses.
    """
    clean_ticker = validate_supported_ticker(ticker) if ticker else None
    cache_key = f"headlines_sentiment_{clean_ticker or 'ALL'}_{limit}"

    try:
        cached = redis_client.get(cache_key)
        if cached:
            return json.loads(cached)
    except Exception:
        pass

    unavailable = {"ticker": clean_ticker or "ALL", "status": "UNAVAILABLE", "count": 0, "headlines": []}
    if not worker_enabled():
        return unavailable

    # Trigger asynchronous background refresh at most once per cooldown window
    cooldown_key = f"headlines_refresh_cooldown:{clean_ticker or 'ALL'}:{limit}"
    should_enqueue = True
    try:
        should_enqueue = bool(redis_client.set(cooldown_key, "1", nx=True, ex=120))
    except Exception:
        return unavailable

    if should_enqueue:
        try:
            refresh_news_headlines_task.delay(clean_ticker, limit)
        except Exception as e:
            logger.warning("Could not queue headlines")
            return unavailable

    return {
        "ticker": clean_ticker or "ALL",
        "status": "WARMING_UP",
        "count": 0,
        "headlines": []
    }


@app.get("/api/stocks/{ticker}/risk")
def get_risk(ticker: str, db: Session = Depends(get_db)):
    """Forecast the session following the latest aligned close."""
    from sqlalchemy import func
    from ml_models.risk import forecast

    ticker = validate_supported_ticker(ticker)
    prices = db.query(
        StockPrice.date, StockPrice.ticker, StockPrice.close, StockPrice.high,
        StockPrice.low, StockPrice.volume,
        func.row_number().over(partition_by=StockPrice.ticker,
                               order_by=StockPrice.date.desc()).label("rank")
    ).filter(StockPrice.ticker.in_(SUPPORTED_TICKERS)).subquery()
    rows = db.query(prices).filter(prices.c.rank <= 200).all()
    try:
        return forecast([tuple(row[:6]) for row in rows], ticker)
    except (ValueError, OSError, xgb.core.XGBoostError) as exc:
        raise HTTPException(503, detail="Risk model or aligned price history unavailable") from exc
