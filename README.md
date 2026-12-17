# StreamQuant

StreamQuant is a research dashboard for six US equities: AAPL, AMZN, GOOGL, MSFT, NVDA, and TSLA. It combines daily price history, next-session direction signals, volume anomalies, and headline sentiment. The React dashboard shows model confidence, SHAP feature contributions, and saved backtests. The separate Streamlit dashboard also supports Alpaca paper trading.

## How it works

```mermaid
flowchart LR
    Yahoo[Yahoo Finance daily bars] --> Ingest[Validation and feature calculation]
    Beat[Celery Beat] --> Worker[Celery worker]
    Worker --> Ingest
    Ingest --> DB[(PostgreSQL)]
    Worker --> News[FinBERT sentiment]
    News --> DB
    UI[React and Streamlit] --> API[FastAPI]
    API --> DB
    API --> Redis[(Redis cache and broker)]
    Redis --> Worker
    API --> Model[XGBoost and SHAP on cache misses]
```

- **Prices and features.** Celery Beat schedules daily ingestion at 4:15 p.m. New York time on weekdays. The worker fetches Yahoo Finance OHLCV bars, calculates features, validates records, and stores them in PostgreSQL. The dashboard reads the latest stored bar. Its as-of date reflects ingestion freshness.
- **Sentiment and inference.** Celery runs FinBERT headline scoring in the background. FastAPI reads the saved sentiment and computes the XGBoost signal and SHAP contributions in the request path on an intelligence cache miss. Redis caches a standard intelligence response for 300 seconds, or 10 seconds while sentiment processing is pending.
- **Request limits.** Redis implements a fixed-window limit of 30 requests per 60 seconds per client IP for non-exempt routes. The key uses the client address seen by FastAPI. With a reverse proxy, verify how distinct client addresses reach the app before interpreting results. Requests proceed when Redis is unavailable.
- **Paper orders.** Protected routes require a StreamQuant API key. The execution endpoint recomputes confluence and confidence on the server. Buy orders require a verified strong-buy signal and at least 65% model confidence. Keyword-fallback sentiment cannot qualify a buy. The execution lock operates within a single API process.

## Load testing

The committed Locust workload calls intelligence and price-history endpoints with a 7:3 task weighting and a 0.3–1.0 second wait. Locust counts HTTP 429 responses as failures.

| Statistics screenshot | Observed result |
| --- | ---: |
| Concurrent virtual users | 20 |
| Current throughput | 28.9 requests/s |
| Requests / failures | 1,557 / 1,527 (98%) |
| Aggregate median | 28 ms |
| Aggregate p95 / p99 | 190 ms / 9,300 ms |

![Locust statistics for the 20-user run](docs/images/locust_stats.png)

The latency percentiles pool successful and failed requests. The screenshot provides no success-only cache latency measurement or breakdown of failure causes.

![Locust charts showing a later 50-user phase](docs/images/locust_charts.png)

The charts separately show a later snapshot of **50 users, 57.2 requests/s, and 0% failures**. The saved artifacts lack the runtime configuration needed to reproduce that phase. A single source IP under the default working Redis limiter cannot sustain that rate of successful responses. Treat the chart as a historical observation pending a documented rerun.

## Model and backtests

The XGBoost classifier uses eight features: the SMA ratio, MACD, RSI, daily percentage return, volume Z-score, rolling Sharpe, rolling maximum drawdown, and ATR. The intelligence endpoint also reports unusual volume using a rolling Z-score and news sentiment when available. SHAP explains how features contribute to the model output.

The training script refits the final model on all available training history after time-series cross-validation. The primary backtest script trains a separate model on a chronological 70% split and tests it on the remaining 30%. The saved results evaluate that backtest setup. They do not establish the historical hit rate of the model file served by the API.

The primary [backtest summary](ml_models/backtest_results/all_tickers_summary.json) reports **51.38–54.97% directional accuracy** over 362 test sessions per ticker. AMZN, NVDA, and TSLA beat buy-and-hold on that split. AAPL, GOOGL, and MSFT fell short. GOOGL and MSFT each recorded one trade and closely tracked buy-and-hold. The backtest field named win rate measures precision on predicted-up days. It does not measure the share of profitable closed trades.

The older NVDA and TSLA honest-backtest files cover different runs. For example, the older NVDA run reports 4.33% strategy return versus 34.90% buy-and-hold over 136 test sessions. The primary artifacts include the split dates, model parameters, slippage assumption, and commit identifier. These results do not establish a trading edge. An always-up accuracy baseline would need the actual direction labels for the same test window.

## API reference

FastAPI serves interactive documentation at `/docs`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | API, database, and Redis health |
| GET | `/api/market/overview` | Watchlist snapshot |
| GET | `/api/stocks/{ticker}` | Stored daily OHLCV and features |
| GET | `/api/stocks/{ticker}/prediction` | Direction and volume anomaly |
| GET | `/api/stocks/{ticker}/intelligence` | Signal, confidence, SHAP, sentiment, and anomaly |
| GET | `/api/stocks/{ticker}/backtest` | Saved metrics and equity curves |
| GET | `/api/news/headlines` | Headlines with sentiment labels |
| GET | `/api/sentiment/{ticker}` | Stored headline sentiment |
| POST | `/api/sentiment/{ticker}/refresh` | Queue a sentiment refresh |
| GET | `/api/tasks/{task_id}` | Check a background task |
| POST | `/execute-trade` | Submit an Alpaca paper order |
| GET | `/portfolio-summary` | Paper account summary |
| GET | `/recent-orders` | Recent broker orders |

## Run locally

1. Clone the repo and run the following commands from its root.

   ```bash
   git clone https://github.com/shaurya212121/StreamQuant.git
   cd StreamQuant
   python -m venv .venv
   ```

2. Activate the environment using `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS. Install the dependencies with `pip install -r requirements.txt`. Copy [.env.example](.env.example) to `.env` and configure PostgreSQL, Redis, and the API key for protected routes. Alpaca paper credentials are needed only for broker features.
3. Start the backend and the React app in separate terminals.

   ```bash
   uvicorn backend.main:app --reload
   ```

   ```bash
   cd web
   npm ci
   npm run dev
   ```

   Open the URL printed by Vite. The landing page is at `/` and the research dashboard is at `/app`. Vite proxies API requests to `http://127.0.0.1:8000` by default. Set `STREAMQUANT_API_TARGET` for a different backend.

4. To run scheduled jobs, start a Celery worker and Beat in separate terminals from the repo root.

   ```bash
   python -m celery -A backend.worker worker --loglevel=info --pool=solo
   python -m celery -A backend.worker beat --loglevel=info
   ```

   Start the optional Streamlit dashboard with `streamlit run frontend/app.py`. [Docker Compose](docker-compose.yml) provides PostgreSQL, Redis, FastAPI, a single Celery worker with Beat, and Streamlit. Run the React app separately.

GitHub Actions runs the Python tests with PostgreSQL and Redis services. The React production build is available via `npm run build` in `web/`. Run the Locust workload from the repo root with `locust`.

## Disclaimer

StreamQuant is an educational research project. Its signals and paper orders are for experimentation. They do not constitute financial or investment advice.
