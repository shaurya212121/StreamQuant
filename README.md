# StreamQuant

StreamQuant is a research dashboard for six US equities: AAPL, AMZN, GOOGL, MSFT, NVDA, and TSLA. It combines daily price history, expected absolute moves, volume spike probabilities, experimental direction signals, and headline sentiment. The React dashboard shows model confidence, SHAP feature contributions, and saved backtests. The separate Streamlit dashboard also supports Alpaca paper trading.

## Next-session risk forecasts

Open the React dashboard in Backend daily data mode. For each supported symbol, `GET /api/stocks/AAPL/risk` (replace AAPL with the ticker) returns the forecast for the session after `as_of_date`. Check this date before interpreting a forecast.

- Ridge regression estimates the absolute close-to-close percentage move. A 1.5% estimate gives a magnitude without a sign.
- XGBoost estimates the probability of volume exceeding the preceding 20 sessions' mean plus two sample standard deviations. The API returns the threshold in shares and all TreeSHAP impacts in log-odds. Add the impacts to `base_log_odds` and apply the sigmoid to recover the probability. The dashboard displays the largest three. The observed volume anomaly in Market context describes an existing bar.
- Direction is experimental. The direction backtest measures a separate strategy. The risk forecasts do not control orders.

### Historical evaluation

The local archive covers December 2011 through December 14, 2026. Annual expanding windows used training-only scaling and earlier labels. Model selection used 2016–2020. Evaluation covered 8,964 stock sessions in 2021–2026, with a partial final year.

| Target | Model | Historical reference | Relative error reduction |
| --- | --- | --- | ---: |
| Absolute movement | Ridge RMSE 1.7214 percentage points | Regression on 1/5/20-session moves, RMSE 1.7596 | 4.29% in mean squared error |
| Volume spike | XGBoost Brier 0.06154 | Per-stock historical frequency, 0.06763 | 9.00% |
| Volume spike | Same XGBoost | Volume-only logistic regression, 0.06257 | 1.64% |
| Volume spike | Same XGBoost | Full logistic regression, 0.06226 | 1.15% |

The last two comparisons are retrospective checks. For 370 estimates in the 20–25% band, the average forecast was 22.2% and 20% actually spiked. Absolute movement is a noisy volatility proxy. The six stocks were selected retrospectively and the evaluation years were reused across research questions. These results describe historical model runs. Prospective accuracy and profitability remain unverified.

In a separate 8,958-call directional audit, always-up scored 52.10%. The development-selected shallow XGBoost scored 51.89% with 49.95% balanced accuracy. Expanded XGBoost tied always-up with 50.14% balanced accuracy. Exploratory LightGBM scored 52.14% with 50.19% balanced accuracy. No reliable direction advantage emerged.

A later [eight-feature reconstruction](research_direction/eight/README.md) evaluated 8,958 calls on refreshed history. Corrected XGBoost scored 52.23% versus 52.10% for always-up. Balanced accuracy was 50.33%, ROC-AUC was 0.4906, UP recall was 95.56% and DOWN recall was 5.10%. The paired 95% interval for the accuracy difference was -0.30 to +0.57 percentage points. GOOGL and MSFT still had all-UP years. These results describe historical refits. The deployed model files and archived backtests remain unchanged. See [research setup and export destinations](research_direction/README.md).

### Training and serving

The API loads `ml_models/risk_models.json` once per process. Refit with `python -m ml_models.risk path/to/research-bars.csv` using an adjusted daily yfinance CSV with two column headers (field, ticker), a date index, and all six symbols. Restart FastAPI after replacing the artifact. The included refit uses labels through December 14, 2026. Daily ingestion supplies fresh inputs without retraining. Inference reads up to 200 rows per symbol and requires at least 80 aligned sessions, valid inputs, and a close on or after the training cutoff. Missing inputs return HTTP 503. Demo mode omits risk forecasts.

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

- **Prices and features.** GitHub Actions runs the hosted update at 21:25 UTC on weekdays. Optional local Celery Beat schedules ingestion at 4:15 p.m. New York time on weekdays. The worker fetches Yahoo Finance OHLCV bars, calculates features, validates records, and stores them in PostgreSQL. The dashboard reads the latest stored bar. Its as-of date reflects ingestion freshness.
- **Sentiment and inference.** Celery runs FinBERT headline scoring in the background. FastAPI reads the saved sentiment and computes the XGBoost signal and SHAP contributions in the request path on an intelligence cache miss. Redis caches a standard intelligence response for 300 seconds, or 10 seconds while sentiment processing is pending.
- **Request limits.** Redis implements a fixed-window limit of 180 reads and 30 writes per 60 seconds per client IP for non-exempt routes. The key uses the client address seen by FastAPI. With a reverse proxy, verify how distinct client addresses reach the app before interpreting results. Requests proceed when Redis is unavailable.
- **Paper orders.** Protected routes require a StreamQuant API key. The execution endpoint recomputes confluence and confidence on the server. Buy orders require a verified strong-buy signal and at least 65% model confidence. Keyword-fallback sentiment cannot qualify a buy. The execution lock operates within a single API process.

## Load testing

The committed Locust workload calls intelligence and price-history endpoints with a 7:3 task weighting and a 0.3â€“1.0 second wait. Locust counts HTTP 429 responses as failures.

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

The primary [backtest summary](ml_models/backtest_results/all_tickers_summary.json) reports **51.38â€“54.97% directional accuracy** over 362 test sessions per ticker. AMZN, NVDA, and TSLA beat buy-and-hold on that split. AAPL, GOOGL, and MSFT fell short. GOOGL and MSFT each recorded one trade and closely tracked buy-and-hold. The backtest field named win rate measures precision on predicted-up days. It does not measure the share of profitable closed trades.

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

   The hosted API defaults to daily updates through GitHub Actions. With `ENABLE_CELERY=false`, missing news is unavailable, and task status and manual sentiment refresh return HTTP 503. For on-demand updates, start a worker without Beat and set `ENABLE_CELERY=true` on the API. Local Compose enables this automatically. Configure the repository `DATABASE_URL` secret for the scheduled job. Alternatively, run one standalone Celery Beat service and disable the scheduled workflow to avoid duplicate ingestion. Configure the API host's `FORWARDED_ALLOW_IPS` with the actual trusted reverse-proxy addresses or networks; forwarded headers from direct clients are ignored. Set `CORS_ALLOW_ORIGINS` to the deployed frontend origin and `VITE_API_BASE` to the HTTPS API origin when building the React frontend. On Netlify, set the site's base directory to `web` so it uses `web/netlify.toml` (build command `npm run build`, publish directory `dist`), and add `VITE_API_BASE` as a build environment variable. Vite writes it into the site at build time, so changing it requires a new deploy. Keep Alpaca credentials unset and `STREAMQUANT_KILL_SWITCH=true` on the public research deployment. Order execution is blocked unless `STREAMQUANT_KILL_SWITCH` is explicitly `false`, so a missing setting fails safe; set it to `false` only for local paper-trading tests. Never put `STREAMQUANT_API_KEY` in the React build, since every `VITE_` variable is visible to visitors.

   **Client addresses behind a proxy.** Rate limits are counted per client address. On a hosting platform, visitors reach the API through the platform's reverse proxy, and Uvicorn only uses the proxy's X-Forwarded-For value when the proxy's address is listed in `FORWARDED_ALLOW_IPS`. If it is not, every visitor is counted as the proxy and all of them share one 180-reads-per-minute bucket; the API logs a one-time warning mentioning `FORWARDED_ALLOW_IPS` when it sees this. Set it to the proxy ranges from the host's documentation, or `*` only if the proxy is the only way to reach the container. To verify, send requests from two different networks and check that Redis holds two `rate_limit:read:*` keys.

   Start the optional Streamlit dashboard with `streamlit run frontend/app.py`. [Docker Compose](docker-compose.yml) is for local development. `docker compose up --build` starts PostgreSQL, Redis, the API (built from `Dockerfile.api`, as in hosting) and a Celery worker without Beat. Add `--profile streamlit` for the Streamlit dashboard, or `--profile scheduler` for a local Celery Beat schedule; do not run the scheduler against a database the GitHub Actions workflow also updates. Run the React app separately.

GitHub Actions runs the Python tests with PostgreSQL and Redis services. The React production build is available via `npm run build` in `web/`. Run the Locust workload from the repo root with `locust`.

## Database schema changes

Tables are created by SQLAlchemy `create_all` the first time ingestion or the sentiment script runs (`db/models.py`). `create_all` only creates missing tables. It never adds, renames or drops columns in a table that already exists, for example on Supabase. When you change a model, apply the same change to the hosted database by hand (Supabase SQL editor, `ALTER TABLE ...`) before deploying code that uses it, and note it in the pull request. If schema changes become frequent, adopt Alembic migrations.

## Disclaimer

StreamQuant is an educational research project. Its signals and paper orders are for experimentation. They do not constitute financial or investment advice.

## Hosted verification

Check API health and the latest trading date for all six symbols. Confirm separate Redis read counters from two different networks and inspect forwarded-address warnings. Configure trusted proxy addresses for the chosen provider.

Measure Upstash commands over a representative day, including idle worker polling if enabled. Multiply by billing-period days and compare with the account quota.

Public intelligence and overview signals use experimental upward and downward leans, neutral, anomaly or unavailable labels. Paper orders retain internal server-side checks.
