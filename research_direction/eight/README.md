# StreamQuant | Eight-feature next-session experiment

**Decision** Keep the validation fixes. Do not promote the candidate on this evidence. The corrected model gained 12 correct calls over 8,958, with a plausible range of −0.30 to +0.57 percentage points under the paired block bootstrap. It called UP 95.24% of the time and missed 4,072 of 4,291 DOWN sessions.

Read [the locked design](plan.md). Local runs generate comparison.csv, probabilities.svg and predictions.csv. The previous six-feature experiment is in the parent folder. Its results are excluded here.

## 1. The sample and how to reproduce it

The parent research-bars.csv was absent. Saved equity curves lack OHLCV. research_direction/freeze.py downloaded daily Yahoo Finance bars with yfinance auto_adjust=True, actions=False, December 1 2011 inclusive to December 15 2026 exclusive. Open, high, low and close are adjusted together. Volume is the provider's volume. No raw or Adj Close series is mixed in. This is a December 20 reconstruction. Corporate actions can revise history. Today's adjusted data cannot prove what a user saw on a past date.

The first download failed on the sandbox proxy. A permitted external retry succeeded. The local .venv installation similarly needed external access. Offline work uses the frozen CSV. manifest.json records the timestamp, versions, checksum and weekday absences. The date index exactly matched exchange-calendars XNYS sessions. validate checks all 30 field/ticker combinations, missing and infinite values, duplicate or unsorted dates, weekends, absent sessions, nonpositive prices, high and low bounds and negative volume. There are 3,780 observations for each ticker. No gaps required filling. The column layout and adjustment setting are checked by construction. They cannot independently prove the provider adjusted every row correctly. load verifies SHA-256 before the main run. The two secondary scripts take the identical file path.

Use an activated virtual environment from the repository root. The first freeze run requires provider access. Subsequent runs verify the local file. The expected input is a Date index with two column headers, field then ticker. Preserve the matching manifest with the CSV. All remaining steps run offline. Generated files stay local.

```sh
python -m pip install -r requirements-research.txt
python -m research_direction.freeze
python -m research_direction.study --eight
python -m research_direction.reconstruct
python -m research_direction.charts
python ml_models/compare_direction.py research_direction/eight/research-bars.csv
python ml_models/audit_direction.py research_direction/eight/research-bars.csv
python -m pytest -q tests/test_direction.py research_direction/test_study.py research_direction/test_eight.py
```

The recorded CSV SHA-256 was b6ba4f06a6690fa55cd45649399e4e2372ab803277efa06fa923bb3619b3e4d4. The download timestamp was 2026-12-20 14:57 UTC. New downloads can differ. Reference environment used Python 3.14.3, numpy 2.5.4, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, XGBoost 3.4.1, yfinance 1.7.0, LightGBM 4.7.0 and exchange-calendars 4.13.4. CI uses Python 3.11 and can resolve different compatible packages. Exact float outputs can vary across versions. The historical integration tests require the freeze and study steps. The regular tests under tests/ use fixtures and tracked application artifacts.

## 2. Follow a row through the code

The original code at Git revision 4b8681618c56cc8532bfb5078294c651c5f336ca remains available via git show. Example command is git show 4b86816:ml_models/backtest.py. No production artifacts were regenerated.

**backend/data_engine.py, fetch_and_prepare_data and prepare_bars.** Previously the feature math was inside the Yahoo fetch. The fetch now delegates to prepare_bars so frozen bars follow the same transformation without another network call. The existing cleaner forward-fills live OHLCV where necessary. Frozen inputs must pass stricter validation before this step. The shared ordered list moved to ml_models/direction_features.py so training and backtesting cannot silently disagree about positions.

| Input in order | What one row means |
|---|---|
| sma_ratio | (10-close mean − 50-close mean) / 50-close mean |
| macd | EMA12 − EMA26 of closes, adjust=False |
| rsi | 14-change simple mean gain and loss, 100 − 100/(1 + gain/loss), with zero loss mapped to 100 for gains or 50 if flat |
| daily_return | Current close divided by previous close minus one |
| volume_z_score | Current volume minus 20-session mean, divided by sample deviation. Zero for constant volume |
| rolling_sharpe | 20-return mean divided by (sample deviation + 0.000001), multiplied by √252 |
| rolling_max_drawdown | Current close relative to the trailing 20-close high minus one |
| atr_20 | 20-session mean of max(high−low, absolute high−previous close, absolute low−previous close) |

There are 49 warm-up rows and one unknown last target. That leaves 3,730 labeled rows per symbol. Using today's close is valid only after that close is available. MACD and ATR stay in price units. Only logistic regression standardizes features and learns the scaling from its own training data. The alternative research scripts have their own deliberately different normalized features.

**ml_models/direction.py, labeled.** Before, separate training and backtest code shifted prices and dropped missing features. A missing current price could silently become DOWN. Now the function copies the frame, converts dates, rejects duplicate or unsorted rows, casts features and closes to floating point and rejects invalid closes. It shifts dates and closes together before discarding the last row. It rejects nonfinite post-warm-up inputs. Finally a strict greater-than comparison gives integer labels. [100,100,101] becomes [DOWN,UP,unknown]. Both freeze.validate and direction.check_sessions verify the trading calendar. Strict backtests reject missing raw values before the ingestion cleaner can fill them. Database training checks dates and stored values but cannot identify earlier forward fills without raw provenance. No database history was audited.

**direction.before and direction.fit.** Adjacent slices in the previous workflow allowed the last training target to touch the next partition. For AAPL 2021 the legacy last target and first test date were both January 4. In the corrected run the last target is December 31, 2020. The corrected inner last target is March 22, 2019 and validation starts March 25.

```python
validation = rows.iloc[int(.8 * len(rows)):]
train = before(rows, validation)
count = selector.best_iteration + 1
```

Line one reserves the final fifth for stopping. Line two excludes every target dated on or after validation starts. The selector then learns from earlier examples and checks validation log loss after each tree. Line three converts the winning zero-based index into a count. Index zero means one tree. A new classifier removes early stopping and fits exactly that count on the entire eligible history, including the earlier validation rows. It never sees current outer test labels. This refit can change the learned splits. The old 50-tree floor could erase the selection decision. A tree adds a small correction to the model's log odds. Few trees may leave most estimates close to the initial UP fraction. A probability above .5 is classified UP. No class quota or threshold search was used.

**ml_models/train_xgb.py, walk_forward and train_model.** The earlier five folds reused validation labels for stopping and scoring and averaged zero-based indices for a final fit. The new outer folds only score predictions after inner selection and refit. The final model uses the same fit routine with all eligible observations. Any explicit training export goes to research_direction/eight/models. The database entry point was not invoked. Both scripts require explicit --application-output to replace application files. The walk_forward function was exercised on frozen MSFT data in the tests.

**ml_models/backtest.py, run_backtest.** Passing bars supplies a frozen single-ticker frame. The chronological 70/30 holdout now uses before and fit. The selection ceiling is 200 for both training and backtesting. The holdout ran for all six with 1,119 test sessions each. holdout.json is a separate diagnostic with portfolio fields kept out of the primary comparison. Default export now targets research_direction/eight/backtest to preserve archived curves. Neither train_model nor backtest automatically refreshes deployed files.

**research_direction/study.py --eight and full.py.** The switch invokes the new runner. Without it the earlier study is still available. evaluate uses one test frame per ticker and calendar year, so all seven models see the same dates. Earlier evaluation labels may enter later training once known. Original reproduces the legacy 200-tree backtest algorithm on expanding histories with both adjacent boundaries and no all-history refit. It is a potentially biased diagnostic control. The 300-tree database training and 50-tree deployment workflow is a different model. Corrected uses the common purged fit. This comparison bundles changes and cannot assign a causal effect to any single fix.

## 3. Reading the evidence

metrics.csv includes totals and per-ticker scores. ALL weights observations. equal.csv averages per ticker. annual_folds.csv combines year and fold because each fold is one year. traces.json gives the inner validation loss trajectory, selected tree count, sample sizes, date boundaries and per-feature standard deviations for every ticker and fold. predictions.csv uses date for feature date, target_date for next session, up for truth, pred for prediction, prob for UP probability and model for version. Hard classifiers have blank probabilities. Undefined precision is blank. For hard decisions AUC reduces to balanced accuracy with tied scores.

Confusion matrices use actual DOWN and UP rows, predicted DOWN and UP columns. Corrected totals are [[219,4072],[207,4460]]. Recall asks how many actual cases of a class were found. Precision asks how many calls of that class were right. Balanced accuracy averages the two recalls. Macro F1 averages each class's harmonic mean of precision and recall. Compared with Always-UP, the 219 saved DOWN cases are offset by 207 missed UP cases. The model gained 12 calls. TSLA alone contributed nine. Annual gains in percentage points were +0.26, +0.60, −0.40, −0.53, +0.47 and +0.42. This passes the simple majority-of-years check but the pooled uncertainty interval spans zero.

study.interval first sums paired correctness differences by date, then samples 5,000 sets of circular 20-session blocks with seed 42. All six symbols travel together to preserve shared shocks. This estimates uncertainty for these fixed calls and can miss longer dependencies. The periods were previously examined. No independent test or profitability conclusion follows.

ROC-AUC asks how often a randomly chosen UP day ranks higher than a DOWN day. Corrected pooled AUC was 0.4906. Brier averages squared probability errors. Log loss penalizes confident errors. ECE10 groups probabilities into ten equal-width bins, takes the absolute gap between average probability and observed UP share in each and weights by count. Corrected Brier 0.249965, loss 0.693090 and ECE 0.00729 all exceeded training frequency's 0.249703, 0.692554 and 0.00640. Small calibration error can coexist with poor ranking when probabilities cluster near the base rate.

**research_direction/reconstruct.py.** This separate diagnostic uses each saved metrics file's training start minus 49 warm-up bars and the close after the last test date. It verifies the exact 843/362 split, checks predict against predict_proba and joins the saved calls by verified dates. reconstruction.csv and reconstruction.json retain the evidence. Every reconstructable direction agreed with the previous closes, but adjusted levels differed and only 335 AAPL, 221 AMZN, 321 NVDA and 282 TSLA calls matched. GOOGL and MSFT matched 362/362 each. Both selected one tree and produced ten distinct probabilities entirely above .5. Feature variation was present. This confirms the immediate mechanism for these reruns. Training UP shares of 52.55% and 52.08% do not prove imbalance caused it. Earlier stopping, modest signal and price revisions may matter. The old probabilities and validation histories remain unavailable. More trees were not forced.

charts.py renders the annual ranges and legacy replay in probabilities.svg. Corrected GOOGL remained all UP in 2021, 2022 and 2024. MSFT remained all UP from 2023 through 2026. DOWN recalls were 30/702 and 27/721. Neither meets the intended discrimination criterion.

**Secondary scripts.** audit_direction.py accepts the two-header path and isolates outputs under audit/. With a CSV argument it runs one-session classification. Without arguments it retains the earlier two horizons and portfolio diagnostic. Its selected shallow model scored 52.00% on 8,958 calls against 52.10%, expanded XGBoost 52.09% and LightGBM 52.05%. compare_direction.py needed no edits. Its 2023 full coverage result was 54.42% versus 55.35% for 1,494 calls. See compare.log. Its selective subset is excluded from the primary analysis.

## 4. Verification and limits

research_direction/test_eight.py checks the calendar, bad OHLCV, parity with mocked ingestion, prefix invariance when future bars are removed, labels, actual fold separation, selected counts, historical determinism, unchanged predictions after test label inversion, constant classes with varying probabilities, all seven populations, feature variation and deployed SHA-256 hashes. The existing four suites and previous study tests ran with it. The isolated verification run matched all five primary CSVs byte for byte. The corrected model had 52.23% accuracy against 52.10% for Always UP, 50.33% balanced accuracy, 95.56% UP recall and 5.10% DOWN recall. No production model was replaced. No new configurations were selected during review.
