# Direction research

Start with the [eight-feature study](eight/README.md) and its [predefined evaluation plan](eight/plan.md). This directory is optional for the API and ingestion worker. Training and backtest commands write local outputs here by default.

## What each experiment measures

| Study | Data | Calls | Always UP | Model |
|---|---|---:|---:|---:|
| Archived calls | Consecutive closes in committed equity curves | 2,166 | 52.17% | 52.49% saved calls |
| Phase 1 diagnostic | Six close-derived inputs, three expanding folds | 936 | 51.07% | 49.36% shallow candidate |
| Phase 2 control | Eight features, refreshed history, legacy holdout learning procedure on annual folds | 8,958 | 52.10% | 52.03% |
| Phase 2 corrected | Same eight features and annual evaluation dates | 8,958 | 52.10% | 52.23% |

Each saved curve has 362 predictions and only 361 independently checkable next closes. The six-feature candidate omitted volume and true range because the curves lack those inputs. It lost in all three folds. Its results cannot be pooled with Phase 2. Neither study scores the currently deployed JSON files. The older pooled audit in the project README used a separate feature set.

## Local reproduction

From the repository root, use an activated virtual environment and install requirements-research.txt. Run the following commands for the optional archive check. They use only tracked equity curves. The reduced replay is retained for historical reproducibility. Its outputs stay local.

```sh
python -m research_direction.study
python -m pytest -q research_direction/test_study.py
```

The archive_ and replay_ outputs include prediction records, total and per-period metrics, equal-weighted summaries and replay probability charts. The saved hard classifications cannot recover original probability values. For raw OHLCV acquisition and the corrected model see the eight-feature study.

## Output safety

The training and backtest scripts now default to eight/models and eight/backtest under this directory. The API continues to load ml_models/*_xgb_model.json and ml_models/backtest_results. The explicit --application-output option on either script targets those existing application files and can overwrite them. Review artifacts separately before any replacement. Research reproduction never uses that option.

Keep provider data, caches, prediction records, local logs, generated reports and model files out of source control. The [yfinance usage notice](https://github.com/ranaroussi/yfinance#readme) points to Yahoo terms for data rights. Redistribution permission has not been established.
