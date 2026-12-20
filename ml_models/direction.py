"""Common next-session labels and chronological XGBoost selection."""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from ml_models.direction_features import FEATURE_COLUMNS as FEATURES

PARAMS = dict(n_estimators=200, learning_rate=.03, max_depth=4, subsample=.8,
              colsample_bytree=.8, random_state=42, eval_metric='logloss',
              early_stopping_rounds=15, n_jobs=1)


def check_sessions(dates):
    """Require consecutive exchange sessions, including across holidays."""
    import exchange_calendars as xc

    index = pd.DatetimeIndex(dates)
    if len(index) < 2 or not index.is_monotonic_increasing or not index.is_unique or index.hasnans:
        raise ValueError("Expected at least two unique chronological dates")
    if index.tz is not None:
        index = index.tz_localize(None)
    index = index.normalize()
    sessions = xc.get_calendar("XNYS", start=index.min(), end=index.max()).sessions
    if not index.is_unique or len(index.symmetric_difference(sessions)):
        raise ValueError("Missing or unexpected exchange session")


def check_bars(bars, symbols):
    """Validate a two-level (field, ticker) archive before any target shift."""
    check_sessions(bars.index)
    fields = ["Open", "High", "Low", "Close", "Volume"]
    expected = pd.MultiIndex.from_product([fields, symbols])
    if not bars.columns.is_unique or set(bars.columns) != set(expected):
        raise ValueError("Expected exactly adjusted field/ticker columns")
    for symbol in symbols:
        frame = bars.xs(symbol, axis=1, level=1)
        if (not np.isfinite(frame).all().all() or (frame.Volume < 0).any()
                or (frame.Low <= 0).any()
                or (frame.Low > frame[["Open", "Close"]].min(axis=1) + 1e-7).any()
                or (frame.High < frame[["Open", "Close"]].max(axis=1) - 1e-7).any()):
            raise ValueError(f"Invalid OHLCV for {symbol}")


def labeled(frame):
    d = frame.copy()
    d['date'] = pd.to_datetime(d.date)
    check_sessions(d.date)
    d[FEATURES + ['close']] = d[FEATURES + ['close']].astype(float)
    if not np.isfinite(d.close).all() or (d.close <= 0).any():
        raise ValueError('Cannot label missing or invalid closing prices')
    d['target_date'] = d.date.shift(-1)
    d['tomorrow_close'] = d.close.shift(-1)
    d = d.iloc[:-1].copy()
    if not np.isfinite(d[FEATURES]).all().all():
        raise ValueError('Missing or infinite features after warm-up')
    d['price_went_up'] = (d.tomorrow_close > d.close).astype(int)
    return d.reset_index(drop=True)


def before(rows, evaluation):
    eligible = rows[rows.target_date < evaluation.date.min()]
    if eligible.empty or evaluation.empty:
        raise ValueError('Insufficient history')
    return eligible


def fit(rows):
    """Select rounds on a purged chronological tail, then refit all known rows."""
    if len(rows) < 5:
        raise ValueError("Insufficient history for validation")
    validation = rows.iloc[int(.8 * len(rows)):]
    train = before(rows, validation)
    if train.price_went_up.nunique() < 2:
        raise ValueError('Both training classes required')
    selector = XGBClassifier(**PARAMS)
    selector.fit(train[FEATURES], train.price_went_up, verbose=False,
                 eval_set=[(validation[FEATURES], validation.price_went_up)])
    count = selector.best_iteration + 1
    config = dict(PARAMS, n_estimators=count)
    del config['early_stopping_rounds']
    model = XGBClassifier(**config)
    model.fit(rows[FEATURES], rows.price_went_up)
    return model, dict(rounds=count, history=selector.evals_result()['validation_0']['logloss'],
                       inner_n=len(train), inner_last=str(train.target_date.max()),
                       validation_first=str(validation.date.min()), validation_n=len(validation))
