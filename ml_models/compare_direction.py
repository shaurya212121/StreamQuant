"""Offline experiment. Supply a two-header yfinance adjusted OHLCV CSV.
Selection: 2018–22 expanding folds. Final historical evaluation: 2023.
Never use this evaluation year to tune a subsequent experiment.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from backend.data_engine import add_advanced_features, calculate_rsi, calculate_volume_zscore

SYMBOLS = ['AAPL', 'AMZN', 'GOOGL', 'MSFT', 'NVDA', 'TSLA']
FEATURES = ['return', 'trend', 'macd_ratio', 'atr_ratio', 'rsi', 'volume_z']
MARGINS = [0, .01, .02, .04]


def prepare(bars, symbol):
    frame = bars.xs(symbol, level=1, axis=1).copy()
    close = frame.Close
    frame['return'] = close.pct_change()
    frame['trend'] = close.rolling(10).mean() / close.rolling(50).mean() - 1
    frame['macd_ratio'] = (close.ewm(span=12, adjust=False).mean()
                           - close.ewm(span=26, adjust=False).mean()) / close
    frame['atr_ratio'] = add_advanced_features(frame).atr_20 / close
    frame['rsi'] = calculate_rsi(close, window=14)
    frame['volume_z'] = calculate_volume_zscore(frame.Volume, window=20)
    frame['target_date'] = frame.index.to_series().shift(-1)
    frame['up'] = (close.shift(-1) > close).astype(int)
    frame['ticker'] = symbol
    return frame[FEATURES + ['up', 'target_date', 'ticker']].dropna()


def candidate(name):
    if name == 'logistic':
        return make_pipeline(StandardScaler(), LogisticRegression(C=.1))
    settings = dict(n_estimators=30, learning_rate=.05, max_depth=2,
                    min_child_weight=20, random_state=42, n_jobs=2)
    if name == 'xgb':
        return XGBClassifier(**settings)
    return LGBMClassifier(**settings, num_leaves=4, verbosity=-1)


def evaluate(data, name, year):
    test = data[(data.index.year == year) & (data.target_date.dt.year == year)]
    train = data[data.target_date < test.index.min()]
    model = candidate(name)
    model.fit(train[FEATURES], train.up)
    scores = test[['ticker', 'up']].copy()
    scores['prob'] = model.predict_proba(test[FEATURES])[:, 1]
    scores['base'] = train.up.mean()
    scores['hit'] = ((scores.prob > .5) == scores.up).astype(int)
    scores['gain'] = scores.hit - scores.up
    return scores


def select(scores, margin):
    return scores[(scores.prob - scores.base).abs() >= margin]


def report(scores, margin):
    calls = select(scores, margin)
    print('margin', margin, 'calls', len(calls), '/', len(scores))
    if calls.empty:
        return
    print(calls.groupby('ticker')[['hit', 'up', 'gain']].mean().round(4))
    print(calls[['hit', 'up', 'gain']].mean().round(5))
    # Resample 20-session blocks jointly across stocks, retaining skipped dates.
    daily = calls.groupby(level=0).gain.agg(['sum', 'size']).reindex(
        scores.index.unique(), fill_value=0).to_numpy()
    rng = np.random.default_rng(42)
    starts = rng.integers(len(daily), size=(5000, int(np.ceil(len(daily)/20))))
    ids = (starts[:, :, None] + np.arange(20)).reshape(5000, -1)[:, :len(daily)]
    gain, count = daily[ids % len(daily)].sum(axis=1).T
    print('95% interval pp', np.percentile(100*gain[count>0]/count[count>0], [2.5,97.5]))


def main(path):
    bars = pd.read_csv(path, header=[0,1], index_col=0, parse_dates=True).sort_index()
    assert bars.index.is_unique and bars.Close.notna().all().all()
    data = pd.concat([prepare(bars, s) for s in SYMBOLS]).sort_index()
    validation = {}
    for name in ['logistic', 'xgb', 'lightgbm']:
        scores = pd.concat([evaluate(data, name, year) for year in range(2018, 2023)])
        validation[name] = scores
        print(name, 'accuracy', scores.hit.mean(), 'always up', scores.up.mean(),
              'log loss', log_loss(scores.up, scores.prob))
    winner = max(validation, key=lambda name: validation[name].gain.mean())
    scores = validation[winner]
    eligible = [m for m in MARGINS if len(select(scores,m)) >= .25*len(scores)]
    margin = max(eligible, key=lambda m: select(scores,m).gain.mean())
    print('Locked selection', winner, margin)
    final = evaluate(data, winner, 2023)
    print('log loss model/base', log_loss(final.up, final.prob), log_loss(final.up, final.base))
    report(final, 0)
    if margin:
        report(final, margin)


if __name__ == '__main__':
    main(sys.argv[1])
