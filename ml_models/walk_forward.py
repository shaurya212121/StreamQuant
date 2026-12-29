"""Run python -m ml_models.walk_forward bars.csv to regenerate the dashboard archive."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from .risk import features, SYMBOLS


def evaluate(bars):
    if (not bars.index.is_monotonic_increasing or not bars.index.is_unique
            or set(bars.Close) != set(SYMBOLS) or bars.isna().any().any()):
        raise ValueError("Expected complete chronological bars")
    rows = []
    for ticker in SYMBOLS:
        frame, threshold = features(bars, ticker)
        cols = list(frame)
        rows.append(frame.assign(
            ticker=ticker, threshold=threshold, outcome=bars.index.to_series().shift(-1),
            actual=bars.Close[ticker].pct_change().abs().shift(-1)*100,
            spike=bars.Volume[ticker].shift(-1) > threshold).dropna())
    data = pd.concat(rows).sort_index()
    folds = []
    for year in range(2021, 2027):
        test = data[data.index.year == year].copy()
        if test.empty:
            continue
        train = data[data.outcome < test.index.min()]
        if train.empty or train.outcome.max() >= test.index.min():
            raise ValueError("Unsafe training boundary")
        scaler = StandardScaler().fit(train[cols])
        x, z = scaler.transform(train[cols]), scaler.transform(test[cols])
        ridge = Ridge(alpha=10).fit(x, train.actual)
        clf = XGBClassifier(n_estimators=70, max_depth=3, learning_rate=.05,
                            min_child_weight=15, n_jobs=2, random_state=42).fit(x, train.spike.astype(int))
        test["move"] = np.maximum(0, ridge.predict(z))
        test["probability"] = clf.predict_proba(z)[:, 1]
        test["trained"] = train.outcome.max().date().isoformat()
        folds.append(test)
    return pd.concat(folds)


if __name__ == "__main__":
    import sys
    bars = pd.read_csv(sys.argv[1], header=[0,1], index_col=0, parse_dates=True)
    results = evaluate(bars)
    dest = Path(__file__).resolve().parents[1] / "web/public/walk-forward"
    dest.mkdir(exist_ok=True)
    for ticker, group in results.groupby("ticker"):
        out = group.sort_index(ascending=False).copy()
        out["day"] = out.index.strftime("%Y-%m-%d")
        out["outcome"] = out.outcome.dt.strftime("%Y-%m-%d")
        records = out[["day","outcome","trained","move","actual","probability","threshold","spike"]].to_dict("records")
        (dest / f"{ticker}.json").write_text(json.dumps(records, allow_nan=False, separators=(",",":")))
        print(ticker,len(out),out.day.iloc[-1],out.outcome.iloc[0],(out.move-out.actual).abs().mean(),
              ((out.probability-out.spike.astype(float))**2).mean(),records[0])
