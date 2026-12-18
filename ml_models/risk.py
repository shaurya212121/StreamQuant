"""Pooled next-session models trained from adjusted daily OHLCV bars."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ARTIFACT = Path(__file__).with_name("risk_models.json")
SYMBOLS = ("AAPL", "AMZN", "GOOGL", "MSFT", "NVDA", "TSLA")


def features(bars, ticker):
    close = bars.Close[ticker]
    volume = bars.Volume[ticker]
    moves = bars.Close.pct_change(fill_method=None).abs() * 100
    frame = pd.DataFrame(index=bars.index)
    for days in (1, 5, 20, 60):
        frame[f"move{days}"] = moves[ticker].rolling(days).mean()
        frame[f"return{days}"] = close.pct_change(days, fill_method=None)
        if days < 60:
            frame[f"volume{days}"] = volume.rolling(days).mean() / volume.rolling(60).mean()
    frame["ewma"] = moves[ticker].ewm(span=20, adjust=False).mean()
    frame["range"] = (bars.High[ticker] - bars.Low[ticker]) / close
    frame["peer"] = moves.drop(columns=ticker).mean(axis=1, skipna=False)
    window = volume.rolling(20)
    frame["vol_z"] = (volume - window.mean()) / window.std()
    threshold = window.mean() + 2 * window.std()
    # Today's event is known at today's close. Tomorrow's event is a label only.
    events = (volume > threshold.shift()).astype(float)
    frame["recent"] = events.rolling(60).mean()
    return frame.sort_index(axis=1), threshold


def train(path):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    bars = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
    if (not bars.index.is_unique or not bars.index.is_monotonic_increasing
            or set(bars.Close) != set(SYMBOLS) or bars.isna().any().any()):
        raise ValueError("Expected complete chronological daily bars for all six tickers")
    samples = []
    for ticker in SYMBOLS:
        frame, threshold = features(bars, ticker)
        frame["size"] = bars.Close[ticker].pct_change().abs().shift(-1) * 100
        frame["event"] = (bars.Volume[ticker].shift(-1) > threshold).astype(int)
        samples.append(frame.dropna())
    data = pd.concat(samples).sort_index()
    size = data.pop("size")
    event = data.pop("event")
    scaler = StandardScaler().fit(data)
    scaled = scaler.transform(data)
    ridge = Ridge(alpha=10).fit(scaled, size)
    classifier = xgb.XGBClassifier(n_estimators=70, max_depth=3, learning_rate=.05,
                                   min_child_weight=15, n_jobs=2, random_state=42)
    classifier.fit(scaled, event)
    artifact = dict(through=bars.index[-1].date().isoformat(), columns=list(data),
                    mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                    coef=ridge.coef_.tolist(), intercept=float(ridge.intercept_),
                    booster=json.loads(classifier.get_booster().save_raw(raw_format="json")))
    temp = ARTIFACT.with_suffix(".tmp")
    temp.write_text(json.dumps(artifact, allow_nan=False))
    temp.replace(ARTIFACT)


@lru_cache(maxsize=1)
def load_models():
    params = json.loads(ARTIFACT.read_text())
    booster = xgb.Booster()
    booster.load_model(bytearray(json.dumps(params.pop("booster")), "utf8"))
    booster.set_param({"nthread": 1})
    return params, booster


def forecast(rows, ticker):
    params, booster = load_models()
    records = pd.DataFrame(rows, columns=["date", "ticker", "Close", "High", "Low", "Volume"])
    bars = records.pivot(index="date", columns="ticker").sort_index()
    if (len(bars) < 80 or set(bars.Close) != set(SYMBOLS)
            or bars.tail(80).isna().any().any() or str(bars.index[-1]) < params["through"]):
        raise ValueError("Missing or misaligned history")
    frame, threshold = features(bars, ticker)
    vector = frame[params["columns"]].iloc[-1].to_numpy(dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError("Invalid model inputs")
    scaled = (vector - params["mean"]) / params["scale"]
    movement = float(scaled @ params["coef"] + params["intercept"])
    matrix = xgb.DMatrix(scaled.reshape(1, -1), nthread=1)
    probability = float(booster.predict(matrix)[0])
    impacts = booster.predict(matrix, pred_contribs=True)[0]
    drivers = sorted(zip(params["columns"], impacts[:-1]), key=lambda item: abs(item[1]), reverse=True)
    return dict(ticker=ticker, as_of_date=str(bars.index[-1]), trained_through=params["through"],
                expected_abs_move_pct=max(0, movement), spike_probability=probability,
                volume_threshold=float(threshold.iloc[-1]), base_log_odds=float(impacts[-1]),
                drivers=[dict(feature=name, impact=float(value)) for name, value in drivers])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    train(parser.parse_args().csv)
