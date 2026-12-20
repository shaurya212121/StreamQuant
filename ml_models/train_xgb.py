import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sqlalchemy import select

sys.path.append(str(Path(__file__).resolve().parent.parent))
from db.database import SessionLocal
from db.models import StockPrice

from ml_models import direction

FEATURE_COLS = direction.FEATURES

def pull_stock_history(ticker_symbol: str) -> pd.DataFrame:
    """Load chronological features from the configured database."""
    db = SessionLocal()
    try:
        query = (
            select(StockPrice)
            .where(StockPrice.ticker == ticker_symbol)
            .order_by(StockPrice.date)
        )
        return pd.read_sql(query, db.bind)
    finally:
        db.close()

def prepare_data(df: pd.DataFrame):
    rows = direction.labeled(df)
    return rows[FEATURE_COLS], rows.price_went_up


def walk_forward(rows):
    for _, ids in TimeSeriesSplit(n_splits=5).split(rows):
        test = rows.iloc[ids]
        train = direction.before(rows, test)
        model, trace = direction.fit(train)
        yield test, model.predict(test[FEATURE_COLS]), trace


MODEL_DIR = Path(__file__).resolve().parents[1] / "research_direction/eight/models"


def train_model(ticker_symbol: str, *, output=MODEL_DIR):
    history = pull_stock_history(ticker_symbol)
    if len(history) < 101:
        print(f"Skipping {ticker_symbol}: insufficient history")
        return
    rows = direction.labeled(history)
    oof_preds, oof_true = [], []
    for test, pred, trace in walk_forward(rows):
        oof_preds.extend(pred)
        oof_true.extend(test.price_went_up)
        print(ticker_symbol, test.date.min(), trace['rounds'])

    # Only outer fold predictions contribute to these metrics.
    mean_acc = accuracy_score(oof_true, oof_preds)
    mean_prec = precision_score(oof_true, oof_preds, zero_division=0)
    mean_f1 = f1_score(oof_true, oof_preds, zero_division=0)

    print(f"[{ticker_symbol}] OOF Metrics -> Accuracy: {mean_acc:.4f} | Precision: {mean_prec:.4f} | F1: {mean_f1:.4f}")

    final_model, trace = direction.fit(rows)
    print(ticker_symbol, "refit rounds", trace['rounds'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    final_model.save_model(output / f"{ticker_symbol}_xgb_model.json")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--application-output", action="store_true",
                        help="Replace application models instead of writing research models")
    args = parser.parse_args()
    output = Path(__file__).parent if args.application_output else MODEL_DIR
    master_session = SessionLocal()
    try:
        query = select(StockPrice.ticker).distinct()
        all_tickers = master_session.execute(query).scalars().all()

        print(f"Indexed tickers: {len(all_tickers)} stocks in database.")
        for ticker in all_tickers:
            train_model(ticker, output=output)
    finally:
        master_session.close()