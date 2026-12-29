"""Freeze end-of-day forecasts before any next-session results are available."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from sqlalchemy import Column, Date, DateTime, Float, String, func, inspect, select

from db.models import Base, StockPrice
from ml_models.risk import SYMBOLS, forecast


class Snapshot(Base):
    __tablename__ = "risk_snapshots"
    ticker = Column(String(10), primary_key=True)
    day = Column(Date, primary_key=True)
    saved = Column(DateTime(timezone=True), nullable=False)
    close = Column(Float, nullable=False)
    move = Column(Float, nullable=False)
    probability = Column(Float, nullable=False)
    threshold = Column(Float, nullable=False)


def inputs(db):
    prices = db.query(
        StockPrice.date, StockPrice.ticker, StockPrice.close, StockPrice.high,
        StockPrice.low, StockPrice.volume,
        func.row_number().over(partition_by=StockPrice.ticker,
                               order_by=StockPrice.date.desc()).label("rank")
    ).filter(StockPrice.ticker.in_(SYMBOLS)).subquery()
    return [tuple(row[:6]) for row in db.query(prices).filter(prices.c.rank <= 200)]


def capture(db, now):
    local = now.astimezone(ZoneInfo("America/New_York"))
    day = local.date()
    if local.hour < 16 or day.weekday() >= 5:
        return 0
    rows = inputs(db)
    if not rows or max(row[0] for row in rows) != day:
        return 0
    closes = {row[1]: row[2] for row in rows if row[0] == day}
    Snapshot.__table__.create(db.get_bind(), checkfirst=True)
    count = 0
    for symbol in SYMBOLS:
        if db.get(Snapshot, (symbol, day)):
            continue
        risk = forecast(rows, symbol)
        db.add(Snapshot(ticker=symbol, day=day, saved=now, close=closes[symbol],
                        move=risk["expected_abs_move_pct"], probability=risk["spike_probability"],
                        threshold=risk["volume_threshold"]))
        count += 1
    db.commit()
    return count


def history(db, ticker):
    if not inspect(db.connection()).has_table(Snapshot.__tablename__):
        return []
    next_date = select(func.min(StockPrice.date)).where(
        StockPrice.ticker == Snapshot.ticker, StockPrice.date > Snapshot.day
    ).correlate(Snapshot).scalar_subquery()
    results = db.query(Snapshot, StockPrice).outerjoin(
        StockPrice, (StockPrice.date == next_date) & (StockPrice.ticker == ticker)
    ).filter(Snapshot.ticker == ticker).order_by(Snapshot.day.desc()).limit(60)
    return [dict(day=s.day, move=s.move, probability=s.probability, threshold=s.threshold,
                 outcome=bar.date if bar else None,
                 actual=abs(bar.close / s.close - 1) * 100 if bar else None,
                 spike=bar.volume > s.threshold if bar else None) for s, bar in results]


if __name__ == "__main__":
    from db.database import SessionLocal
    with SessionLocal() as session:
        print("New risk snapshots", capture(session, datetime.now(timezone.utc)))
