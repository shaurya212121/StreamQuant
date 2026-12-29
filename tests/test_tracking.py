from datetime import date, datetime, timezone
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from backend import tracking as t


def test_capture_and_match(monkeypatch):
    engine = create_engine("sqlite://")
    t.StockPrice.__table__.create(engine)
    with Session(engine) as db:
        def bar(day, price):
            return t.StockPrice(ticker="AAPL", date=date(2026,12,day), close=price,
                                open=100, low=90, high=110, volume=201)
        db.add(bar(14, 100))
        db.commit()
        monkeypatch.setattr(t, "SYMBOLS", ["AAPL"])
        monkeypatch.setattr(t, "forecast", lambda *args: dict(
            expected_abs_move_pct=2, spike_probability=.4, volume_threshold=200))
        now = datetime(2026,12,14,22,tzinfo=timezone.utc)
        assert t.history(db, "AAPL") == []
        assert t.capture(db, now.replace(hour=17)) == 0
        assert t.capture(db, now.replace(day=15)) == 0
        assert t.capture(db, now) == 1
        assert t.capture(db, now) == 0
        assert t.history(db, "AAPL")[0]["actual"] is None
        db.add_all([bar(15, 97), bar(16, 109)])
        db.commit()
        entry, = t.history(db, "AAPL")
        assert round(entry["actual"], 5) == 3
        assert entry["spike"] and entry["outcome"] == date(2026,12,15)
        assert t.history(db, "TSLA") == []
