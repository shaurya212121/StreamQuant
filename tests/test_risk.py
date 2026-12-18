from datetime import date, timedelta
import math

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend import main
from db.models import StockPrice
from ml_models.risk import SYMBOLS, forecast


def sample():
    return [(date(2026, 12, 14) - timedelta(days=99-i), ticker,
             100+i, 101+i, 99+i, 10000+i*10)
            for ticker in SYMBOLS for i in range(100)]


def test_risk_route_and_explanations(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    StockPrice.__table__.create(engine)
    with Session(engine) as db:
        db.add_all([StockPrice(date=day, ticker=ticker, open=close, close=close,
                                high=high, low=low, volume=volume)
                    for day, ticker, close, high, low, volume in sample()])
        db.commit()
        monkeypatch.setitem(main.app.dependency_overrides, main.get_db, lambda: db)
        client = TestClient(main.app)
        response = client.get('/api/stocks/aapl/risk')
        assert response.status_code == 200
        result = response.json()
        assert result['ticker'] == 'AAPL'
        assert result['as_of_date'] == '2026-12-14'
        assert result['expected_abs_move_pct'] >= 0
        margin = result['base_log_odds'] + sum(d['impact'] for d in result['drivers'])
        assert result['spike_probability'] == pytest.approx(1/(1+math.exp(-margin)), abs=1e-6)
        assert client.get('/api/stocks/FAKE/risk').status_code == 400


def test_incomplete_peer_history_is_rejected():
    with pytest.raises(ValueError):
        forecast(sample()[:-1], 'AAPL')
