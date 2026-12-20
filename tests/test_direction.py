"""Offline direction regressions. No downloads, DB sessions or model writes."""
import numpy as np
import pandas as pd
import pytest

from ml_models import backtest, direction, train_xgb
from data_engine import prepare_bars
from research_direction.full import check_population, evaluate
from research_direction.freeze import SYMS


@pytest.fixture
def bars():
    import exchange_calendars as xc
    dates = xc.get_calendar("XNYS", start="2020-01-02", end="2022-12-30").sessions
    rng = np.random.default_rng(12)
    close = 100 + rng.normal(size=len(dates)).cumsum()
    return pd.DataFrame(dict(Open=close, Close=close, High=close+1, Low=close-1,
                             Volume=rng.integers(100, 500, len(dates))), index=dates.rename("Date"))


def test_feature_contract(bars):
    frame = prepare_bars(bars, strict=True)
    assert len(frame) == len(bars)-49
    pd.testing.assert_frame_equal(prepare_bars(bars.iloc[:-10]), frame.iloc[:-10])
    x, y = train_xgb.prepare_data(frame)
    assert list(x) == backtest.FEATURE_COLS == direction.FEATURES
    assert list(x) == "sma_ratio macd rsi daily_return volume_z_score rolling_sharpe rolling_max_drawdown atr_20".split()
    c = bars.Close.iloc[:-1]
    delta = c.diff().tail(14)
    volume = bars.Volume.iloc[:-1].tail(20)
    returns = c.pct_change().tail(20)
    ranges = np.maximum(bars.High, bars.Close.shift()) - np.minimum(bars.Low, bars.Close.shift())
    np.testing.assert_allclose(x.iloc[-1], [
        c.tail(10).mean()/c.tail(50).mean()-1,
        c.ewm(span=12, adjust=False).mean().iloc[-1]-c.ewm(span=26, adjust=False).mean().iloc[-1],
        100*delta.clip(lower=0).sum()/delta.abs().sum(), returns.iloc[-1],
        (volume.iloc[-1]-volume.mean())/volume.std(),
        np.sqrt(252)*returns.mean()/(returns.std()+1e-6),
        c.iloc[-1]/c.tail(20).max()-1, ranges.iloc[:-1].tail(20).mean()
    ], atol=1e-10)
    np.testing.assert_array_equal(y, np.diff(frame.close)>0)


def test_session_gap_before_and_after_warmup(bars):
    with pytest.raises(ValueError, match="session"):
        backtest.run_backtest("TEST", bars=bars.drop(bars.index[7]))
    with pytest.raises(ValueError, match="session"):
        direction.labeled(prepare_bars(bars).drop(index=70))
    bars.iloc[80, bars.columns.get_loc("Close")] = np.nan
    with pytest.raises(ValueError, match="raw"):
        backtest.run_backtest("TEST", bars=bars)
    live = prepare_bars(bars)
    assert live.close.iloc[31] == live.close.iloc[30]


def test_refit_and_boundaries(bars):
    d = direction.labeled(prepare_bars(bars))
    assert d.target_date.iloc[-1] == bars.index[-1]
    test = d.tail(80)
    train = direction.before(d, test)
    assert train.target_date.max() < test.date.min()
    model, info = direction.fit(train)
    assert info["inner_last"] < info["validation_first"]
    assert model.get_booster().num_boosted_rounds() == np.argmin(info["history"])+1
    with pytest.raises(ValueError):
        direction.fit(train.iloc[:3])
    with pytest.raises(ValueError):
        direction.fit(train.assign(price_went_up=1))


def test_same_population_and_label_independence(bars):
    d = direction.labeled(prepare_bars(bars)).assign(ticker="AAPL")
    rows = pd.concat(evaluate(d, 2022, []), ignore_index=True)
    all_rows = pd.concat([rows.assign(ticker=s) for s in SYMS], ignore_index=True)
    check_population(all_rows)
    with pytest.raises(ValueError):
        check_population(all_rows.iloc[1:])
    with pytest.raises(ValueError):
        check_population(all_rows[all_rows.ticker != 'MSFT'])
    d.loc[d.date.dt.year == 2022, "price_went_up"] ^= 1
    repeated = pd.concat(evaluate(d, 2022, []), ignore_index=True)
    pd.testing.assert_series_equal(rows.prob, repeated.prob)


def test_research_exports_and_api_archive():
    from backend.main import get_backtest_results
    assert "research_direction" in train_xgb.MODEL_DIR.parts
    assert "research_direction" in backtest.RESULTS_DIR.parts
    result = get_backtest_results("MSFT")
    assert set(result) == {"ticker", "metrics", "equity_curve"}
    assert len(result["equity_curve"]) == result["metrics"]["test_days"] == 362


def test_archive_contract(bars):
    archive = pd.concat({s: bars for s in SYMS}, axis=1).swaplevel(axis=1)
    direction.check_bars(archive, SYMS)
    with pytest.raises(ValueError, match="session"):
        direction.check_bars(archive.drop(archive.index[300]), SYMS)
    archive.loc[archive.index[5], ("Volume", "MSFT")] = -1
    with pytest.raises(ValueError, match="MSFT"):
        direction.check_bars(archive, SYMS)
