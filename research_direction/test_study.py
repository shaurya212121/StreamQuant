import numpy as np
import pandas as pd
import pytest
from research_direction import study as s
import data_engine


def data():
    c = 100 + np.random.default_rng(12).normal(size=362).cumsum()
    return pd.DataFrame(dict(date=pd.bdate_range('2020-01-01',periods=len(c)),
                             close=c,prediction=1,ticker='TEST',fold=0))


def test_target():
    d = data().iloc[:4].assign(close=[1,2,2,1])
    x = s.prepare(d)
    assert x.up.tolist()==[1,0,0]
    assert x.target_date.tolist()==d.date.tolist()[1:]
    r = s.metrics(s.records(x,'up',label=1))
    assert r['constant'] and r['accuracy']==r['baseline']==1/3 and r['balanced']==.5


def test_dates():
    d = data()
    for bad in [d.iloc[::-1],pd.concat([d,d])]:
        with pytest.raises(ValueError):
            s.prepare(bad)
    x = s.prepare(d)
    train = s.prior(x,x.iloc[200:])
    val = train.iloc[150:]
    assert train.target_date.max()<x.date.iloc[200]
    assert s.prior(train,val).target_date.max()<val.date.min()


@pytest.mark.parametrize('p',[np.nan,np.inf,-.1,1.1])
def test_invalid(p):
    with pytest.raises(ValueError):
        s.classify([p])


def test_features(monkeypatch):
    d = data()
    raw = pd.DataFrame(dict(Open=d.close,High=d.close+1,Low=d.close-1,Close=d.close,
                            Volume=np.arange(len(d))+100))
    raw.index = pd.DatetimeIndex(d.date,name='Date')
    monkeypatch.setattr(data_engine.yf,'download',lambda *a,**kw:raw.copy())
    actual = data_engine.fetch_and_prepare_data('TEST')
    assert s.FEATURES == 'sma_ratio macd rsi daily_return rolling_sharpe rolling_max_drawdown'.split()
    np.testing.assert_allclose(s.prepare(d).iloc[49:][s.FEATURES],actual.iloc[:-1][s.FEATURES],atol=1e-10)


def test_walk():
    d = s.prepare(data())
    rows = list(s.replay(d))
    for r in rows:
        assert r.date.equals(rows[(r.fold.iloc[0]-1)*8].date)
    a = rows[7]
    d.loc[d.date>=a.date.min(),'up'] ^= 1
    b = list(s.replay(d))[7]
    np.testing.assert_array_equal(a.prob,b.prob)
    np.testing.assert_array_equal(s.interval(a),s.interval(a))
