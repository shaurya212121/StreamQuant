import json
import numpy as np
import pandas as pd
import pytest
from research_direction.full import artifact_hashes, F, evaluate, direction, study, prepare_bars
from research_direction.freeze import ROOT, load, validate
from ml_models import train_xgb, backtest
import data_engine


@pytest.fixture(scope='module')
def bars():
    if not (ROOT / "research-bars.csv").exists():
        pytest.skip("Historical integration tests require python -m research_direction.freeze")
    return load()


def test_calendar(bars):
    with pytest.raises(ValueError):
        validate(bars.drop(bars.index[100]))


@pytest.mark.parametrize('field,value',[('Volume',-1),('Open',np.nan),('Low',np.inf),('High',0)])
def test_reject(bars,field,value):
    b = bars.copy()
    b.loc[b.index[100],(field,'MSFT')] = value
    with pytest.raises(ValueError):
        validate(b)


def test_parity_and_causality(bars,monkeypatch):
    raw = bars.xs('GOOGL',level=1,axis=1)
    monkeypatch.setattr(data_engine.yf,'download',lambda *a,**kw:raw.copy())
    full = prepare_bars(raw.copy())
    live = data_engine.fetch_and_prepare_data('GOOGL')
    pd.testing.assert_frame_equal(full,live)
    assert F == backtest.FEATURE_COLS == train_xgb.FEATURE_COLS
    assert len(F)==8 and len(full)==len(raw)-49
    prefix = prepare_bars(raw.iloc[:900].copy())
    pd.testing.assert_frame_equal(prefix,full.iloc[:len(prefix)])
    x,y = train_xgb.prepare_data(full)
    pd.testing.assert_frame_equal(x,full[F].iloc[:-1].astype(float))
    np.testing.assert_array_equal(y,(np.diff(full.close)>0).astype(int))
    full.loc[70,'close']=np.nan
    with pytest.raises(ValueError):
        direction.labeled(full)


def test_boundaries(bars):
    d = direction.labeled(prepare_bars(bars.xs('MSFT',axis=1,level=1)))
    for test,pred,info in train_xgb.walk_forward(d):
        train = direction.before(d,test)
        assert train.target_date.max()<test.date.min()
        assert info['inner_last']<info['validation_first']
        assert info['rounds']==np.argmin(info['history'])+1
        assert len(pred)==len(test)
    model,trace=direction.fit(train)
    assert model.get_booster().num_boosted_rounds()==trace['rounds']


def test_historical_repeat(bars):
    d=direction.labeled(prepare_bars(bars.xs('MSFT',axis=1,level=1))).assign(ticker='MSFT')
    rows=list(evaluate(d,2026,[]))
    assert all(r.date.equals(rows[0].date) for r in rows)
    assert study.metrics(rows[0])['accuracy']==rows[0].up.mean()
    # This particular fit is a regression check only for the recorded snapshot.
    from research_direction.freeze import digest
    snapshot = digest() == "b6ba4f06a6690fa55cd45649399e4e2372ab803277efa06fa923bb3619b3e4d4"
    if snapshot:
        assert study.metrics(rows[-1])['constant'] and rows[-1].prob.nunique()>1
    d.loc[d.date.dt.year==2026,'price_went_up'] ^= 1
    repeat=list(evaluate(d,2026,[]))
    np.testing.assert_array_equal(repeat[-1].prob,rows[-1].prob)
    if snapshot:
        assert rows[-1]['rounds'].iloc[0]==1


def test_artifacts(bars):
    hashes = json.loads((ROOT / 'artifact_hashes.json').read_text())
    assert len(hashes) == 6
    assert hashes == artifact_hashes()
    for ticker in hashes:
        p = ROOT.parents[1] / 'ml_models' / f'{ticker}_xgb_model.json'
        assert json.loads(p.read_text())['learner']['feature_names'] == F


def test_reports(bars):
    d=pd.read_csv(ROOT/'predictions.csv')
    assert len(d)==8958*7
    assert d.groupby(['ticker','date']).model.nunique().eq(7).all()
    assert (d.date<d.target_date).all()
    assert d[d.model=='corrected'].prob.between(0,1).all()
    traces=json.loads((ROOT/'traces.json').read_text())
    for t in traces:
        if t['model']=='corrected':
            assert t['inner_last']<t['validation_first']
            assert t['last_target']<t['first_test']
            assert min(t['train_std'].values())>0 and min(t['test_std'].values())>0
