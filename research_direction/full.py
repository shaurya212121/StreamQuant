"""Locked annual comparison. Run via study.py --eight."""
import json
import hashlib
from dataclasses import asdict
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from research_direction import study
from research_direction.freeze import ROOT, SYMS, load
from ml_models import direction, backtest
from data_engine import prepare_bars

F = direction.FEATURES
LEGACY = dict(n_estimators=200, learning_rate=.03, max_depth=4,
              subsample=.8, colsample_bytree=.8, random_state=42,
              eval_metric='logloss', early_stopping_rounds=15, n_jobs=1)


def original(rows):
    # Historical backtest control only. Preserve both adjacent boundaries.
    k = int(.8 * len(rows))
    a, b = rows.iloc[:k], rows.iloc[k:]
    m = XGBClassifier(**LEGACY)
    m.fit(a[F], a.price_went_up, eval_set=[(b[F], b.price_went_up)], verbose=False)
    return m, dict(rounds=m.best_iteration+1, history=m.evals_result()['validation_0']['logloss'],
                   inner_n=k, validation_n=len(b), inner_last=str(a.target_date.max()),
                   validation_first=str(b.date.min()))


def evaluate(rows, year, traces):
    test = rows[rows.date.dt.year == year].copy()
    test['fold'] = year - 2020
    test['up'] = test.price_went_up
    test['next_close'] = test.tomorrow_close
    prior = direction.before(rows, test)
    rate = prior.price_went_up.mean()
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=.1))
    lr.fit(prior[F], prior.price_went_up)
    for name, prob, label in [('always_up',None,1), ('always_down',None,0),
                              ('majority',None,int(rate>.5)), ('frequency',rate,None),
                              ('logistic',lr.predict_proba(test[F])[:,1],None)]:
        yield study.records(test,name,prob,label).assign(train_n=len(prior))
    for name in ('original','corrected'):
        if name == 'original':
            history = rows[rows.date < test.date.min()]
            model, details = original(history)
        else:
            history = prior
            model, details = direction.fit(history)
        p = model.predict_proba(test[F])[:,1]
        np.testing.assert_array_equal(study.classify(p), model.predict(test[F]))
        traces.append(dict(ticker=test.ticker.iloc[0],year=year,model=name,
                           train_n=len(history),train_up=int(history.price_went_up.sum()),
                           last_target=str(history.target_date.max()),test_n=len(test),
                           first_test=str(test.date.min()),train_std=history[F].std().to_dict(),
                           test_std=test[F].std().to_dict(),**details))
        yield study.records(test,name,p).assign(train_n=len(history),rounds=details['rounds'])


def summarize(d):
    result = study.metrics(d)
    if d.prob.notna().all():
        bins = np.minimum((10*d.prob).astype(int),9)
        result['ece10'] = (d.prob-d.up).groupby(bins).sum().abs().sum()/len(d)
    return result


def check_population(d):
    models = {"original", "corrected", "always_up", "always_down", "majority", "frequency", "logistic"}
    grouped = d.groupby(["ticker", "date"])
    if (d[["ticker", "date", "target_date", "model", "up", "pred"]].isna().any().any()
            or set(d.model) != models or set(d.ticker) != set(SYMS)
            or not grouped.model.nunique().eq(len(models)).all()
            or d.duplicated(["ticker", "date", "model"]).any()
            or not grouped[["target_date", "up", "fold"]].nunique().eq(1).all().all()
            or not d.groupby("date").ticker.nunique().eq(len(SYMS)).all()
            or not (d.date < d.target_date).all()):
        raise ValueError("Inconsistent evaluation populations")


def report(d):
    check_population(d)
    ROOT.mkdir(parents=True, exist_ok=True)
    d['baseline_prediction'] = 1
    d['year'] = d.date.dt.year
    d.to_csv(ROOT/'predictions.csv',index=False)
    pooled = pd.concat([d,d.assign(ticker='ALL')])
    totals, folds = [], []
    for (s,name),g in pooled.groupby(['ticker','model']):
        m = summarize(g)
        m['lo'],m['hi'] = study.interval(g)
        totals.append(dict(ticker=s,model=name,**m))
        for (year,fold),h in g.groupby(['year','fold']):
            folds.append(dict(ticker=s,model=name,year=year,fold=fold,train_n=h.groupby('ticker').train_n.first().sum(),
                              rounds=h['rounds'].iloc[0] if s!='ALL' else np.nan,**summarize(h)))
    t = pd.DataFrame(totals)
    t.to_csv(ROOT/'metrics.csv',index=False)
    pd.DataFrame(folds).to_csv(ROOT/'annual_folds.csv',index=False)
    t[t.ticker!='ALL'].groupby('model')['accuracy baseline gain_pp balanced recall_up recall_down macro_f1 auc brier loss ece10'.split()].mean().to_csv(ROOT/'equal.csv')
    table = t[t.model=='corrected'].set_index('ticker').copy()
    table['original'] = t[t.model=='original'].set_index('ticker').accuracy
    table['verdict'] = np.where(table.gain_pp<=0,'FAIL',np.where(table.lo>0,'PASS','INCONCLUSIVE'))
    table = table['n baseline original accuracy gain_pp balanced recall_up recall_down up_pct down_pct lo hi verdict'.split()]
    table.to_csv(ROOT/'comparison.csv')
    print(table.to_string())


def artifact_hashes():
    folder = ROOT.parents[1] / "ml_models"
    return {s: hashlib.sha256((folder / f"{s}_xgb_model.json").read_bytes()).hexdigest()
            for s in SYMS}


def main():
    data = load()
    before = artifact_hashes()
    parts, traces, holdout = [], [], []
    for s in SYMS:
        bars = data.xs(s,axis=1,level=1)
        rows = direction.labeled(prepare_bars(bars.copy())).assign(ticker=s)
        if len(rows)!=len(bars)-50:
            raise ValueError('Unexpected warmup or incomplete feature coverage')
        metrics, _ = backtest.run_backtest(s,bars=bars)
        holdout.append(asdict(metrics))
        for year in range(2021,2027):
            parts.extend(evaluate(rows,year,traces))
        print(s,'done',flush=True)
    (ROOT/'traces.json').write_text(json.dumps(traces,indent=2))
    (ROOT/'holdout.json').write_text(json.dumps(holdout,indent=2))
    report(pd.concat(parts,ignore_index=True))
    if artifact_hashes() != before:
        raise RuntimeError("Application model hashes changed during evaluation")
    (ROOT / 'artifact_hashes.json').write_text(json.dumps(before, indent=2))
