"""Offline saved-label audit and separate reduced-input replay."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path[:0] = [str(ROOT / 'backend'), str(ROOT)]
from data_engine import calculate_rsi, FEATURE_COLUMNS
from ml_models.backtest import MODEL_PARAMS, TICKERS

FEATURES = [x for x in FEATURE_COLUMNS if x not in ('atr_20','volume_z_score')]


def prepare(d):
    if d.date.isna().any() or d.date.duplicated().any() or not d.date.is_monotonic_increasing:
        raise ValueError('invalid chronology')
    c = d.close
    if not np.isfinite(c).all() or (c <= 0).any() or not d.prediction.isin([0,1]).all():
        raise ValueError('invalid export')
    d = d.assign(target_date=d.date.shift(-1), next_close=c.shift(-1))
    d['up'] = (d.next_close > c).astype(int)
    d['sma_ratio'] = (c.rolling(10).mean()-c.rolling(50).mean())/c.rolling(50).mean()
    d['macd'] = c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    d['rsi'] = calculate_rsi(c,14)
    r = d['daily_return'] = c.pct_change()
    d['rolling_sharpe'] = r.rolling(20).mean()/(r.rolling(20).std()+1e-6)*np.sqrt(252)
    peak = c.rolling(20).max()
    d['rolling_max_drawdown'] = (c-peak)/peak
    return d.iloc[:-1].copy()


def prior(d, test):
    return d[d.target_date < test.date.min()]


def classify(p):
    p = np.asarray(p)
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError('invalid probability')
    return (p > .5).astype(int)


def fit(train, test, candidate):
    val = train.iloc[int(.8*len(train)):]
    fit_rows = prior(train,val)
    params = dict(MODEL_PARAMS,n_jobs=1)
    if candidate:
        params.update(max_depth=2,min_child_weight=5)
    m = XGBClassifier(**params)
    m.fit(fit_rows[FEATURES],fit_rows.up,eval_set=[(val[FEATURES],val.up)],verbose=False)
    count = m.best_iteration + 1
    if candidate:
        params.pop('early_stopping_rounds')
        m = XGBClassifier(**dict(params,n_estimators=count))
        m.fit(train[FEATURES],train.up)
    return m.predict_proba(test[FEATURES])[:,1],count


def records(d, name, prob=None, label=None):
    out = d[['ticker','date','target_date','close','next_close','up','fold']].copy()
    out['model'] = name
    out['prob'] = np.nan if prob is None else prob
    out['pred'] = classify(prob) if label is None else label
    return out


def replay(d):
    d = d.iloc[49:]
    if not np.isfinite(d[FEATURES]).all().all():
        raise ValueError('invalid features')
    for i, ids in enumerate(np.array_split(np.arange(len(d)//2,len(d)),3),1):
        test = d.iloc[ids].assign(fold=i)
        train = prior(d,test)
        rate = train.up.mean()
        yield records(test,'saved',label=test.prediction)
        yield records(test,'always_up',label=1)
        yield records(test,'always_down',label=0)
        yield records(test,'majority',label=int(rate>.5))
        yield records(test,'frequency',rate)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=.1))
        lr.fit(train[FEATURES],train.up)
        yield records(test,'logistic',lr.predict_proba(test[FEATURES])[:,1])
        for name in ['reference','candidate']:
            p,n = fit(train,test,name=='candidate')
            print(test.ticker.iloc[0],i,name,len(train),train.target_date.max(),test.date.min(),n)
            yield records(test,name,p)


def ratio(a,b):
    return a/b if b else np.nan


def metrics(d):
    y,z = d.up,d.pred
    a,b,c,e = np.bincount(2*y+z,minlength=4)
    down,up = ratio(a,a+b),ratio(e,c+e)
    fd,fu = ratio(2*a,2*a+b+c),ratio(2*e,2*e+b+c)
    m = dict(start=d.date.min(),end=d.date.max(),n=len(d),correct=a+e,accuracy=(a+e)/len(d),
             baseline=y.mean(),gain_pp=100*(a-c)/len(d),balanced=(down+up)/2,
             tn=a,fp=b,fn=c,tp=e,actual_up=c+e,actual_down=a+b,pred_up=b+e,pred_down=a+c,
             up_pct=100*z.mean(),down_pct=100*(1-z.mean()),constant=z.nunique()==1,
             recall_down=down,recall_up=up,precision_down=ratio(a,a+c),precision_up=ratio(e,b+e),
             f1_down=fd,f1_up=fu,macro_f1=(fd+fu)/2)
    p = d.prob
    if p.notna().all():
        m.update(brier=((p-y)**2).mean(),loss=log_loss(y,p.astype(float),labels=[0,1]),
                 mean=p.mean(),std=p.std(ddof=0),unique=p.nunique())
        m.update({f'p{k}':p.quantile(k/100) for k in (0,5,25,50,75,95,100)})
    if y.nunique()==2:
        m['auc'] = roc_auc_score(y,p if p.notna().all() else z)
    return m


def interval(d):
    daily = ((d.pred==d.up).astype(int)-d.up).groupby(d.date).agg(['sum','size']).to_numpy()
    n = len(daily)
    starts = np.random.default_rng(42).integers(n,size=(5000,(n+19)//20))
    idx = (starts[:,:,None]+np.arange(20)).reshape(5000,-1)[:,:n]%n
    delta,total = daily[idx].sum(axis=1).T
    return np.percentile(100*delta/total,[2.5,97.5])


def report(rows, prefix):
    d = pd.concat(rows,ignore_index=True)
    d['year'] = d.date.dt.year
    d.to_csv(OUT/f'{prefix}_predictions.csv',index=False)
    data = pd.concat([d,d.assign(ticker='ALL')])
    for period in ['total','year','fold']:
        output = []
        for (s,name,k),g in data.assign(total=0).groupby(['ticker','model',period]):
            m = metrics(g)
            if period=='total':
                m['lo'],m['hi'] = interval(g)
            output.append(dict(ticker=s,model=name,period=k,**m))
        table = pd.DataFrame(output)
        table.to_csv(OUT/f'{prefix}_{period}.csv',index=False)
        if period=='total':
            print(table[table.model.isin(['saved','candidate','reference'])][
                'ticker model n correct baseline accuracy gain_pp balanced recall_up recall_down pred_up lo hi'.split()].to_string(index=False))
            table[table.ticker!='ALL'].groupby('model')[['accuracy','balanced','gain_pp','macro_f1']].mean().to_csv(OUT/f'{prefix}_equal.csv')
    if prefix=='replay':
        for s in ['GOOGL','MSFT']:
            svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="660" height="320" style="background:white;font:15px sans-serif">',
                   f'<text x="20" y="25">{s} | Close-only replay • UP probability • counts per 0.05 bin</text>']
            for j,name in enumerate(['reference','candidate']):
                p = d[(d.ticker==s)&(d.model==name)].prob
                hist,_ = np.histogram(p,bins=20,range=(0,1))
                color = ['#315a89','#008573'][j]
                svg.append(f'<text x="{30+j*165}" y="305" fill="{color}">{name}</text>')
                for i,v in enumerate(hist):
                    if v:
                        x,y = 30+30*i+j*14,245-int(175*v/len(p))
                        svg.append(f'<rect x="{x}" y="{y}" width="14" height="{245-y}" fill="{color}"/><text x="{x+7}" y="{y-4}" text-anchor="middle" font-size="10">{v}</text>')
            svg.append('<path d="M30 245H630 M330 245V40" stroke="#999"/><text x="30" y="265">0</text><text x="319" y="265">0.5</text><text x="625" y="265">1</text></svg>')
            (OUT/f'{s}.svg').write_text(''.join(svg),encoding='utf8')


if __name__=='__main__' and '--eight' in sys.argv:
    from research_direction.full import main
    main()
elif __name__=='__main__':
    frames = []
    for s in TICKERS:
        path = ROOT/'ml_models'/'backtest_results'/f'{s}_equity_curve.csv'
        raw = pd.read_csv(path,parse_dates=['date']).assign(ticker=s,fold=0)
        print(s,len(raw),raw.date.min(),raw.date.max(),raw.prediction.sum(),hashlib.sha256(path.read_bytes()).hexdigest())
        if frames and not raw.date.iloc[:-1].equals(frames[0].date):
            raise ValueError('calendar mismatch')
        frames.append(prepare(raw))
    report([records(d,'saved',label=d.prediction) for d in frames],'archive')
    report([r for d in frames for r in replay(d)],'replay')
