"""Pass an adjusted CSV for the one-session audit. No args runs the legacy audit."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

OUT = Path(__file__).resolve().parents[1] / 'research_direction/eight/audit'
BASIC = ['ret1','trend','macd_pct','atr_pct','rsi','z']
RAW = ['ret1','trend','macd','atr','rsi','z','sharpe','drawdown']
FULL = BASIC + ['ret5','ret20','ret60','gap','intraday','location','vol','vol_ratio',
                'peer1','relative5','relative20','breadth','peer_vol','weekday']
MODELS = ['original10','original50','logistic_basic','logistic_full','xgb_basic',
          'xgb_full','lightgbm_full','forest_full','blend','momentum','reversal','majority']


def features(bars, ticker, horizon):
    stock = bars.xs(ticker,level=1,axis=1)
    close = stock.Close
    peers = bars.Close.drop(columns=ticker)
    other = peers.pct_change()
    f = pd.DataFrame(index=stock.index)
    for n in [1,5,20,60]:
        f[f'ret{n}'] = close.pct_change(n)
    f['trend'] = close.rolling(10).mean()/close.rolling(50).mean()-1
    f['macd'] = close.ewm(span=12,adjust=False).mean()-close.ewm(span=26,adjust=False).mean()
    f['macd_pct'] = f.macd/close
    prev = close.shift()
    f['atr'] = (np.maximum(stock.High,prev)-np.minimum(stock.Low,prev)).rolling(20).mean()
    f['atr_pct'] = f.atr/close
    delta = close.diff()
    f['rsi'] = (100*delta.clip(lower=0).rolling(14).sum()/delta.abs().rolling(14).sum()).fillna(50)
    volume = stock.Volume.rolling(20)
    f['z'] = (stock.Volume-volume.mean())/volume.std()
    f['vol'] = f.ret1.rolling(20).std()
    f['sharpe'] = f.ret1.rolling(20).mean()/(f.vol+1e-6)*np.sqrt(252)
    f['drawdown'] = close/close.rolling(20).max()-1
    f['vol_ratio'] = f.ret1.rolling(5).std()/f.vol
    f['gap'] = stock.Open/prev-1
    f['intraday'] = close/stock.Open-1
    f['location'] = (close-stock.Low)/(stock.High-stock.Low)
    f['peer1'] = other.mean(axis=1)
    for n in [5,20]:
        f[f'relative{n}'] = f[f'ret{n}']-peers.pct_change(n).mean(axis=1)
    f['breadth'] = (other>0).mean(axis=1)
    f['peer_vol'] = f.peer1.rolling(20).std()
    f['weekday'] = f.index.weekday
    f['ticker'] = ticker
    f['end'] = f.index.to_series().shift(-horizon)
    f['up'] = (close.shift(-horizon)>close).astype(int)
    f['next_open'] = stock.Open.shift(-1)
    return f.replace([np.inf,-np.inf],np.nan).dropna()


def estimate(train, test, name):
    def fit(model, columns, rows, sample):
        model.fit(rows[columns],rows.up)
        return model.predict_proba(sample[columns])[:,1]
    if name.startswith('original'):
        result = np.empty(len(test))
        for ticker in train.ticker.unique():
            mask = test.ticker == ticker
            model = XGBClassifier(n_estimators=int(name[8:]),learning_rate=.03,max_depth=4,
                                  subsample=.8,colsample_bytree=.8,random_state=42,n_jobs=2)
            result[mask] = fit(model,RAW,train[train.ticker==ticker],test[mask])
        return result
    if name.startswith('logistic'):
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.1))
    elif name.startswith('forest'):
        model = RandomForestClassifier(n_estimators=80,max_depth=5,min_samples_leaf=60,
                                       n_jobs=1,random_state=42)
    else:
        params = dict(n_estimators=30,max_depth=2,learning_rate=.05,min_child_weight=20,
                      n_jobs=1,random_state=42)
        model = XGBClassifier(**params) if name.startswith('xgb') else LGBMClassifier(
            **params,num_leaves=4,verbosity=-1)
    return fit(model, BASIC if name.endswith('basic') else FULL,train,test)


def walk(data):
    predictions = []
    for year in range(2016,2027):
        sample = data[data.index.year==year]
        train = data[data.end<sample.index.min()]
        out = sample[['ticker','up','end','next_open','vol','trend']].copy()
        out['base'] = train.up.mean()
        out['high_vol'] = sample.vol > train.vol.median()
        for name in MODELS[:8]:
            out[name] = estimate(train,sample,name)
        out['blend'] = out[['logistic_full','xgb_full','lightgbm_full']].mean(axis=1)
        out['momentum'] = (sample.ret20>0).astype(float)
        out['reversal'] = (sample.ret1<0).astype(float)
        out['majority'] = sample.ticker.map(train.groupby('ticker').up.mean())
        predictions.append(out)
    return pd.concat(predictions)


def metrics(frame, name):
    prob = frame[name]
    call = prob>.5
    hit = call==frame.up
    return dict(model=name, calls=len(frame),accuracy=hit.mean(),baseline=frame.up.mean(),
                gain=hit.mean()-frame.up.mean(),up_share=call.mean(),
                balanced=(call[frame.up==1].mean()+1-call[frame.up==0].mean())/2,
                brier=((prob-frame.up)**2).mean() if name not in ['momentum','reversal'] else np.nan)


def interval(frame, name, dates):
    delta = ((frame[name]>.5)==frame.up).astype(int)-frame.up
    daily = delta.groupby(level=0).agg(['sum','size']).reindex(dates,fill_value=0).to_numpy()
    rng = np.random.default_rng(42)
    gains = []
    for _ in range(30):
        starts = rng.integers(len(daily),size=(100,int(np.ceil(len(daily)/20))))
        ids = (starts[:,:,None]+np.arange(20)).reshape(100,-1)[:,:len(daily)]
        total,count = daily[ids%len(daily)].sum(axis=1).T
        gains.extend(total[count>0]/count[count>0])
    return np.quantile(gains,[.025,.975])


def simulate(frame, name, cost):
    price = frame.pivot(columns='ticker',values='next_open')
    exposure = frame.pivot(columns='ticker',values=name).gt(.5).astype(float)
    if name=='base':
        exposure[:] = 1
    exposure.iloc[-1] = 0
    change = exposure.diff().fillna(exposure).abs()
    returns = price.pct_change().shift(-1).fillna(0)
    wealth = ((1+returns*exposure)*(1-change*cost)).cumprod().mean(axis=1)
    return dict(model=name, cost=cost, total_return=wealth.iloc[-1]-1,
                drawdown=(wealth/wealth.cummax().clip(lower=1)-1).min(),changes=change.sum().sum())


def audit(bars,horizon, portfolio=True):
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.concat([features(bars,s,horizon) for s in bars.Close]).sort_index()
    assert data.groupby(level=0).size().eq(6).all()
    out = walk(data)
    dev = out[out.end.dt.year<=2020]
    test = out[out.index.year>=2021]
    winner = max(MODELS[:9],key=lambda n:metrics(dev,n)['gain'])
    def selective(rows, margin):
        return rows[(rows[winner]-rows.base).abs()>=margin]
    margins = [m for m in [0,.01,.02,.04] if len(selective(dev,m))>=len(dev)*.25]
    margin = max(margins,key=lambda m:metrics(selective(dev,m),winner)['gain'])
    selected = selective(test,margin)
    print('Horizon',horizon,'locked',winner,margin,'test',test.index.min(),test.end.max())
    for sample in [test,selected]:
        print(metrics(sample,winner),interval(sample,winner,test.index.unique()))
    for label,rows in [('development',dev),('evaluation',test)]:
        table = pd.DataFrame([metrics(rows,n) for n in MODELS+['base']])
        table.to_csv(OUT/f'{label}_{horizon}.csv',index=False)
        if label=='evaluation':
            print(table.round(4).to_string(index=False))
    for key,groups in [('year',test.index.year),('ticker',test.ticker),
                       ('volatility',test.high_vol),('trend',test.trend>0)]:
        pd.DataFrame([dict(group=g,**metrics(rows,n)) for g,rows in test.groupby(groups)
                      for n in MODELS]).to_csv(OUT/f'{key}_{horizon}.csv',index=False)
    test.to_csv(OUT/f'predictions_{horizon}.csv')
    if portfolio and horizon==1:
        trades = pd.DataFrame([simulate(test,n,c) for n in MODELS+['base'] for c in [0,.0005,.001]])
        print(trades[trades.model.isin([winner,'base','original10','original50'])].round(4))
        trades.to_csv(OUT/'trading.csv',index=False)


if __name__=='__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ml_models.direction import check_bars
    path = sys.argv[1] if len(sys.argv)>1 else '../research-bars.csv'
    bars = pd.read_csv(path,header=[0,1],index_col=0,parse_dates=True)
    check_bars(bars, ['AAPL', 'AMZN', 'GOOGL', 'MSFT', 'NVDA', 'TSLA'])
    if len(sys.argv) > 1:
        audit(bars, 1, portfolio=False)
    else:
        for horizon in (1, 5):
            audit(bars, horizon)
