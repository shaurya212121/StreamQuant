import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, ArrowDownRight, ArrowUpRight, BarChart3, ChevronRight, CircleHelp, Database, Layers3, Radio, ScanLine, Waves, CandlestickChart, Search, X } from 'lucide-react';
import { companies, demo, read, symbols, type Backtest, type Bar, type Intelligence, type Overview, type Symbol } from './data';
import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-600.css';
import '@fontsource/inter/latin-700.css';
import '@fontsource/jetbrains-mono/latin-400.css';
import {PredictionFlow} from './components/PredictionFlow';
import './style.css';

const usd = (n?:number|null) => n==null ? '—' : new Intl.NumberFormat('en-US',{style:'currency',currency:'USD'}).format(n);
const pct = (n?:number|null) => n==null ? '—' : (n>0?'+':'')+n.toFixed(2)+'%';
const date = (day?:string, year=false) => day ? new Date(day+'T12:00:00Z').toLocaleDateString('en-US',{month:'short',day:'numeric',...(year&&{year:'numeric'}),timeZone:'UTC'}) : '—';
const labels:Record<string,string>={sma_ratio:'Moving average ratio',macd:'MACD momentum',rsi:'Relative strength (RSI)',daily_return:'Daily return',volume_z_score:'Volume Z-score',rolling_sharpe:'Rolling Sharpe',rolling_max_drawdown:'Rolling drawdown',atr_20:'Average true range'};
type Point={date:string;value:number;volume?:number;benchmark?:number;open?:number;high?:number;low?:number};
function Chart({points,backtest=false,candles=false}:{points:Point[];backtest?:boolean;candles?:boolean}){
  const id=useId(),svg=useRef<SVGSVGElement>(null);
  const [width,setWidth]=useState(820);
  useEffect(()=>{
    if(!svg.current)return;
    const observer=new ResizeObserver(([entry])=>setWidth(Math.max(260,entry.contentRect.width)));
    observer.observe(svg.current);return ()=>observer.disconnect();
  },[points.length<2]);
  const [active,setActive]=useState<number|null>(null);
  useEffect(()=>setActive(null),[points]);
  if(points.length<2) return <div className="empty">Chart data is unavailable for this selection.</div>;
  const w=width,h=366,left=12,right=w-64,top=22,bottom=backtest?324:276;
  const vals=points.flatMap(p=>p.benchmark!=null?[p.value,p.benchmark]:candles?[p.low??p.value,p.high??p.value]:[p.value]);
  const lo=Math.min(...vals), hi=Math.max(...vals), gap=(hi-lo||1)*.10;
  const y=(n:number)=>bottom-(n-lo+gap)/(hi-lo+2*gap)*(bottom-top);
  const x=(i:number)=>left+i/(points.length-1)*(right-left);
  const line=points.map((p,i)=>(i?'L':'M')+x(i)+','+y(p.value)).join(' ');
  const benchmark=points.map((p,i)=>(i?'L':'M')+x(i)+','+y(p.benchmark??p.value)).join(' ');
  const maxVolume=Math.max(1,...points.map(p=>p.volume??0));
  const selected=active==null?undefined:points[active];
  function move(clientX:number, element:SVGSVGElement){
    const box=element.getBoundingClientRect();
    setActive(Math.max(0,Math.min(points.length-1,Math.round(((clientX-box.left)/box.width*w-left)/(right-left)*(points.length-1)))));
  }
  return <div className="chart-wrap">
    {selected&&<div className="chart-tip">{date(selected.date,true)} <b>{usd(selected.value)}</b>{selected.benchmark!=null&&<span>Buy & hold {usd(selected.benchmark)}</span>}</div>}
    <svg ref={svg} viewBox={`0 0 ${w} ${h}`} role="img" aria-label={backtest?'Strategy and buy-and-hold equity chart':'Closing price and daily volume chart'} tabIndex={0}
      onPointerMove={e=>move(e.clientX,e.currentTarget)} onPointerLeave={()=>setActive(null)}
      onKeyDown={e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();setActive(old=>Math.max(0,Math.min(points.length-1,(old??points.length-1)+(e.key==='ArrowLeft'?-1:1))));}}}>
      <defs><linearGradient id={id} x1="0" x2="0" y1="0" y2="1"><stop stopColor="#49e2be" stopOpacity=".22"/><stop offset="1" stopColor="#49e2be" stopOpacity="0"/></linearGradient></defs>
      {Array.from({length:5},(_,i)=>{const v=hi+gap-i*(hi-lo+2*gap)/4, yy=y(v);return <g key={i}><line x1={left} y1={yy} x2={right} y2={yy} className="gridline"/><text x={right+12} y={yy+4}>{backtest?'$'+(v/1000).toFixed(1)+'k':'$'+v.toFixed(0)}</text></g>;})}
      {candles ? points.map((p,i)=>{
        const open=p.open??p.value, high=p.high??Math.max(open,p.value), low=p.low??Math.min(open,p.value);
        const width=Math.min(13,(right-left)*.64/points.length), color=p.value>=open?'#39efaa':'#fb7283';
        return <g key={p.date}><line x1={x(i)} x2={x(i)} y1={y(high)} y2={y(low)} stroke={color}/>
          <rect x={x(i)-width/2} y={Math.min(y(open),y(p.value))} width={width} height={Math.max(1.4,Math.abs(y(open)-y(p.value)))} fill={color}/></g>;
      }) : <>
        <path d={line+` L${right},${bottom} L${left},${bottom} Z`} fill={`url(#${id})`}/>
        {backtest&&<path d={benchmark} className="benchmark"/>}
        <path d={line} className="price-line"/>
      </>}
      {!backtest&&points.map((p,i)=>{const height=(p.volume??0)/maxVolume*42;return <rect key={p.date} x={x(i)-2} y={334-height} width={Math.min(8,(right-left)*.8/points.length)} height={height} fill={i>0&&p.value<points[i-1].value?'#b66b76':'#459a88'} opacity=".58"/>;})}
      {Array.from({length:5},(_,i)=>{const n=Math.round(i*(points.length-1)/4);return <text key={i} x={x(n)} y={358} textAnchor={i===0?'start':i===4?'end':'middle'}>{date(points[n].date)}</text>;})}
      {selected&&active!==null&&<g><line x1={x(active)} y1={top} x2={x(active)} y2={334} stroke="#668292" strokeDasharray="5 5"/><circle cx={x(active)} cy={y(selected.value)} r="5" fill="#59e9c5" stroke="#101822" strokeWidth="2"/></g>}
    </svg>
  </div>;
}

function App(){
  const getTicker=()=>{const value=new URLSearchParams(location.search).get('ticker');return symbols.includes(value as Symbol)?value as Symbol:'AAPL';};
  const [ticker,setTicker]=useState<Symbol>(getTicker);
  const [tab,setTab]=useState<'overview'|'backtest'>(new URLSearchParams(location.search).get('view')==='backtest'?'backtest':'overview');
  const [range,setRange]=useState(60);
  const [chartStyle,setChartStyle]=useState<'candles'|'line'>('candles');
  const [query,setQuery]=useState('');
  const [mode,setMode]=useState<'demo'|'live'>(new URLSearchParams(location.search).get('data')==='demo'?'demo':'live');
  const [overview,setOverview]=useState<Overview[]>([]);
  const [stock,setStock]=useState<{ticker:Symbol;bars?:Bar[];intel?:Intelligence;backtest?:Backtest;historyError?:boolean;intelError?:boolean;backtestError?:boolean}>();
  const fixture=useMemo(()=>demo(ticker),[ticker]);
  useEffect(()=>{const handle=()=>setTicker(getTicker());window.addEventListener('popstate',handle);return()=>window.removeEventListener('popstate',handle);},[]);
  useEffect(()=>{
    if(mode!=='live') return;
    const controller=new AbortController();
    read<Overview[]>('/api/market/overview',controller.signal).then(setOverview).catch(()=>{if(!controller.signal.aborted)setOverview([]);});
    return ()=>controller.abort();
  },[mode]);
  useEffect(()=>{
    const controller=new AbortController();
    setStock({ticker});
    const save=(part:Partial<NonNullable<typeof stock>>)=>{if(!controller.signal.aborted)setStock(current=>current?.ticker===ticker?{...current,...part}:current);};
    if(mode==='live'){
      read<{data:Bar[]}>(`/api/stocks/${ticker}?limit=126`,controller.signal).then(result=>save({bars:[...result.data].sort((a,b)=>a.date.localeCompare(b.date))})).catch(()=>save({historyError:true}));
      read<Intelligence>(`/api/stocks/${ticker}/intelligence`,controller.signal).then(intel=>save({intel})).catch(()=>save({intelError:true}));
    }
    (mode==='demo'
      ? read<Record<Symbol,Backtest>>('/backtests.json',controller.signal).then(all=>all[ticker])
      : read<Backtest>(`/api/stocks/${ticker}/backtest`,controller.signal)
    ).then(backtest=>save({backtest})).catch(()=>save({backtestError:true}));
    return ()=>controller.abort();
  },[ticker,mode]);
  function select(next:Symbol){
    setTicker(next);
    const url=new URL(location.href);
    url.searchParams.set('ticker',next);
    history.pushState(null,'',url);
  }
  function changeMode(next:'demo'|'live'){
    setMode(next);setStock(undefined);setOverview([]);
    const url=new URL(location.href);
    url.searchParams.set('data',next);
    history.replaceState(null,'',url);
  }
  const filteredSymbols=symbols.filter(symbol=> (symbol+' '+companies[symbol][0]).toLowerCase().includes(query.trim().toLowerCase()));
  const current=stock?.ticker===ticker?stock:undefined;
  const bars=mode==='demo'?fixture.bars:current?.bars;
  const intel=mode==='demo'?fixture.intel:current?.intel;
  const rows=useMemo(()=>bars?.slice(-range).map(p=>({date:p.date,value:p.close,volume:p.volume,open:p.open,high:p.high,low:p.low}))??[],[bars,range]);
  const curve=useMemo(()=>current?.backtest?.equity_curve.map(p=>({date:p.date,value:p.strategy_equity,benchmark:p.buyhold_equity}))??[],[current?.backtest]);
  const latest=bars?.at(-1), previous=bars?.at(-2), change=latest&&previous?(latest.close/previous.close-1)*100:undefined;
  const [name,sector]=companies[ticker];
  const drivers=intel?.ml_trend_layer.top_drivers??[];

  const metrics=current?.backtest?.metrics;
  const pending=intel?.nlp_sentiment_layer.status==='PROCESSING_IN_BACKGROUND';
  const priceDay=intel?.as_of_date??latest?.date;
  const stale=mode==='live'&&!!priceDay&&Date.now()-new Date(priceDay+'T00:00:00Z').getTime()>7*86400000;
  return <>
    <header className="topbar"><a href="/" className="brand" aria-label="StreamQuant home"><div className="brand-icon"><Waves size={21}/></div>Stream<span>Quant</span></a><div className="top-divider"/><div className="workspace-label">Equity research terminal</div><div className="source-toggle"><Radio size={15}/><select aria-label="Data source" value={mode} onChange={e=>changeMode(e.target.value as 'demo'|'live')}><option value="demo">Demo data</option><option value="live">Live API</option></select></div></header>
    <div className="layout">
      <aside className="sidebar">
        <div className="rail-head"><Layers3 size={17}/> Watchlist</div>
        <p className="rail-description">NASDAQ <span>{symbols.length} SYMBOLS</span></p>
        <div className="symbol-search flex items-center gap-2"><Search size={15}/><input aria-label="Filter watchlist" placeholder="Find a symbol" value={query} onChange={e=>setQuery(e.target.value)}/>{query&&<button aria-label="Clear search" onClick={()=>setQuery('')}><X size={14}/></button>}</div>
        <div className="ticker-list">
          {filteredSymbols.map(symbol=>{const i=symbols.indexOf(symbol);const item=overview.find(row=>row.ticker===symbol);const p=mode==='demo'?companies[symbol][2]:item?.latest_price;const delta=mode==='demo'?(1.24-i*.43):item?.pct_change;return <button key={symbol} aria-pressed={ticker===symbol} onClick={()=>select(symbol)} className={'ticker '+(ticker===symbol?'selected':'')}>
            <span className={'monogram color-'+i}>{symbol.slice(0,1)}</span><span className="ticker-name"><b>{symbol}</b><small>{companies[symbol][0]}</small></span><span className="ticker-quote"><b>{usd(p)}</b><small className={delta==null?'':delta>=0?'positive':'negative'}>{pct(delta)}</small></span>
          </button>;})}
          {!filteredSymbols.length&&<p className="no-results">No matching symbols.</p>}
        </div>
        <div className="rail-foot"><Database size={15}/> <div>Daily market bars<small>USD · US equities</small></div></div>
      </aside>
      <main>
        <div className="breadcrumbs">Markets <ChevronRight size={14}/> US Equities <ChevronRight size={14}/> <strong>{ticker}</strong></div>
        <section className="instrument">
          <div className="instrument-title"><div className="instrument-meta">{ticker} <span>/</span> NASDAQ <span>/</span> {sector}</div><h1>{name}</h1></div>
          <div className="instrument-price"><strong>{usd(latest?.close??intel?.latest_close)}</strong><span className={change==null?'':change>=0?'positive':'negative'}>{change!=null&&(change>=0?<ArrowUpRight size={15}/>:<ArrowDownRight size={15}/>)}{pct(change)}</span><small>{stale?'Stale bar · ':''}As of {date(priceDay,true)}</small></div>
        </section>
        <PredictionFlow key={ticker+mode} ticker={ticker} intel={intel} demo={mode==="demo"} failed={!!current?.intelError} labels={labels}/>
        {mode==='live'&&current?.intelError&&<div className="fallback-banner"><span>Live backend unreachable (start FastAPI &amp; check Supabase). You can preview the full UI with Demo data.</span><button onClick={()=>changeMode('demo')}>Switch to Demo data</button></div>}
        <nav className="tabs flex items-center" aria-label="Research view"><button aria-pressed={tab==='overview'} onClick={()=>setTab('overview')}><Activity size={16}/> Overview</button><button aria-pressed={tab==='backtest'} onClick={()=>setTab('backtest')}><BarChart3 size={16}/> Backtest</button></nav>
        {tab==='overview'?<div className="research-grid">
          <div className="overview-main">
            <section className="card chart-card">
              <div className="card-head"><div><h2>{ticker} <span className="chart-title-divider">/</span> Price history</h2><p>Daily OHLC and trading volume</p></div><div className="chart-controls flex flex-wrap items-center justify-end gap-2"><div className="chart-modes flex gap-1" aria-label="Chart style"><button aria-label="Candlestick chart" title="Candlesticks" aria-pressed={chartStyle==='candles'} onClick={()=>setChartStyle('candles')}><CandlestickChart size={16}/></button><button aria-label="Line chart" title="Line chart" aria-pressed={chartStyle==='line'} onClick={()=>setChartStyle('line')}><Activity size={16}/></button></div><div className="ranges" aria-label="Chart range">{[[5,'1W'],[22,'1M'],[60,'3M'],[126,'6M']].map(([n,label])=><button key={n} aria-pressed={range===n} onClick={()=>setRange(Number(n))}>{label}</button>)}</div></div></div>
              {current?.historyError&&mode==='live'?<div className="empty">Price history is unavailable. Check that FastAPI is running.</div>:!bars?<div className="empty">Loading price history…</div>:<Chart points={rows} candles={chartStyle==='candles'}/>}
              <div className="chart-foot"><span><i/> {chartStyle==='candles'?'OHLC':'Close price'}</span><span><i/> Volume</span><span className="chart-unit">USD · Daily</span></div>
            </section>
            <section className="card drivers"><div className="card-head"><div><h2><ScanLine size={18}/> Model drivers</h2><p>Largest contributions to this prediction</p></div><span title="SHAP values explain contributions to the model output." tabIndex={0} className="help"><CircleHelp size={18}/></span></div>
              {!drivers.length?<p className="empty small-empty">Feature contributions are unavailable.</p>:drivers.map(d=><div className="driver" key={d.feature}><span>{labels[d.feature]??d.feature}</span><div className="driver-track"><div className={d.shap_impact>=0?'up':'down'} style={{width:Math.min(100,Math.abs(d.shap_impact)/Math.max(.001,...drivers.map(x=>Math.abs(x.shap_impact)))*100)+'%'}}/></div><b className={d.shap_impact>=0?'positive':'negative'}>{d.shap_impact>=0?'+':''}{d.shap_impact.toFixed(4)}</b></div>)}
            </section>
          </div>
          <section className="card signal-card">
            <div className="card-head"><div><h2><Waves size={18}/> Signal analysis</h2><p>Next trading session</p></div></div>
            {current?.intelError&&mode==='live'?<div className="empty small-empty">Intelligence is unavailable. Price history can still load independently.</div>:!intel?<div className="empty small-empty">Loading intelligence…</div>:<>
              <div className="signal-row"><span>News sentiment</span><b className={!pending&&intel.nlp_sentiment_layer.sentiment_score>0?'positive':''}>{pending?'Processing':intel.nlp_sentiment_layer.status!=='AVAILABLE'?'Unavailable':intel.nlp_sentiment_layer.sentiment_score.toFixed(2)}</b><small>{pending?'Background analysis pending':intel.nlp_sentiment_layer.headline_count+' headlines · '+intel.nlp_sentiment_layer.method+(intel.nlp_sentiment_layer.is_stale?' · Stale':'')}</small></div>
              <div className="signal-row"><span>Volume anomaly</span><b>{intel.statistical_anomaly_layer.is_anomaly==null?'Unavailable':intel.statistical_anomaly_layer.is_anomaly?'Elevated':'Normal'}</b><small>{intel.statistical_anomaly_layer.volume_z_score==null?'Z-score unavailable':intel.statistical_anomaly_layer.volume_z_score.toFixed(2)+' σ from rolling mean'}</small></div>
            </>}
          </section>
        </div>:<section className="card backtest">
          <div className="card-head"><div><h2>Strategy vs. buy and hold</h2><p>{metrics?date(String(metrics.test_period_start),true)+' – '+date(String(metrics.test_period_end),true):'Historical simulation'}</p></div>{mode==='demo'&&<span className="source-tag">Repository snapshot</span>}</div>
          {current?.backtestError?<div className="empty">Backtest results are unavailable.</div>:!metrics?<div className="empty">Loading backtest…</div>:<>
            <div className="metric-row">{[['Strategy return','total_return_pct',true],['Buy & hold','buy_hold_return_pct',true],['Max drawdown','max_drawdown_pct',true],['Sharpe ratio','sharpe_ratio',false]].map(([label,key,percent])=>{const value=metrics[String(key)];return <div key={String(key)}><span>{label}</span><b>{typeof value==='number'?(percent?pct(value):value.toFixed(2)):'—'}</b></div>;})}</div>
            <Chart points={curve} backtest/><div className="chart-foot"><span><i/> Strategy</span><span><i/> Buy and hold</span></div>
            <p className="method">Direction-based simulation using daily bars. The recorded strategy applies the previous signal to close-to-close returns. Transaction cost assumption: {typeof metrics.slippage_pct==='number'?(metrics.slippage_pct*100).toFixed(2)+'% per position change':'see source metrics'}.</p>
          </>}
        </section>}
        <footer>{mode==='demo'?'Illustrative prices and signals. Backtests use saved repository results.':'Data supplied by the StreamQuant FastAPI service.'}<span>StreamQuant Research</span></footer>
      </main>
    </div>
  </>;
}
createRoot(document.getElementById('root')!).render(<App/>);
