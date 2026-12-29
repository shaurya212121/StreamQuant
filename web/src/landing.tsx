import {useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {ArrowDown,ArrowUpRight} from 'lucide-react';
import {companies,docsUrl,HAS_API_CONFIG,healthUrl,read,symbols,demo,type Bar,type Backtest,type Intelligence,type Symbol} from './data';
import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-600.css';
import '@fontsource/newsreader/latin-400.css';
import '@fontsource/jetbrains-mono/latin-400.css';
import './landing.css';

const money=new Intl.NumberFormat('en-US',{style:'currency',currency:'USD'});
const features:Record<string,string>={sma_ratio:'Moving average ratio',macd:'MACD momentum',rsi:'Relative strength',daily_return:'Daily return',volume_z_score:'Volume Z-score',rolling_sharpe:'Rolling Sharpe',rolling_max_drawdown:'Rolling drawdown',atr_20:'Average true range'};

function Mark(){return <svg viewBox="0 0 40 40" aria-hidden="true"><path d="M6 27 15 18l6 5 13-15M21 31h13V18" fill="none" stroke="currentColor" strokeWidth="3.4" strokeLinecap="round" strokeLinejoin="round"/></svg>;}
function Words({text}:{text:string}){return <span className="reveal-words">{text.split(' ').map((word,i)=><span key={i}>{word}{' '}</span>)}</span>;}
const steps=['Daily market ingest','Feature calculation','XGBoost direction','SHAP explanation'];
const reduced=()=>matchMedia('(prefers-reduced-motion: reduce)').matches;
const directionFor=(intel?:Intelligence)=>intel?.ml_trend_layer.prediction==='BULLISH'?'↑ Up':intel?.ml_trend_layer.prediction==='BEARISH'?'↓ Down or flat':null;

type StockPreview={intel:Intelligence;bars:Bar[];demo:boolean};

function Landing(){
  const [ticker,setTicker]=useState<Symbol>('NVDA');
  const [stocks,setStocks]=useState<Partial<Record<Symbol,StockPreview>>>({});
  const canvas=useRef<HTMLDivElement>(null);
  const [healthy,setHealthy]=useState(false);
  const [metrics,setMetrics]=useState<Record<string,Backtest>>({});
  const pointer=useRef<HTMLDivElement>(null);
  useEffect(()=>{
    let dispose:undefined|(()=>void),cancelled=false;
    if(!reduced())void import('./landingScene').then(({mountScene})=>{if(!cancelled&&canvas.current)dispose=mountScene(canvas.current,index=>setTicker(symbols[index]));}).catch(()=>{});
    return ()=>{cancelled=true;dispose?.();};
  },[]);
  useEffect(()=>{
    const cursor=pointer.current;
    if(!cursor||reduced()||!matchMedia('(pointer:fine)').matches)return;
    const move=(event:PointerEvent)=>{cursor.style.setProperty('--x',event.clientX+'px');cursor.style.setProperty('--y',event.clientY+'px');cursor.dataset.hot=String((event.target as Element).closest('a,button')!==null);cursor.hidden=false;};
    const leave=()=>{cursor.hidden=true;};
    document.addEventListener('pointermove',move);document.addEventListener('pointerleave',leave);
    return ()=>{document.removeEventListener('pointermove',move);document.removeEventListener('pointerleave',leave);};
  },[]);
  useEffect(()=>{
    const request=new AbortController();
    if(healthUrl){
      read<{status:string}>(healthUrl,request.signal).then(data=>{if(!request.signal.aborted)setHealthy(data.status==='Online');}).catch(()=>{});
    }
    read<Record<string,Backtest>>('/backtests.json',request.signal).then(setMetrics).catch(()=>{});
    if(!HAS_API_CONFIG){
      const demoStocks=Object.fromEntries(symbols.map(symbol=>[symbol,{...demo(symbol),demo:true}])) as Partial<Record<Symbol,StockPreview>>;
      setStocks(demoStocks);
      return ()=>request.abort();
    }
    for(const symbol of symbols){
      const path=`/api/stocks/${symbol}`;
      Promise.all([read<Intelligence>(path+'/intelligence',request.signal),read<{data:Bar[]}>(path+'?limit=270',request.signal)])
        .then(([intel,{data}]):StockPreview=>{
          const bars=data.slice().sort((a,b)=>a.date.localeCompare(b.date));
          const last=bars.at(-1);
          if(!last)throw new Error('No daily bars');
          const cutoff=new Date(last.date+'T00:00:00Z');
          cutoff.setUTCFullYear(cutoff.getUTCFullYear()-1);
          return {intel,bars:bars.filter(bar=>Date.parse(bar.date)>=cutoff.getTime()),demo:false};
        })
        .catch(():StockPreview=>({...demo(symbol),demo:true}))
        .then(value=>{if(!request.signal.aborted)setStocks(previous=>({...previous,[symbol]:value}));});
    }
    return ()=>request.abort();
  },[]);
  const current=stocks[ticker],hero=stocks.NVDA;
  const isDemo=current?.demo??false,heroDemo=hero?.demo??false;
  const intel=current?.intel,heroSignal=hero?.intel;
  const model=intel?.ml_trend_layer;
  const direction=directionFor(intel);
  const research=`/app?ticker=${ticker}&data=${isDemo?'demo':'live'}`;
  const stockMetrics=metrics[ticker]?.metrics;
  const runs=Object.values(metrics).map(item=>item.metrics);
  const accuracies=runs.map(run=>Number(run.accuracy_pct)).filter(Number.isFinite);
  const days=runs.map(run=>Number(run.test_days)).filter(Number.isFinite);
  const volume=current&&{bars:current.bars.slice(-8),demo:current.demo};
  const maxVolume=Math.max(1,...(volume?.bars.map(bar=>bar.volume)??[]));
  useEffect(()=>{
    const key=(event:KeyboardEvent)=>{
      if(event.key==='Enter'&&event.target===document.body)location.assign(research);
    };
    window.addEventListener('keydown',key);
    return ()=>window.removeEventListener('keydown',key);
  },[research]);
  return <>
    <header className="masthead">
      <a className="brand" href="/"><Mark/>StreamQuant</a>
      <nav aria-label="Main navigation"><a href="#outlook">Signals</a><a href="#method">How it works</a><a href={research+'&view=backtest'}>Backtest</a>{docsUrl&&<a href={docsUrl} target={docsUrl.startsWith('http')?'_blank':undefined} rel={docsUrl.startsWith('http')?'noreferrer':undefined}>Docs</a>}</nav>
      <div className="nav-actions">{healthy&&<span className="health">API online</span>}<a className="primary" href={research}>Enter Research <ArrowUpRight size={15}/></a></div>
    </header>
    <main className="landing-story">
      <div className="ribbon-fallback" aria-hidden="true"/>
      <div ref={canvas} className="ribbon-canvas" aria-hidden="true"/>
      <section className="hero" aria-labelledby="hero-title">
        <div className="hero-copy">
          <p className="pill">Open research project · {symbols.length} tickers</p>
          <h1 id="hero-title">Stream<em>Quant</em></h1>
          <p>Explore next-session price swings, unusual trading volume and the evidence behind each forecast.</p>
          <div className="hero-actions"><a className="primary" href={research}>Enter Research <ArrowUpRight size={17}/></a><a className="ghost" href="#method">How it works <ArrowDown size={16}/></a></div>
        </div>
        </section><section className="signal-stage"><aside className="hero-signal">
          <div className="result-top"><span className="micro">NVDA / Next-session signal</span>{heroDemo&&<span className="demo-label">DEMO</span>}</div>
          <h2>{directionFor(heroSignal)??'Signal unavailable'}</h2>
          {heroSignal&&<><p className="confidence"><b>{heroSignal.ml_trend_layer.confidence_pct?.toFixed(2)??'—'}%</b> model confidence</p><dl className="run-log"><div><dt>Input close</dt><dd>{heroSignal.as_of_date}</dd></div><div><dt>Volume</dt><dd>{heroSignal.statistical_anomaly_layer.is_anomaly==null?'Unavailable':heroSignal.statistical_anomaly_layer.is_anomaly?'Anomaly':'Typical'}</dd></div><div><dt>Sentiment</dt><dd>{heroSignal.nlp_sentiment_layer.status==='AVAILABLE'?(heroSignal.nlp_sentiment_layer.is_stale?'Stale':'Available'):heroSignal.nlp_sentiment_layer.status==='PROCESSING_IN_BACKGROUND'?'Processing':'Unavailable'}</dd></div></dl></>}
          <p className="limitation">Always-up baseline and served-model hit rate are unavailable.</p>
        </aside>
      </section>
      <section id="outlook" className="ticker-chapter">
      <div className="outlook" aria-labelledby="outlook-title">
        <header><p className="micro">Market overview</p><h2 id="outlook-title"><Words text="One stock at a time."/></h2></header>
        <div className="instrument-grid">
          <div className="watch" aria-label="Choose a stock">
            {symbols.map(symbol=>{
              const quote=stocks[symbol];
              return <button key={symbol} type="button" aria-pressed={ticker===symbol} onClick={()=>setTicker(symbol)}>
                <span><b>{symbol}</b><small>{companies[symbol][0]}</small></span>
                <span className="quote">{quote?.demo?'DEMO':quote?.bars.at(-1)?money.format(quote.bars.at(-1)!.close):'—'}</span>
              </button>;
            })}
          </div>
          <article className="result" aria-label={ticker+' outlook'} aria-busy={!current}>
            <div className="result-top"><span className="micro">{ticker} / Next-session outlook</span>{isDemo&&<span className="demo-label">DEMO</span>}<span className="micro">{intel?.as_of_date?'Daily close · '+intel.as_of_date:'Backend daily data'}</span></div>
            <h3 aria-live="polite">{direction??(current?'Signal unavailable':'Loading signal…')}</h3>
            {direction&&model?.confidence_pct!=null&&<p className="confidence"><b>{model.confidence_pct.toFixed(2)}%</b> model confidence</p>}
            {intel&&<dl className="run-log"><div><dt>Volume</dt><dd>{intel.statistical_anomaly_layer.is_anomaly==null?'Unavailable':intel.statistical_anomaly_layer.is_anomaly?'Anomaly':'Typical'}</dd></div><div><dt>News sentiment</dt><dd>{intel.nlp_sentiment_layer.status==='AVAILABLE'?(intel.nlp_sentiment_layer.is_stale?'Stale':'Available'):intel.nlp_sentiment_layer.status==='PROCESSING_IN_BACKGROUND'?'Processing':'Unavailable'}</dd></div></dl>}
            {intel?.as_of_date&&Date.now()-Date.parse(intel.as_of_date)>7*86400000&&<p className="warning">The latest stored close is more than a week old.</p>}
            {model?.top_drivers?.length?<div className="drivers"><h4>What moved the model</h4><ul>{model.top_drivers.map(driver=><li key={driver.feature}><span>{features[driver.feature]??driver.feature}</span><strong>{driver.shap_impact>=0?'+':''}{driver.shap_impact.toFixed(4)} SHAP</strong></li>)}</ul></div>:null}
            <p className="limitation">{typeof stockMetrics?.accuracy_pct==='number'?`Approach-level backtest · ${stockMetrics.accuracy_pct.toFixed(2)}% directional accuracy. `:''}Always-up baseline and served-model hit rate are unavailable.</p>
            <a className="research-link" href={research}>Open {ticker} in Research <ArrowUpRight size={17}/></a>
          </article>
        </div>
      </div></section>
      <section id="method" className="chapter method">
        <div><p className="micro">Method</p><h2><Words text="From a daily close to an"/><em> explanation.</em></h2></div>
        <div className="method-panel"><div className="process-progress" aria-hidden="true"><span/></div><ol>{steps.map(step=><li key={step}>{step}</li>)}</ol><p className="micro">Pipeline stages · Process guide</p></div>
      </section>
      <section className="chapter numbers">
        <div><p className="micro">Approach-level backtest</p><h2>Numbers <em>in context.</em></h2><p>These figures describe the historical testing approach. Always-up accuracy and hit rates for the served models are unavailable.</p></div>
        <dl><div><dt>Supported stocks</dt><dd data-count={symbols.length}>{symbols.length}</dd></div>{days.length>0&&<div><dt>Longest test window</dt><dd>{Math.max(...days)} sessions</dd></div>}{accuracies.length>0&&<div><dt>Directional accuracy range</dt><dd>{Math.min(...accuracies).toFixed(2)}–{Math.max(...accuracies).toFixed(2)}%</dd></div>}</dl>
      </section>
      <section className="chapter volume-chapter">
        <div><p className="micro">{ticker} / Session volume {volume?.demo?'· DEMO':''}</p><h2>Volume by <em>session.</em></h2><p>{volume?.bars.at(-1)?'Latest session · '+volume.bars.at(-1)!.date:'Volume data is loading.'}</p></div>
        <div className="volume-bars" role="img" aria-label={volume?.bars.map(bar=>bar.date+': '+bar.volume+' shares').join(', ')||'Session volume unavailable'}>{volume?.bars.map((bar,i)=><span key={bar.date} className={i===volume.bars.length-1?'latest':''} style={{height:Math.max(3,bar.volume/maxVolume*100)+'%'}} title={bar.date+' · '+bar.volume.toLocaleString()+' shares'}/>)}</div>
      </section>
    </main>
    <footer className="landing-footer"><span>Research output, not financial advice.</span><a className="primary" href={research}>Enter Research <ArrowUpRight size={16}/></a></footer>
    <div ref={pointer} className="pointer-ring" aria-hidden="true" hidden/>
  </>;
}
createRoot(document.getElementById('root')!).render(<Landing/>);
