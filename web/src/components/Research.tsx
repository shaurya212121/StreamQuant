import {useEffect,useState} from 'react';
import {companies,demo,read,symbols,type Symbol} from '../data';
import './research.css';

type Risk={ticker:Symbol;as_of_date:string;expected_abs_move_pct:number;spike_probability:number};
type Entry={day:string;move:number;probability:number;threshold:number;outcome:string|null;actual:number|null;spike:boolean|null};
type Props={ticker:Symbol;sample:boolean};
const pct=(v:number)=>v.toFixed(2)+'%';
const chance=(v:number)=>(100*v).toFixed(1)+'%';
const fields=['expected_abs_move_pct','spike_probability'] as const;

function example(ticker:Symbol):Risk {
  const i=symbols.indexOf(ticker);
  return {ticker,as_of_date:demo(ticker).bars.at(-1)!.date,
    expected_abs_move_pct:[1.8,1.56,3.2,1.92,2.34,4.1][i],
    spike_probability:[.12,.165,.28,.11,.19,.35][i]};
}

export function Compare({ticker,sample}:Props){
  const [risks,setRisks]=useState<Risk[]>();
  const [rank,setRank]=useState<typeof fields[number]>(fields[0]);
  const [selected,setSelected]=useState<Symbol[]>(symbols);
  useEffect(()=>{
    if(sample){setRisks(symbols.map(example));return}
    const c=new AbortController();
    Promise.allSettled(symbols.map(s=>read<Risk>('/api/stocks/'+s+'/risk',c.signal)))
      .then(results=>{if(!c.signal.aborted)setRisks(results.flatMap((r,i)=>
        r.status==='fulfilled' && r.value.ticker===symbols[i] ? [r.value]:[]))});
    return ()=>c.abort();
  },[sample]);
  const day=risks?.map(r=>r.as_of_date).sort().at(-1);
  const rows=risks?.filter(r=>r.as_of_date===day && selected.includes(r.ticker)).sort((a,b)=>b[rank]-a[rank]);
  const peak=(field:typeof fields[number])=>Math.max(.001,...(rows??[]).map(r=>r[field]));
  return <section className="lab">
    <div className="lab-head"><div><small>{sample?'DEMO · ILLUSTRATIVE':'NEXT SESSION'} {day && ' / AFTER '+day}</small>
    <h2>Compare stocks</h2></div>
    <select aria-label="Sort comparison" value={rank} onChange={e=>setRank(e.target.value as typeof rank)}>
      <option value={fields[0]}>Largest move first</option><option value={fields[1]}>Highest spike chance first</option>
    </select></div>
    <div className="choices">{symbols.map(s=><button key={s} aria-pressed={selected.includes(s)}
      disabled={selected.length===2 && selected.includes(s)}
      onClick={()=>setSelected(selected.includes(s)?selected.filter(x=>x!==s):[...selected,s])}>{s}</button>)}</div>
    {!rows?<p role="status">Fetching forecasts…</p>:<>
    {rows.length<selected.length && <p className="warning">No matching forecast for {selected.filter(s=>!rows.some(r=>r.ticker===s)).join(', ')}.</p>}
    {!!rows.length && <><div className="rank labels"><span>Stock</span><span>Expected move</span><span>Volume spike chance</span></div>
    {rows.map(r=><div key={r.ticker} className={'rank '+(ticker===r.ticker?'active':'')}>
      <div><strong>{r.ticker}</strong><small>{companies[r.ticker][0]}</small></div>
      {fields.map(f=><div key={f}><b>{f===fields[0]?pct(r[f]):chance(r[f])}</b><div className="track"><i style={{width:100*r[f]/peak(f)+'%'}}/></div></div>)}
    </div>)}
    <p>Move size can be up or down. Each column scales to its highest visible value. Select at least two stocks.</p></>}</>}
  </section>
}

function examples(ticker:Symbol):Entry[]{
  const bars=demo(ticker).bars.slice(-11);
  const risk=example(ticker);
  return bars.map((bar,i)=>{
    const next=bars[i+1], threshold=61000000;
    return {day:bar.date,outcome:next?.date??null,actual:next?Math.abs(next.close/bar.close-1)*100:null,
      spike:next?next.volume>threshold:null,threshold,move:risk.expected_abs_move_pct*(1+.35*Math.sin(i*2)),
      probability:risk.spike_probability*(1+.6*Math.cos(i*3))};
  }).reverse();
}

export function Ledger({ticker,sample}:Props){
  const [archive,showArchive]=useState(!sample);
  return <>
    {!sample && <div className="choices history-mode">
      <button aria-pressed={archive} onClick={()=>showArchive(true)}>Historical walk-forward</button>
      <button aria-pressed={!archive} onClick={()=>showArchive(false)}>Forward tracking</button>
    </div>}
    <Results key={String(archive)+ticker} ticker={ticker} sample={sample} archive={archive}/>
  </>;
}

function Results({ticker,sample,archive}:Props & {archive:boolean}){
  const [year,filter]=useState('');
  const [page,jump]=useState(0);
  const [entries,set]=useState<Entry[]|null>();
  useEffect(()=>{
    if(sample){set(examples(ticker));return}
    const c=new AbortController();
    read<Entry[]>(archive?'/walk-forward/'+ticker+'.json':'/api/stocks/'+ticker+'/forecast-history',c.signal)
      .then(rows=>{if(!c.signal.aborted)set(rows)}).catch(()=>{if(!c.signal.aborted)set(null)});
    return ()=>c.abort();
  },[ticker,sample,archive]);
  const years=Array.from(new Set(entries?.map(r=>r.day.slice(0,4))));
  const filtered=entries?.filter(r=>r.day.startsWith(year))??[];
  const visible=filtered.slice(page*12,page*12+12);
  const done=filtered.filter(r=>r.actual!=null);
  const max=Math.max(.01,...visible.flatMap(r=>[r.move,r.actual??0]));
  return <section className="lab">
    <div className="lab-head"><div><small>{sample?'DEMO · SIMULATED EXAMPLES':archive?'HISTORICAL TEST · ANNUAL REFIT':'SAVED FORECASTS'} / {ticker}</small><h2>Forecast vs actual</h2></div>
    {archive && <select aria-label="Forecast year" value={year} onChange={e=>{filter(e.target.value);jump(0)}}>
      <option value="">All years</option>{years.map(y=><option key={y}>{y}</option>)}</select>}</div>
    {archive && <p>Each year, the models learned only from earlier outcomes. These reconstructed forecasts use archived prices and were never issued live.</p>}
    {!!done.length && <div className="scores"><div>Completed <b>{done.length.toLocaleString('en-US')}</b></div>
      <div>Mean absolute error <b>{(done.reduce((n,r)=>n+Math.abs(r.move-r.actual!),0)/done.length).toFixed(2)} pp</b></div>
      <div>Volume Brier score <b>{(done.reduce((n,r)=>n+(r.probability-Number(r.spike))**2,0)/done.length).toFixed(5)}</b></div></div>}
    {entries===undefined?<p role="status">Reading forecasts…</p>:entries===null?<p className="warning">{archive?'Historical archive unavailable.':'Forecast history unavailable. Check the API connection.'}</p>:
    !entries.length?<><h3>No saved forecasts for {ticker} yet</h3><p>After the daily run saves a forecast, the next recorded close supplies the outcome. Earlier prices alone cannot tell us what the model forecast at the time.</p></>:<>
    <p><span className="key">■ Forecast</span>　<span className="key actual">■ Actual</span>　Absolute price movement</p>
    <div className="ledger labels"><span>Forecast date</span><span>Move size</span><span>Spike chance</span><span>Spike?</span></div>
    {visible.map(r=><div className="ledger" key={r.day}>
      <div>{r.day}<small>{r.outcome?'→ '+r.outcome:'Pending'}</small></div>
      <div>{[r.move,r.actual].map((v,i)=>v!=null && <div className={'pair '+(i?'actual':'')} key={i}><span>{pct(v)}</span><i style={{width:80*v/max+'%'}}/></div>)}</div>
      <div>{chance(r.probability)}<small>Above {(r.threshold/1e6).toFixed(1)}M</small></div>
      <div>{r.spike===null?'—':r.spike?'Yes':'No'}</div>
    </div>)}
    {filtered.length>12 && <div className="pager">
      <button disabled={!page} onClick={()=>jump(page-1)}>← Newer</button>
      <span>{page+1} / {Math.ceil(filtered.length/12)}</span>
      <button disabled={(page+1)*12>=filtered.length} onClick={()=>jump(page+1)}>Older →</button>
    </div>}
    <p>Each forecast is compared with the next recorded close. Missing sessions may extend the interval. Error is measured in percentage points. A spike means volume exceeded the share threshold shown. Lower Brier scores mean smaller probability errors.</p></>}
  </section>
}
