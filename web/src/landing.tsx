import {useEffect,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {ArrowUpRight, Pause, Play, Waves} from 'lucide-react';
import {companies,symbols,type Symbol} from './data';
import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-600.css';
import '@fontsource/inter/latin-700.css';
import '@fontsource/jetbrains-mono/latin-400.css';
import './landing.css';

function OpeningScene(){
  const player=useRef<HTMLVideoElement>(null);
  const [playing,setPlaying]=useState(false);
  const [failed,setFailed]=useState(false);
  useEffect(()=>{
    const video=player.current, preference=matchMedia('(prefers-reduced-motion: reduce)');
    if(!video)return;
    if(!preference.matches)void video.play().catch(()=>{});
    const stop=()=>{if(preference.matches)video.pause();};
    preference.addEventListener('change',stop);
    return ()=>preference.removeEventListener('change',stop);
  },[]);
  return <><div className="opening-scene"><video className="opening-film" ref={player} src="/streamquant-opening.mp4" muted playsInline preload="auto" aria-label="Illustrative market animation" onPlay={()=>setPlaying(true)} onPause={()=>setPlaying(false)} onEnded={()=>setPlaying(false)} onError={()=>setFailed(true)}/></div>
    {!failed&&<button className="motion-button" onClick={()=>{const video=player.current;if(!video)return;if(playing)video.pause();else void video.play().catch(()=>{});}}>{playing?<Pause size={15}/>:<Play size={15}/>} {playing?'Pause intro':'Play intro'}</button>}</>;
}
function Landing(){
  const [ticker,setTicker]=useState<Symbol>('AAPL');
  const research='/research.html?ticker='+ticker;
  return <div className="landing">
    <header className="landing-top"><a href="/" className="wordmark"><Waves/>StreamQuant</a><nav aria-label="Workspaces"><a href={research}>Research</a></nav></header>
    <main><section className="hero" aria-labelledby="title"><OpeningScene/>
      <div className="hero-content"><p className="kicker">Next-session stock predictions · {companies[ticker][0]}</p>
      <div className="hero-actions"><a className="primary" href={research}>View {ticker} prediction <ArrowUpRight size={17}/></a></div></div>
      <p className="scene-label">Illustrative candlestick study</p>
    </section><section className="universe" aria-label="Market overview"><header><h2>Market overview</h2><span>NASDAQ / 6 instruments</span></header>
    <div className="universe-list">{symbols.map(t=><button key={t} aria-pressed={ticker===t} onClick={()=>setTicker(t)}><strong>{t}</strong><small>{companies[t][0]}</small></button>)}</div></section>
    </main></div>;
}
createRoot(document.getElementById('root')!).render(<Landing/>);
