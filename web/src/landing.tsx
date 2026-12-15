import {useEffect,useRef} from 'react';
import {createRoot} from 'react-dom/client';
import '@fontsource/inter/latin-400.css';
import '@fontsource/newsreader/latin-400.css';
import './landing.css';

const intro='/streamquant-opening.mp4';
const research='/research.html?ticker=AAPL';

function Landing(){
  const backdrop=useRef<HTMLVideoElement>(null);
  const dialog=useRef<HTMLDialogElement>(null);
  const player=useRef<HTMLVideoElement>(null);
  useEffect(()=>{
    const video=backdrop.current;
    const preference=matchMedia("(prefers-reduced-motion: reduce)");
    const sync=()=>{if(preference.matches)video?.pause();else if(video?.paused)void video.play().catch(()=>{});};
    sync();
    preference.addEventListener("change",sync);
    const enter=(event:KeyboardEvent)=>{
      if(event.key==='Enter'&&event.target===document.body&&!dialog.current?.open)location.assign(research);
    };
    window.addEventListener('keydown',enter);
    return ()=>{window.removeEventListener('keydown',enter);preference.removeEventListener('change',sync);};
  },[]);
  function expand(){
    dialog.current?.showModal();
    if(!matchMedia('(prefers-reduced-motion: reduce)').matches)void player.current?.play().catch(()=>{});
  }
  return <main className="start">
    <button className="start-film" aria-label="Expand intro" onClick={expand}>
      <video ref={backdrop} src={intro} muted playsInline preload="auto" aria-hidden="true"/>
      <span>Expand intro ↗</span>
    </button>
    <div className="start-copy">
      <h1>StreamQuant</h1>
      <p>Next-session stock signals</p>
      <div className="start-entry"><span className="entry-trail" aria-hidden="true"/><a href={research}>Enter Research <kbd aria-hidden="true">↵</kbd></a></div>
    </div>
    <dialog ref={dialog} aria-label="StreamQuant intro" onClose={()=>player.current?.pause()}>
      <form method="dialog"><button>Close</button></form>
      <video ref={player} src={intro} muted playsInline preload="auto" aria-label="Illustrative market animation"/>
      <a href={research}>Enter Research <kbd aria-hidden="true">↵</kbd></a>
    </dialog>
  </main>;
}
createRoot(document.getElementById('root')!).render(<Landing/>);
