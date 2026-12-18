import {useRef} from 'react';
import type {Intelligence} from '../data';

type Props = {
  ticker:string; intel?:Intelligence; demo:boolean; failed:boolean;
};

export function PredictionFlow({ticker,intel,demo,failed}:Props){
  const dialog=useRef<HTMLDialogElement>(null);
  const model=intel?.ml_trend_layer;
  const direction=model?.prediction==='BULLISH'?'higher':model?.prediction==='BEARISH'?'down or flat':null;
  const confidence=model?.confidence_pct;
  return <section className="forecast" aria-label={ticker+' next-session signal'}>
    <button className="signal-detail-button" onClick={()=>dialog.current?.showModal()}>Signal details ↗</button>
    <dialog ref={dialog} className="signal-dialog" aria-label={ticker+' signal details'}>
      <form method="dialog"><button aria-label="Close signal details">Close</button></form>
      <p className="eyebrow">{demo?'Demo':'Next session'} · {ticker}</p>
      <h2>{direction?`Model leans ${direction}`:'Signal unavailable'}</h2>
      {confidence!=null&&direction&&<p>Model confidence <strong>{confidence.toFixed(2)}%</strong></p>}
      {!!model?.top_drivers?.length&&<ul>{model.top_drivers.map(driver=><li key={driver.feature}>{driver.feature.replaceAll('_',' ')} <strong>{driver.shap_impact>=0?'+':''}{driver.shap_impact.toFixed(4)} SHAP</strong></li>)}</ul>}
      <p>Direction has shown no reliable advantage over always predicting up.</p>
    </dialog>
    <div className="forecast-copy">
    <p className="eyebrow">{demo?'Demo signal':'Experimental direction'}{!demo&&intel?.as_of_date&&<> · Based on {intel.as_of_date} close</>}</p>
    {direction?<h2>{ticker} leans {direction}{confidence!=null&&<> <span className="signal-number">({confidence.toFixed(2)}%)</span></>}.</h2>
      :failed||intel?<h2>{ticker} signal unavailable.</h2>:<div className="skeleton signal-skeleton" role="status" aria-label="Loading signal"/>}
    <p>Model confidence describes this call. Direction has shown no reliable advantage over always predicting up.</p>
    </div>
  </section>;
}
