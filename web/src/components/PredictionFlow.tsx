import type {CSSProperties} from 'react';
import {Database, GitBranch, ScanLine, Flag} from 'lucide-react';
import type {Intelligence} from '../data';

const stages = [
  {title:'Market data', icon:Database},
  {title:'XGBoost', icon:GitBranch},
  {title:'SHAP', icon:ScanLine},
  {title:'Prediction', icon:Flag},
];

type Props = {
  ticker:string; intel?:Intelligence; demo:boolean; failed:boolean; labels:Record<string,string>;
};

export function PredictionFlow({ticker,intel,demo,failed,labels}:Props){
  const model=intel?.ml_trend_layer;
  const direction=model?.prediction==='BULLISH'?'Up':model?.prediction==='BEARISH'?'Down or flat':null;
  const strongest=model?.top_drivers?.reduce<typeof model.top_drivers[number]|undefined>(
    (best,next)=>!best||Math.abs(next.shap_impact)>Math.abs(best.shap_impact)?next:best,undefined);
  const confidence=model?.confidence_pct;
  const available=[!!intel?.as_of_date,!!direction,!!strongest,!!direction];
  const values=[
    intel?.as_of_date??'Daily bars',
    direction?'Direction classified':'Direction model',
    strongest?(labels[strongest.feature]??strongest.feature):'Feature impacts',
    direction??'Session outlook'
  ];
  return <section className="forecast" aria-label={ticker+' next-session prediction'}>
    <div className="forecast-summary">
      <div><small>{demo?'Illustrative prediction':'Backend prediction'} · {ticker}</small>
      <h2>Next-session outlook</h2>
      <strong className={direction==='Up'?'positive':direction?'negative':''}>{direction??(failed||intel?'Unavailable':'Loading…')}</strong></div>
      {direction&&confidence!=null&&<div className="forecast-confidence"><small>Model confidence</small><b>{confidence.toFixed(2)}%</b></div>}
    </div>
    <p>{strongest?'Largest model driver: '+(labels[strongest.feature]??strongest.feature)+' ('+(strongest.shap_impact>=0?'+':'')+strongest.shap_impact.toFixed(4)+' SHAP).':failed?'The prediction service could not be reached.':intel?'Feature contributions are unavailable.':'Waiting for the prediction response.'}</p>
    <ol key={intel?'ready':'pending'} className={'forecast-path '+(direction?'traced':'')} aria-label="How the outlook was produced">
      {stages.map(({title,icon:Icon},i)=><li key={title} className={available[i]?'complete':''} style={{'--delay':i*550+'ms'} as CSSProperties}>
        <span className="stage-node"><Icon size={18} aria-hidden="true"/></span><b>{title}</b><small>{values[i]}</small>
      </li>)}
    </ol>
  </section>;
}
