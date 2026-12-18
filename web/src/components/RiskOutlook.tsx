import {useEffect, useState} from 'react';
import {read} from '../data';

type Risk = {
  ticker: string;
  as_of_date: string;
  expected_abs_move_pct: number;
  spike_probability: number;
  volume_threshold: number;
  drivers: {feature: string; impact: number}[];
};

function driverLabel(feature: string) {
  const names: Record<string,string> = {
    peer:'Average move of five peers', range:'Intraday range', recent:'Recent spike frequency',
    vol_z:'Volume vs. 20-day average', ewma:'Weighted absolute move'
  };
  const match = /^(move|volume|return)(\d+)$/.exec(feature);
  if (!match) return names[feature] ?? feature;
  const label = {move:'absolute move', volume:'relative volume', return:'return'}[match[1]];
  return match[2]+'-day '+label;
}

export function RiskOutlook({ticker, day}:{ticker:string; day?:string}) {
  const [risk, setRisk] = useState<Risk | null>();
  useEffect(() => {
    const controller = new AbortController();
    read<Risk>('/api/stocks/'+ticker+'/risk', controller.signal)
      .then(result => { if (!controller.signal.aborted) setRisk(result); })
      .catch(() => { if (!controller.signal.aborted) setRisk(null); });
    return () => controller.abort();
  }, [ticker]);

  if (risk === undefined) return <div className="skeleton signal-skeleton" role="status" aria-label="Loading risk forecasts"/>;
  if (!risk || risk.ticker !== ticker || (day && risk.as_of_date !== day))
    return <p className="warning">Risk forecasts unavailable for this close.</p>;
  const stale = Date.now() - Date.parse(risk.as_of_date) > 3 * 86400000;
  const drivers = risk.drivers.slice(0,3);
  return <section className="risk" aria-label="Next-session risk forecasts">
    <p className="eyebrow">Session after {risk.as_of_date} {stale && <span className="warning"> · Older close</span>}</p>
    <div className="risk-grid">
      <div><h2>Expected move</h2>
        <strong>{risk.expected_abs_move_pct.toFixed(2)}%</strong>
        <small>Average move in either direction · Ridge</small>
      </div>
      <div><h2>Volume spike chance</h2>
        <strong>{(risk.spike_probability*100).toFixed(1)}%</strong>
        <small>Above {(risk.volume_threshold/1e6).toFixed(2)}M shares · XGBoost</small>
      </div>
    </div>
    <details>
      <summary>What drives the volume forecast?</summary>
      <p>A spike exceeds the 20-session average by two standard deviations. Positive SHAP values raise the estimated chance, negative values lower it. Units are log-odds.</p>
      {drivers.map(d => <div className="risk-driver" key={d.feature}>
        <span>{driverLabel(d.feature)}</span>
        <i style={{width:100*Math.abs(d.impact)/Math.max(.0001,Math.abs(drivers[0].impact))+'%'}}/>
        <b>{d.impact>0?'+':''}{d.impact.toFixed(3)}</b>
      </div>)}
    </details>
  </section>;
}
