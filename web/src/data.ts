export const companies = {
  AAPL: ['Apple Inc.', 'Technology', 259.42],
  MSFT: ['Microsoft Corp.', 'Technology', 435.62],
  NVDA: ['NVIDIA Corp.', 'Semiconductors', 183.14],
  GOOGL: ['Alphabet Inc.', 'Communication services', 269.86],
  AMZN: ['Amazon.com Inc.', 'Consumer discretionary', 227.48],
  TSLA: ['Tesla Inc.', 'Consumer discretionary', 412.52],
} as const;
export type Symbol = keyof typeof companies;
export const symbols = Object.keys(companies) as Symbol[];
export type Bar = {date:string;close:number;volume:number;open?:number;high?:number;low?:number};
export type Overview = {ticker:string;latest_price?:number;pct_change?:number|null;as_of_date?:string;confluence_signal?:string};
export type Intelligence = {
  as_of_date:string; latest_close:number; status:string;
  confluence_decision:{signal:string;summary:string};
  ml_trend_layer:{prediction:string;confidence_pct:number|null;top_drivers:{feature:string;current_value:number;shap_impact:number}[];missing_features?:string[]};
  statistical_anomaly_layer:{volume_z_score:number|null;is_anomaly:boolean|null};
  nlp_sentiment_layer:{status:string;method:string;sentiment_score:number;headline_count:number;is_stale:boolean};
};
export type Backtest = {metrics:Record<string,number|string>;equity_curve:{date:string;strategy_equity:number;buyhold_equity:number}[]};
export const API_BASE = (import.meta.env.VITE_API_BASE ?? '').trim().replace(/\/+$/, '');
export const HAS_API_CONFIG = Boolean(API_BASE) || import.meta.env.DEV;
export const healthUrl = API_BASE ? `${API_BASE}/` : (import.meta.env.DEV ? '/backend-health' : '');
export const docsUrl = API_BASE ? `${API_BASE}/docs` : (import.meta.env.DEV ? '/backend-docs' : '');
export function resolveUrl(path: string): string {
  if (!API_BASE) return path;
  if (path === '/backend-health') return `${API_BASE}/`;
  if (path === '/backend-docs') return `${API_BASE}/docs`;
  if (path.startsWith('/api/')) return `${API_BASE}${path}`;
  return path;
}
export async function read<T>(path:string, signal:AbortSignal):Promise<T> {
  const response=await fetch(resolveUrl(path),{signal});
  if(!response.ok) throw new Error('Request failed ('+response.status+')');
  return response.json() as Promise<T>;
}
export function demo(symbol:Symbol) {
  const index=symbols.indexOf(symbol), price=companies[symbol][2];
  const bars:Bar[]=[];
  for(let i=0;i<176;i++){
    const day=new Date(Date.UTC(2026,2,1+i));
    if(day.getUTCDay()===0||day.getUTCDay()===6) continue;
    const wave=Math.sin(i*.115)*5+Math.cos(i*.27)*2+Math.sin(i*1.7)*1.8+Math.cos(i*2.9)*.8;
    bars.push({date:day.toISOString().slice(0,10),close:price*(.76+i/720+wave/100+Math.sin(index+i*.05)*.015),volume:18000000+((i*81231*(i+23))%53000000)});
  }
  const scale=price/bars.at(-1)!.close;
  bars.forEach(bar=>bar.close*=scale);
  bars[bars.length-2].close=price/(1.0124-index*.0043);
  bars.forEach((bar,i)=>{
    bar.open=(bars[i-1]?.close??bar.close)*(1+Math.sin(i*2.1)*.006);
    bar.high=Math.max(bar.open,bar.close)*(1.003+Math.abs(Math.sin(i))*.011);
    bar.low=Math.min(bar.open,bar.close)*(.997-Math.abs(Math.cos(i))*.009);
  });
  const intel:Intelligence={
    as_of_date:bars.at(-1)!.date,latest_close:price,status:'OK',
    confluence_decision:{signal:index===5?'NEUTRAL / HOLD':'CAUTIOUS BUY',summary:'Positive trend and supportive news sentiment point in the same direction. Recent volume is within its typical range.'},
    ml_trend_layer:{prediction:index===5?'BEARISH':'BULLISH',confidence_pct:72.4-index*2.1,top_drivers:[{feature:'sma_ratio',current_value:.043,shap_impact:.31},{feature:'macd',current_value:2.14,shap_impact:.19},{feature:'rsi',current_value:64.2,shap_impact:-.12}]},
    statistical_anomaly_layer:{volume_z_score:.84,is_anomaly:false},
    nlp_sentiment_layer:{status:'AVAILABLE',method:'finbert',sentiment_score:.32,headline_count:8,is_stale:false},
  };
  return {bars,intel};
}
