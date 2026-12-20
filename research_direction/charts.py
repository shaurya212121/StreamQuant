"""Draw probability ranges from the saved outputs without refitting."""
import json
import pandas as pd
from research_direction.freeze import ROOT

folds = pd.read_csv(ROOT/'annual_folds.csv')
saved = json.loads((ROOT/'reconstruction.json').read_text())
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="630" style="background:#fafbfd;font:15px Segoe UI,sans-serif;fill:#193249">',
       '<text x="32" y="37" font-size="23" font-weight="bold">When did the model predict DOWN?</text>',
       '<text x="32" y="65">Range of UP probabilities by fold. Orange means every call was UP. Dots show the mean.</text>']


def x(p):
    return 165 + 1400*(p-.35)


for i in range(4,8):
    pos = x(i/10)
    svg.append(f'<path d="M{pos} 98V586" stroke="{"#334155" if i==5 else "#d2dbe3"}" stroke-dasharray="4 3"/><text x="{pos-15}" y="93">{10*i}%</text>')
for i,s in enumerate(['GOOGL','MSFT']):
    y = 120+i*247
    svg.append(f'<text x="32" y="{y}" font-weight="bold">{s}</text><text x="680" y="{y}">Trees</text><text x="760" y="{y}">DOWN calls</text>')
    subset=folds[(folds.model=='corrected')&(folds.ticker==s)]
    rows=[(str(r.year),r.p0,r.p100,r.mean,r.rounds,r.pred_down) for r in subset.itertuples()]
    a=next(r for r in saved if r['ticker']==s)
    rows.append(('Legacy replay',a['min_p'],a['max_p'],None,a['selected'],a['downs']))
    for name,lo,hi,mean,n,k in rows:
        y+=30
        color='#be550d' if k==0 else '#007774'
        svg.append(f'<text x="32" y="{y}">{name}</text><path d="M{x(lo)} {y-5}H{x(hi)}" stroke="{color}" stroke-width="7" stroke-linecap="round"/><text x="690" y="{y}">{int(n)}</text><text x="790" y="{y}">{int(k)}</text>')
        if mean is not None:
            svg.append(f'<circle cx="{x(mean)}" cy="{y-5}" r="4" fill="#193249"/>')
svg.append('<text x="32" y="611">Annual rows use corrected training. Legacy replay uses the saved 362 dates and fresh adjusted prices.</text></svg>')
(ROOT/'probabilities.svg').write_text(''.join(svg),encoding='utf8')
