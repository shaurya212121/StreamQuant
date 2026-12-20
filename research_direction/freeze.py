from pathlib import Path
import hashlib
import json
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml_models.direction import check_bars

ROOT = Path(__file__).resolve().parent / 'eight'
SYMS = 'AAPL MSFT GOOGL AMZN NVDA TSLA'.split()
FILE = ROOT / 'research-bars.csv'
OPTIONS = dict(start='2011-12-01',end='2026-12-15',interval='1d',auto_adjust=True,
               actions=False,threads=False,progress=False,multi_level_index=True)


def validate(b):
    check_bars(b, SYMS)
    first = pd.Timestamp(OPTIONS["start"])
    last = pd.Timestamp(OPTIONS["end"]) - pd.Timedelta(days=1)
    if b.index.min() != first or b.index.max() != last:
        raise ValueError("Incomplete research period")
    for symbol in SYMS:
        frame = b.xs(symbol, axis=1, level=1)
        print(symbol, len(frame), first, last, frame.isna().sum().to_dict(), flush=True)


def digest():
    return hashlib.sha256(FILE.read_bytes()).hexdigest()


def load():
    meta = json.loads((ROOT/'manifest.json').read_text())
    if meta['options'] != OPTIONS:
        raise ValueError('Unexpected adjustment or download convention')
    if digest() != meta['sha256']:
        raise ValueError('Checksum mismatch')
    b=pd.read_csv(FILE,header=[0,1],index_col=0,parse_dates=True,float_precision='round_trip')
    validate(b)
    return b


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    if not FILE.exists():
        (ROOT/'cache').mkdir(exist_ok=True)
        (ROOT/'cache'/'.gitignore').write_text('*\n')
        yf.set_tz_cache_location(str(ROOT/'cache'))
        b=yf.download(SYMS,**OPTIONS)
        validate(b)
        b.to_csv(FILE,mode='x')
        meta=dict(source='Yahoo Finance',utc=datetime.now(timezone.utc).isoformat(),
                  python=sys.version,pandas=pd.__version__,numpy=np.__version__,yfinance=yf.__version__,
                  options=OPTIONS,sha256=digest(),rows=len(b),first=str(b.index.min()),last=str(b.index.max()),
                  weekday_absences=pd.bdate_range(b.index.min(),b.index.max()).difference(b.index).astype(str).tolist())
        (ROOT/'manifest.json').write_text(json.dumps(meta,indent=2))
    load()
