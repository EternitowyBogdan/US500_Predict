"""Shared file, calendar and provenance utilities. No downloads or order interfaces."""
from __future__ import annotations
from pathlib import Path
import hashlib, json, os, sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import exchange_calendars as xc

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT/'profiles/protocol.json').read_text(encoding='utf-8'))
NY = PLAN['clock']
SEED = PLAN['seed']
OHLC = ('open','high','low','close')
START = pd.Timestamp(PLAN['first_day'],tz='UTC')
SEAL = pd.Timestamp(PLAN['holdout_start'],tz='UTC')
STOP = pd.Timestamp(PLAN['last_day'],tz='UTC')+pd.Timedelta(days=1)
ONE = pd.Timedelta(minutes=1)
def require(cond,tag):
    if not cond:
        raise ValueError(tag)

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def code_hashes():
    files = [p for p in (ROOT/'us500').rglob('*') if p.suffix in ('.py','.json')]
    files += list((ROOT/'profiles').glob('*.json'))
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}

def native(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,(datetime,Path,pd.Timestamp,pd.Timedelta)):return str(x)
    raise TypeError(type(x))

def save(path,data,replace=False):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    if not replace and path.exists():raise FileExistsError(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=native,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def schedule(a,b):
    start=pd.Timestamp(str(a)[:10])
    stop=pd.Timestamp(str(b)[:10])
    cal=xc.get_calendar('XNYS',start=start-pd.Timedelta(days=35),end=stop+pd.Timedelta(days=35))
    s=cal.schedule.loc[start:stop,['open','close']].copy()
    s.index.name='date'
    return s

def grid(s,minutes=1):
    """UTC interval starts. Every candle lies fully inside its own XNYS session."""
    size=((s.close-s.open)//(minutes*ONE)).to_numpy(int)
    start=s.open.to_numpy('datetime64[ns]').view('int64')
    offset=np.arange(size.sum())-np.repeat(size.cumsum()-size,size)
    return pd.DatetimeIndex(np.repeat(start,size)+offset*minutes*60_000_000_000,tz='UTC',name='ts')

def read_bars(path):
    d=pd.read_parquet(path)
    require(d.index.is_monotonic_increasing and d.index.is_unique and
            str(d.index.tz)=='UTC' and d.index.equals(d.index.floor('min')),'BAR_CLOCK')
    return d

def devbars(root):
    root=Path(root)
    m=read(root/'audit.json')
    path=root/'development/M1.parquet'
    require(digest(path)==m['split']['development']['sha256'],'DEV_INTEGRITY')
    d=read_bars(path)
    require(d.index.max()<SEAL,'HOLDOUT_CONTAMINATION')
    return d

