"""Complete RTH bars. Store the end time, count and both sides. No extrapolation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ONE,NY,OHLC,PLAN,SEAL,START,digest,read_bars,devbars,schedule,grid,save,read,require
from .ingest import panel

def ohlc_group(rth,groups,expect):
    aggs={k+'_'+col:f for k in ('a','b') for col,f in zip(OHLC,['first','max','min','last'])}
    for v in ['a_volume','b_volume','ticks']:
        if v in rth:aggs[v]='sum'
    g=rth.groupby(groups,sort=True)
    out=g.agg(aggs)
    out['n']=g.b_close.count()
    if np.isscalar(expect):out['expected']=expect
    else:out['expected']=np.asarray(expect,dtype=int)
    require((out.n<=out.expected).all(),'TIMEFRAME_OVERLAP')
    out.loc[out.n<out.expected,list(aggs)]=np.nan
    out.index.name='end'
    return out

def rth_bars(d,sch,k):
    n=((sch.close-sch.open)//ONE).to_numpy(int)
    ix=grid(sch)
    hh=d.reindex(ix)
    if k=='D1':
        return ohlc_group(hh,sch.close.repeat(n).array,n)
    if k=='W1':
        cal=schedule(sch.index[0]-pd.Timedelta(days=7),sch.index[-1]+pd.Timedelta(days=7))
        week=cal.index.to_period('W-FRI')
        end=cal.close.groupby(week).transform('max')
        expected=((cal.close-cal.open)//ONE).groupby(end).sum()
        grp=end.loc[sch.index].repeat(n).array
        q=ohlc_group(hh,grp,expected.loc[pd.unique(grp)])
        return q[q.index<=sch.close.iloc[-1]]
    require(isinstance(k,int) and k>=1,'BAR_INTERVAL')
    pos=np.arange(len(ix))-np.repeat(n.cumsum()-n,n)
    keep=(pos//k+1)*k<=np.repeat(n,n)
    grp=ix[keep]+pd.to_timedelta(k-pos[keep]%k,unit='min')
    return ohlc_group(hh.loc[keep],grp,k)

def timeline(d):
    return schedule(d.index[0],d.index[-1])

def five(d,s):
    z=rth_bars(d,s,5)
    f=panel(z)
    f['day']=s.close.searchsorted(f.index)
    f['last']=f.index.isin(s.close)
    f['slot']=f.groupby('day').cumcount()+1
    f['left']=f.groupby('day').cumcount(ascending=False)
    require(len(f[f['last']])==len(s),'SESSION_ALIGNMENT')
    return f

def run(root,stage):
    if stage=='development':
        d=devbars(root)
    else:
        require(stage=='sealed','PART')
        path=root/'sealed/M1.parquet'
        require(digest(path)==read(root/'audit.json')['split']['sealed']['sha256'],'TEST_INTEGRITY')
        d=read_bars(path)
    s=timeline(d)
    folder=root/stage/'RTH'
    folder.mkdir(exist_ok=False)
    log={}
    m1=d.reindex(grid(s))
    for k,nm in [(1,'M1'),(5,'M5'),(15,'M15'),(30,'M30'),(60,'H1'),(120,'H2'),(240,'H4'),('D1','D1'),('W1','W1')]:
        q=rth_bars(d,s,k)
        ok=q.n==q.expected
        t=q[ok]
        # Independent endpoint reconstruction from the original index. No short final bars.
        start=t.index-pd.to_timedelta(t.expected.to_numpy(),unit='min')
        for side in ['b_','a_']:
            require(np.array_equal(t[side+'close'],m1[side+'close'].reindex(t.index-ONE)),'CLOSE_MISMATCH')
            if k!='W1':
                require(np.array_equal(t[side+'open'],m1[side+'open'].reindex(start)),'OPEN_MISMATCH')
            else:
                first=s.open.groupby(s.index.to_period('W-FRI')).min()
                require(np.array_equal(t[side+'open'],m1[side+'open'].reindex(
                    first.reindex(t.index.tz_localize(None).to_period('W-FRI')).array)),'WEEK_START')
            require((t[side+'high']>=t[[side+'open',side+'close']].max(axis=1)).all() and
                    (t[side+'low']<=t[[side+'open',side+'close']].min(axis=1)).all(),'RANGE')
        path=folder/(nm+'.parquet')
        q.to_parquet(path,compression='zstd')
        log[nm]=dict(grid=len(q),complete=len(t),rejected=int((~ok).sum()),sha256=digest(path))
        print(stage,nm,len(t),len(q),flush=True)
    save(folder/'status.json',log)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('part',choices=['development','sealed'])
    a=parser.parse_args()
    run(a.root,a.part)

