"""One row per scheduled day, labels and intraday entry points kept out of features."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .core import NY,SEAL,ONE,PLAN,grid,schedule,require,devbars,read_bars,digest,read,save
from .ingest import panel

def example_labels(d,s):
    out=pd.DataFrame(index=s.index)
    out['open_ts']=s.open
    out['end_ts']=s.close
    out['issue']=s.open-pd.Timedelta(milliseconds=1)
    out['cutoff']=s.open-ONE
    out['ord']=np.arange(len(s))
    for k,i,j in [('o',s.open,'open'),('c',s.close-ONE,'close'),
                  ('pre',s.open-2*ONE,'close'),('delay',s.open+ONE,'open'),
                  ('exit1',s.close-ONE,'open')]:
        for side in ('b','a'):
            out[side+k]=d[side+'_'+j].reindex(i).to_numpy()
        out[k]=(out['a'+k]+out['b'+k])/2
    # Use integer precision of 1e-6 index point when classifying ties.
    diff=(out.c-out.o).round(6)
    out['y']=np.sign(diff)
    out['eligible']=out.y.notna()
    out['bps']=1e4*np.log(out.c/out.o)
    out['session_len']=((s.close-s.open)//ONE).astype(int)
    return out

def rth_daily(d,s):
    ix=grid(s)
    src=d.reindex(ix)
    m=panel(src)
    n=((s.close-s.open)//ONE).to_numpy(int)
    day=np.repeat(s.index,n)
    out=pd.DataFrame(index=s.index)
    out['open']=m.open.reindex(s.open).to_numpy()
    out['close']=m.close.reindex(s.close-ONE).to_numpy()
    out['high']=m.high.groupby(day).max()
    out['low']=m.low.groupby(day).min()
    out['obs']=m.close.notna().groupby(day).sum()
    out['fraction']=out.obs/n
    lr=1e4*np.log(m.close/m.close.shift())
    first=m.index.isin(s.open)
    lr.loc[first]=1e4*np.log(m.close[first]/m.open[first])
    out['rv']=(lr.pow(2).groupby(day).sum(min_count=1))**.5
    out['rvup']=(lr.clip(lower=0).pow(2).groupby(day).sum(min_count=1))**.5
    out['rvdown']=(lr.clip(upper=0).pow(2).groupby(day).sum(min_count=1))**.5
    out['skew']=lr.groupby(day).skew()
    out['largest']=lr.abs().groupby(day).max()
    out['imb']=(np.sign(lr)).groupby(day).mean()
    out['tv']=lr.abs().groupby(day).sum(min_count=1)
    out['bp']=(lr.abs()*lr.abs().shift().mask(first)).groupby(day).sum(min_count=1)*np.pi/2
    out['jump']=(out.rv**2-out.bp).clip(lower=0)/(1+out.rv**2)
    sp=src.a_close-src.b_close
    out['spread']=sp.groupby(day).mean()
    out['maxspread']=sp.groupby(day).max()
    out['endspread']=sp.reindex(s.close-ONE).to_numpy()
    # Endpoint features require the precise end of each earlier interval.
    for k in (1,5,15,30,60,120,180):
        pre=m.open.reindex(s.close-k*ONE).to_numpy()
        post=m.close.reindex(s.open+(k-1)*ONE).to_numpy()
        out['last'+str(k)]=1e4*np.log(out.close/pre)
        out['first'+str(k)]=1e4*np.log(post/out.open)
    out['h4']=1e4*np.log(m.close.reindex(s.open+239*ONE).to_numpy()/out.open)
    out.loc[n<240,'h4']=np.nan
    return out

def calendar_features(s):
    # Future scheduled dates come from the exchange calendar, never from price availability.
    cal=schedule(s.index[0]-pd.Timedelta(days=50),s.index[-1]+pd.Timedelta(days=50))
    row=pd.Series(np.arange(len(cal)),index=cal.index)
    z=pd.DataFrame(index=cal.index)
    i=cal.index
    z['dow']=i.weekday
    z['week_month']=(i.day-1)//7
    z['month']=i.month
    z['quarter']=i.quarter
    z['short']=((cal.close-cal.open)<390*ONE).astype(int)
    z['month_first']=row.groupby(i.to_period('M')).cumcount()
    z['month_left']=row.groupby(i.to_period('M')).cumcount(ascending=False)
    z['quarter_left']=row.groupby(i.to_period('Q')).cumcount(ascending=False)
    z['tom']=((z.month_first<3)|(z.month_left==0)).astype(int)
    z['preholiday']=(i.to_series().shift(-1)-i.to_series()).dt.days
    z['since_break']=(i.to_series()-i.to_series().shift()).dt.days
    z['expiry_proxy']=((i.weekday==4)&(i.day>=15)&(i.day<=21)).astype(int)
    for k,t in [('dow',5),('month',12)]:
        z[k+'_cos']=np.cos(2*np.pi*z[k]/t)
        z[k+'_sin']=np.sin(2*np.pi*z[k]/t)
    return z.reindex(s.index).add_prefix('cal_')

def materialize(data,folder,mode='legacy'):
    from .legacy import rth_legacy,overnight_legacy
    d=devbars(data)
    s=schedule(d.index.min(),d.index.max())
    folder.mkdir(exist_ok=True,parents=True)
    if mode=='legacy':
        result,terminal=rth_legacy(d,s)
        z=overnight_legacy(d,s)
        q=pd.concat([result,z],axis=1)
        q.to_parquet(folder/'legacy.parquet')
        terminal.to_frame('terminal').to_parquet(folder/'terminal.parquet')
        print('legacy',q.shape,'groups',len(set(k.split('_')[0] for k in q)),flush=True)
    else:
        L=example_labels(d,s)
        L.to_parquet(folder/'labels.parquet')
        daily=rth_daily(d,s)
        daily.to_parquet(folder/'daily.parquet')
        print('eligible',int(L.eligible.sum()),'of',len(L))
if __name__=='__main__':
    import sys
    materialize(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

