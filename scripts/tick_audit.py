"""Independent check of US500 opening and closing minutes against raw ordered tick data."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from us500.core import read,save,digest,require,now,ONE,schedule

def audit(lab,source,dest):
    rec=read(lab/'data/audit.json')
    target=pd.read_parquet(lab/'test/stage/labels.parquet')
    s=schedule(target.index[0],target.index[-1])
    require(target.index.equals(s.index),'CALENDAR')
    frames=[]
    for month,m in rec['inputs'].items():
        sub=s.loc[s.index.strftime('%Y-%m')==month]
        if sub.empty:continue
        dates=pd.DatetimeIndex(sub.open).append(pd.DatetimeIndex(sub.close-ONE))
        q=dates.asi8//ONE.value
        selected=[]
        for filename,sha in sorted(m['inputs'].items()):
            p=source/filename
            require(p.parent==source and digest(p)==sha,'TICK_SOURCE')
            x=pd.read_parquet(p,columns=['timestamp','bid_price','ask_price'])
            t=pd.DatetimeIndex(pd.to_datetime(x.timestamp,utc=True)).as_unit('ns')
            require(t.is_monotonic_increasing,'TICK_ORDER')
            ms=t.asi8//1000000
            idx=ms//60000
            # Search actual tick timestamps directly. Never re-use resampled OHLC data.
            for e in ('open','close'):
                keys=q[:len(sub)] if e=='open' else q[len(sub):]
                first=np.searchsorted(idx,keys,side='left')
                last=np.searchsorted(idx,keys,side='right')-1
                valid=first<=last
                ids=(first if e=='open' else last)[valid]
                values=pd.DataFrame({'time':ms[ids],'kind':e,'bid':x.bid_price.values[ids],
                    'ask':x.ask_price.values[ids]},index=sub.index[valid])
                selected.append(values)
        obs=pd.concat(selected)
        z=pd.DataFrame(index=sub.index)
        for tag,i,how,ref in [('open','o','first',sub.open),('close','c','last',sub.close)]:
            p=obs.loc[obs.kind==tag].sort_values('time',kind='stable')
            p=p.loc[~p.index.duplicated(keep=how)].reindex(sub.index)
            for k,side in [('a','ask'),('b','bid')]:
                np.testing.assert_allclose(p[side].values,target.loc[sub.index,k+i].values,equal_nan=True,rtol=0,atol=1.e-9)
            z[i]=(p.bid+p.ask)*.5
            z[i+'_ms']=(p.time-ref.array.as_unit('ns').asi8//1000000).abs()
        sign=np.sign((z.c-z.o).round(6))
        np.testing.assert_equal(target.loc[sub.index,'y'].values,sign.values)
        frames.append(z[['o_ms','c_ms']])
    marks=pd.concat(frames)
    require(marks.index.equals(s.index),'MISSED_MONTH')
    dest.mkdir(exist_ok=False,parents=True)
    marks.to_csv(dest/'tick_timing_ms.csv')
    data=dict(utc=now(),n=len(marks),eligible=int(marks.notna().all(axis=1).sum()),mismatches=0,
        offsets_ms=marks.describe(percentiles=[.50,.95,.99]).to_dict(),
        test_offsets_ms=marks.loc['2026':].describe(percentiles=[.50,.95,.99]).to_dict(),
        timing=digest(dest/'tick_timing_ms.csv'))
    save(dest/'receipt.json',data)
    print('TICK CHECK',data['n'],data['eligible'],data['mismatches'],data['test_offsets_ms'])
if __name__=='__main__':audit(*map(Path,sys.argv[1:4]))
