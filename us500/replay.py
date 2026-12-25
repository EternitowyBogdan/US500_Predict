"""Small independent M1 replay for the structured and tail readouts."""
import numpy as np
import pandas as pd
from .core import ONE,require,devbars,schedule,grid
from .alignment import information
from .extremes import wave,pot
from .history import example_labels
from .walk import Sample

def compact(raw,s):
    # Rebuild M5 directly from the XNYS grid, before choosing yesterday's last bar.
    b=grid(s)
    rows=raw.index.get_indexer(b).reshape(-1,5)
    valid=(rows>=0).all(1)
    def mid(tag,pos):
        x=raw['b_'+tag].to_numpy()[pos.clip(0)]
        y=raw['a_'+tag].to_numpy()[pos.clip(0)]
        return np.where(pos>=0,(x+y)*.5,np.nan)
    oc=mid('open',rows[:,0])
    cl=mid('close',rows[:,-1])
    oc[~valid]=np.nan;cl[~valid]=np.nan
    last=np.cumsum(((s.close-s.open)//(5*ONE)).to_numpy(int))-1
    end=np.r_[-1,last[:-1]]
    ix=end[:,None]+np.arange(-280,1)
    lo=(1e4*np.log(cl[ix.clip(0)]))
    lo[ix<0]=np.nan
    daily=1e4*np.log(cl/oc)
    ret=daily[ix.clip(0)]
    ret[ix<0]=np.nan
    def add(name,z,mask):
        z[~mask]=np.nan
        for j,c in enumerate(z.T):out[name+'_'+str(j)]=c
    out={}
    add('E11',pot(ret[:,-241:-1],.9),np.isfinite(ret).all(1))
    add('S17',wave(np.diff(lo[:,-65:],axis=1)),np.isfinite(lo[:,-129:]).all(1))
    add('pot240q950',pot(ret[:,-241:-1],.95),np.isfinite(ret[:,-241:-1]).all(1))
    # Exactly 186 possible M5 bars, with the most recent block ending at T-60s.
    end=(s.open-ONE).array.as_unit('ns').asi8
    back=186*5
    stamps=end[:,None]-np.arange(back,0,-1).astype('int64')*ONE.value
    ix=pd.DatetimeIndex(stamps.ravel(),tz='UTC')
    positions=raw.index.get_indexer(ix)
    positions[(ix.hour>=15)&(ix.hour<21)]=-1
    cube=positions.reshape(len(s),186,5)
    ok=(cube>=0).all(2)
    recent=mid('close',cube[:,:,-1])
    acc=np.full((len(s),129),np.nan)
    visible=(ok.sum(1)>=129)&ok[:,-1]
    for i in np.flatnonzero(visible):
        acc[i]=recent[i,ok[i]][-129:]
    add('PD19',information(np.diff(np.log(acc),axis=1)),visible)
    return pd.DataFrame(out,index=s.index)

def rebuilt(raw,s):
    return Sample(compact(raw,s),example_labels(raw,s),np.full(len(s),np.nan))

def compare(raw,d):
    s=schedule(d.ix[0],d.ix[-1])
    c=compact(raw,s)
    np.testing.assert_allclose(d.x[c.columns].values,c.values,atol=1.e-7,rtol=1.e-7,equal_nan=True)
    return dict(observed=len(s),columns=len(c.columns),gap=int(c.isna().any(axis=1).sum()),
              max_error=float(np.nanmax(abs(d.x[c.columns].values-c.values))))

if __name__=='__main__':
    import sys
    d=Sample.development(sys.argv[2])
    print(compare(devbars(sys.argv[1]),d))

