"""Original state definitions, using US500 RTH bars. Forecast is issued the next session.
A3 tolerates missing earlier closes (at least 90% returns). No substitution of prices.
"""
import numpy as np
import pandas as pd
from .core import require, read, ROOT, OHLC
from .bars import five
from .reps import dynamics, spectra, guidance, ecology

def features(f):
    p=f.close
    r=np.log(p).diff()
    vol=r.rolling(20).std().clip(lower=1e-7)
    vlong=r.rolling(260).std().clip(lower=1e-7)
    ema=lambda n:p.ewm(span=n,min_periods=n,adjust=False).mean()
    trend=(ema(50)>ema(200)).astype(int)
    # A missing M5 invalidates the rolling block. EMA resumes from past observations only.
    brk=(p>f.high.shift().rolling(20).max()).astype(int)-(p<f.low.shift().rolling(20).min()).astype(int)
    first=f.groupby('day').open.transform(lambda t:t.iloc[0])
    ret=p/f.open-1
    shock=(ret-ret.shift().rolling(260).mean())/ret.shift().rolling(260).std().clip(lower=1e-7)
    recoil=((ret>0)&(p>=(p.shift()+f.open.shift())/2)&(f.slot>1)).astype(int)
    panic=np.select([shock.shift() < -2,shock.shift()<0],[2,1],default=0)
    # These are strictly previous session closes and standard deviations.
    daily=p[f['last']].reset_index(drop=True)
    offsets=f.day.to_numpy()-1
    def lag(s):return pd.Series(s.reindex(offsets).to_numpy(),index=p.index)
    prior=lag(daily)
    strength=[]
    for n in (20,60,120):
        sigma=lag(np.log(daily).diff().rolling(n,min_periods=max(10,int(.9*n))).std())
        strength.append(np.log(p/lag(daily.shift(n-1)))/(sigma*np.sqrt(n)))
    rs=sum(strength)/3
    z=np.log(p).diff(20)/(vol*np.sqrt(20))
    regime=np.select([vlong.isna()|z.isna(),vol>1.75*vlong,z>=.75,z<=-.75],[-1,3,1,2],default=0)
    tr=pd.concat([f.high-f.low,(f.high-p.shift()).abs(),(f.low-p.shift()).abs()],axis=1).max(axis=1,skipna=False)
    atr=tr.rolling(14).mean()/p
    width=4*p.rolling(20).std(ddof=0)/p.rolling(20).mean()
    squeeze=(width<width.shift().rolling(260).quantile(.15))&(atr<atr.shift().rolling(260).quantile(.15))
    up=p.diff().clip(lower=0).rolling(14).mean()
    down=(-p.diff().clip(upper=0)).rolling(14).mean()
    rsi=(up/(up+down)).mask((up+down)==0,.5)
    keys=pd.DataFrame(dict(A1=3*trend+brk+1,
        A2=panic*4+2*recoil+(vol>vlong).astype(int),
        A3=np.digitize(rs,[-1.,-.25,.25,1.]),A4=regime,
        A5=6*(squeeze.shift(1,fill_value=False)&(f.slot>1)).astype(int)+3*(width>width.shift()).astype(int)+brk+1))
    # No dependency on future sessions, including on early-close days.
    x=pd.DataFrame(dict(open_return=p/first-1,mom1=r,mom4=np.log(p).diff(4),mom26=np.log(p).diff(26),
        strength=rs,rsi=rsi,atr=atr,vol=vol,relvol=vol/vlong,skew=r.rolling(26).skew(),
        gap=first/prior-1,elapsed=f.slot/78,left=f.left/78)).reset_index(drop=True)
    ready=np.isfinite(x).all(axis=1)&p.rolling(281).count().reset_index(drop=True).eq(281)
    return keys.reset_index(drop=True),x,ready


def catalogue():
    return {m['id']:m for group in ('ecology','guidance','spectra','dynamics')
            for m in read(ROOT/'us500/reps'/(group+'.json'))}

def rth_legacy(d,s):
    return rth_readouts(five(d,s),s)

def rth_readouts(f,s):
    loc=np.flatnonzero(f['last'])
    keys,logit,_=features(f)
    states=keys.iloc[loc].set_axis(s.index)
    states.loc[~np.isfinite(logit.vol.iloc[loc].to_numpy()),:]=np.nan
    states.loc[~np.isfinite(logit.strength.iloc[loc].to_numpy()),'A3']=np.nan
    states.loc[~np.isfinite(logit.relvol.iloc[loc].to_numpy()),['A2','A4','A5']]=np.nan
    states.loc[states.A4<0,'A4']=np.nan
    # Destination for Markov fitting only. It is not a forecast-time feature.
    terminal=states.A4.copy()
    xa=logit.iloc[loc].set_axis(s.index).add_prefix('A6_')
    blocks=[states,xa]
    if len(f)>=281:
        for mod in (dynamics,spectra,ecology,guidance):
            subset=mod in (dynamics,spectra)
            out=mod.make(f,loc) if subset else mod.make(f)
            valid=f.close.rolling(129 if subset else 281).count().iloc[loc].to_numpy()==(129 if subset else 281)
            sampled={k+'_'+str(j):v[loc,j] for k,v in out.items() for j in range(v.shape[1])}
            u=pd.DataFrame(sampled,index=s.index)
            u.loc[~valid]=np.nan
            blocks.append(u)
            del out
    return pd.concat(blocks,axis=1).shift(1),terminal

def overnight_legacy(d,s):
    """Last 129 fully observed five-minute blocks, 09:29 ET right edge. No empty bars."""
    from .ingest import panel
    # Anchor to UTC minute modulo 5 equal to 4, valid both sides of DST.
    return night_readouts(panel(d),s)

def night_readouts(f,s):
    f=f[f.index.hour.isin(list(range(0,15))+[21,22,23])]
    b=f.groupby((f.index+pd.Timedelta(minutes=1)).floor('5min'))
    q=b.agg(dict(open='first',high='max',low='min',close='last'))
    q=q[b.size()==5]
    q.index=q.index+pd.Timedelta(minutes=4)
    end=pd.DatetimeIndex(s.open-pd.Timedelta(minutes=1))
    pos=q.index.searchsorted(end,side='right')-1
    ix=pos[:,None]+np.arange(-128,1)
    mat=q.to_numpy()[np.maximum(ix,0)]
    span=np.asarray((end-q.index[np.maximum(ix[:,0],0)])/pd.Timedelta(minutes=1))
    good=(pos>=128)&(span<=925)&(q.index[np.maximum(0,pos)]==end)
    frames=[]
    if good.any():
        chunk=pd.DataFrame(mat[good].reshape(-1,4),columns=OHLC)
        loc=np.arange(128,len(chunk),129)
        for mod in (dynamics,spectra):
            out=mod.make(chunk,loc)
            z=pd.DataFrame({'P'+k+'_'+str(j):a[loc,j] for k,a in out.items()
                              for j in range(a.shape[1])},index=s.index[good])
            frames.append(z.reindex(s.index))
    return pd.concat(frames,axis=1) if frames else pd.DataFrame(index=s.index)

