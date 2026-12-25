"""Additional alternatives motivated by instability of directional decisions. All inputs are historical."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ONE,devbars,schedule,digest,code_hashes,PLAN,read,save,require
from .bars import five
from .specs import spec
from .reps.spectra import _unit
from .feature import snapshots

def pot(a,quantile):
    out=[]
    for z in [a,-a]:
        base=z.clip(0)
        t=np.quantile(base,quantile,axis=1)
        high=(base-t[:,None]).clip(0)
        count=(high>0).sum(axis=1).clip(1)
        level=high.sum(1)/count
        s2=(np.sum(high**2,1)/count-level**2).clip(1e-8)
        beta=(.5*(1.-level**2/s2)).clip(-1.,.45)
        scale=level*(1.-beta)
        q=scale*np.expm1(beta*np.log(10.))/np.where(abs(beta)<1e-10,1,beta)
        q=np.where(abs(beta)<1e-10,scale*np.log(10.),q)
        out.append((beta,q))
    return np.column_stack([out[0][0],out[1][0],out[0][1],out[1][1]])

def wave(x):
    a=_unit(x)
    out=[]
    for lag in (1,3,7,15):
        amp=np.abs(np.fft.rfft(a[:,lag:]*a[:,:-lag],n=64))/64
        out.extend([amp[:,1:].max(1),amp[:,1:].argmax(1)+1])
    return np.column_stack(out)

def extremes(d,s):
    series=five(d,s)
    loc=np.flatnonzero(series['last'])-1
    loc=np.r_[-1,loc[:-1]]
    target=loc[:,None]+np.arange(-479,1)
    ret=(1e4*np.log(series.close/series.open)).to_numpy()
    a=ret[target.clip(0)]
    a[target<0]=np.nan
    i=loc[:,None]+1+np.arange(-128,1)
    closes=(1e4*np.log(series.close)).to_numpy()[i.clip(0)]
    closes[i<0]=np.nan
    rows={}
    def add(key,vals):
        for j,z in enumerate(vals.T):rows[key+'_'+str(j)]=z
    for span in (120,160,200,240,280,320,400,480):
        for q in ([.8,.85,.9,.925,.95] if span in (160,240,320) else [.90]):
            # 240 x .90 uniquely reproduces the earlier POT estimators except for missingness gating.
            x=pot(a[:,-span:],q)
            add(f'pot{span}q{round(1000*q)}',x)
    for lag in (1,2,3,6,12,24,36,60):
        add('pastpot'+str(lag),pot(a[:,-240-lag:-lag],.9))
    for k in (0,1,2,3,6,12,24,36,60):
        sub=closes[:,-65-k:len(closes[0])-k]
        y=wave(np.diff(sub,axis=1))
        y[~np.isfinite(sub).all(1)]=np.nan
        add('pastwave'+str(k),y)
    # Time-reversal asymmetry, record-setting arrivals and concentration at the end of the session.
    for n in (24,72,144,240):
        z=a[:,-n:];v=z/(np.mean(abs(z),axis=1,keepdims=True)+.01)
        A=np.cumsum(v,axis=1)
        plus=np.maximum.accumulate(A,axis=1)
        minus=np.minimum.accumulate(A,axis=1)
        C=np.r_[-1.,np.linspace(-1.,1.,n-1)]
        f=np.c_[np.mean((v[:,1:]*v[:,:-1])*(v[:,1:]-v[:,:-1]),axis=1),
                (plus[:,-1]-A[:,-1])/(plus[:,-1]-minus[:,-1]+.01),
                (A==plus).mean(1)-(A==minus).mean(1),
                (abs(v)@C)/n,(v@C)/n,np.abs(np.diff(np.sign(v),axis=1)).mean(1)]
        f[~np.isfinite(z).all(1)]=np.nan
        add('record'+str(n),f)
    return pd.DataFrame(rows,index=s.index)

def extras(series):
    require(series=='extremes','UNKNOWN_SERIES')
    gs=['pot'+str(n)+'q'+str(q) for n in (120,160,200,240,280,320,400,480)
        for q in ([800,850,900,925,950] if n in [160,240,320] else [900]) if (n,q)!=(240,900)]
    gs+=[f'pastpot{lag}' for lag in (1,2,3,6,12,24,36,60)]
    gs+=['record24','record72','record144','record240','record24+record72+record144+record240',
         'pot160q900+pot240q900+pot320q900','pot240q850+pot240q900+pot240q950']
    ans=[]
    for i,base in enumerate(gs):
        for j,(g,w,c) in enumerate([(base,6,.05),('PD19+'+base,6,.02),('PD19+'+base+'+S17',12,.2),
                     ('PD19+'+base+'+S17',6,.2),('PD19+E11+'+base,12,.25),('PD19+'+base,0,.2)]):
            ans.append(spec(f'POT_{i:02d}_{j}','ridge_logit',g,w,1,family='Zdarzenia skrajne',
                            title=f'{base} · {w} mies. · L2 {c}',penalty=c))
    for lag in [1,2,3,6,12,24,36,60]:
        for j,(w,reg) in enumerate([(6,.2),(12,.2),(0,.2)]):
            ans.append(spec(f'AMB_{lag:02d}_{j}','ridge_logit',f'PD19+E11+pastwave{lag}',w,1,
                            family='Położenie widma',penalty=reg))
    return ans,'Czy rozkład skrajności i informacja w widmie są stabilne przy zmianie okna lub pominięciu ostatnich minut poprzedniej sesji?'

def extend(root,stage,dest):
    d=devbars(root);s=schedule(d.index.min(),d.index.max())
    dest.mkdir(exist_ok=False,parents=True)
    prior=read(stage/'provenance.json')
    require(prior['inputs']==digest(root/'development/M1.parquet'),'WRONG_INPUT')
    x=extremes(d,s)
    old=pd.read_parquet(stage/'features.parquet')
    require(x.index.equals(old.index) and not set(old).intersection(x),'INDEX')
    for key,tag in [('pot240q900','E11'),('pastwave0','S17')]:
        u=x.filter(regex='^'+key+'_').values
        v=old.filter(regex='^'+tag+'_').values
        ok=np.isfinite(v).all(1)
        require(ok.sum()>50,'NO_BASE_'+tag)
        np.testing.assert_allclose(u[ok],v[ok],atol=1e-7)
    z=pd.concat([old,x],axis=1)
    z.to_parquet(dest/'features.parquet')
    for f in ('terminal.parquet','daily.parquet','labels.parquet'):
        (dest/f).write_bytes((stage/f).read_bytes())
    save(dest/'provenance.json',dict(version=PLAN['name'],inputs=prior['inputs'],parent=digest(stage/'provenance.json'),
         features=code_hashes(),hashes={p.name:digest(p) for p in dest.glob('*.parquet')}))
    print('EXTRA',x.shape,z.shape)
if __name__=='__main__':
    import sys
    extend(*map(Path,sys.argv[1:]))

