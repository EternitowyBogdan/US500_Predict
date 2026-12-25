"""Falsification at earlier cutoffs and alternative clocks. No quote later than T-60s."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from .core import ONE,devbars,schedule,digest,code_hashes,PLAN,read,save,require
from .reps.dynamics import _H,_hist
from .sequence import edge_sign
from .specs import spec

LAGS=(0,1,2,3,4,5,10,15,30,60)
def information(r,k=3):
    b=(r>0).astype(int);m=b.shape[1]-k
    code=np.zeros((len(r),m),int)
    for lag in range(k):
        code=2*code+b[:,lag:lag+m]
    dest=b[:,k:];pairs=2*code+dest
    a=_hist(code,2**k);u=_hist(dest,2);v=_hist(pairs,2**(k+1))
    row=np.arange(len(b))
    loc=np.log2((v[row,pairs[:,-1]]*m)/(a[row,code[:,-1]]*u[row,dest[:,-1]]))
    return np.column_stack([_H(a)+_H(u)-_H(v),loc,loc*(dest[:,-1]*2-1)])

def histories(d,s):
    # Count contiguous, valid minutes within each block. Breaks are never filled.
    f=((d.a_close+d.b_close)*.5)
    f=f[(f.index.hour<15)|(f.index.hour>=21)]
    for size in (5,1,2,3,4,6,8,10):
        for offset in (range(5) if size==5 else (0,)):
            anchor=pd.DatetimeIndex(s.open-ONE*(1+offset))
            # The ET open is not always on a UTC multiple of four or eight minutes.
            # Group over the grid appropriate for *each* UTC offset of the session.
            phase=(s.open.astype('int64').to_numpy()//ONE.value)%size
            for lag in ([i for i in LAGS if i%5==offset] if size==5 else [0]):
                end=anchor-ONE*(lag-offset)
                n=640//size
                valid=np.zeros(len(end),bool)
                r=np.zeros((len(end),n))
                for mod in np.unique(phase):
                    select=phase==mod
                    origin=end[select]
                    off=ONE*(1+offset-int(mod))
                    group=f.groupby((f.index+off).floor(f'{size}min'))
                    p=group.last()[group.size()==size]
                    p.index+=ONE*size-off
                    if p.empty:continue
                    pos=p.index.searchsorted(origin,side='right')-1
                    j=pos[:,None]+np.arange(-n,1)
                    span=np.asarray((origin-p.index[j[:,0].clip(0)])/ONE)
                    valid[select]=(pos>=n)&(span<=925)&(p.index[pos.clip(0)]==origin)
                    r[select]=np.diff(np.log(p.to_numpy()[j.clip(0)]),axis=1)
                yield size,lag,r,valid

def aligned(d,s):
    out={};stack=[]
    for size,lag,r,valid in histories(d,s):
        name='clock'+str(lag) if size==5 else 'resol'+str(size)
        x=information(r)
        x[~valid,:]=np.nan
        if size==5 and lag<=4:stack.append(x)
        for i,col in enumerate(x.T):out[name+'_'+str(i)]=col
        if size==5 and lag==0:
            for k in (1,2,3,4,5):
                xb=np.column_stack(edge_sign(r,k))
                xb[~valid]=np.nan
                for i,col in enumerate(xb.T):out['word'+str(k)+'_'+str(i)]=col
            for length in (32,48,64,96):
                for i,col in enumerate(information(r[:,-length:]).T):
                    out['tailword'+str(length)+'_'+str(i)]=np.where(valid,col,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for label,fun in [('phase',np.nanmedian),('avgphase',np.nanmean),('disphase',np.nanstd)]:
            for i,col in enumerate(fun(stack,axis=0).T):out[label+'_'+str(i)]=col
    return pd.DataFrame(out,index=s.index)

def extras(series):
    require(series=='alignment','UNKNOWN_SERIES')
    gs=['clock'+str(i) for i in LAGS[1:]]
    gs+=['resol'+str(j) for j in (1,2,3,4,6,8,10)]
    gs+=['phase','avgphase','phase+disphase','PD19+phase','PD19+disphase',
        '+'.join('clock'+str(i) for i in range(5)),
        'PD19+clock5+clock10+clock15','resol2+resol4+resol6+resol8',
        'word1','word2','word3','word4','word5','word1+word2+word3+word4+word5',
        'tailword32','tailword48','tailword64','tailword96','PD19+tailword64']
    ans=[]
    for i,base in enumerate(gs):
        for j,(g,w,c) in enumerate([(base,6,.05),(base+'+E11',6,.02),(base+'+E11+S17',12,.2),
                     (base+'+E11+S17',6,.2),(base+'+E11',6,.05),(base+'+E11+S17',6,.75)]):
            ans.append(spec(f'CLK_{i:02d}_{j}','ridge_logit',g,w,1,family='Zegar i pamięć',
                            title=f'{base} · {w} mies. · L2 {c}',penalty=c))
    return ans,'Czy sygnał PD19 utrzymuje się po wcześniejszym odcięciu, zmianie rozdzielczości lub uśrednieniu różnych faz?'

def extend(root,stage,dest):
    d=devbars(root);s=schedule(d.index.min(),d.index.max())
    dest.mkdir(exist_ok=False,parents=True)
    prior=read(stage/'provenance.json')
    require(prior['inputs']==digest(root/'development/M1.parquet'),'WRONG_INPUT')
    x=aligned(d,s)
    old=pd.read_parquet(stage/'features.parquet')
    require(x.index.equals(old.index) and not set(old).intersection(x),'INDEX')
    np.testing.assert_allclose(x.filter(regex='^clock0_').values,old.filter(regex='^PD19_').values,equal_nan=True,atol=1e-10)
    require(x.count().min()>len(s)*.25,"MISALIGNED_CLOCK")
    z=pd.concat([old,x],axis=1)
    z.to_parquet(dest/'features.parquet')
    for f in ('terminal.parquet','daily.parquet','labels.parquet'):
        (dest/f).write_bytes((stage/f).read_bytes())
    save(dest/'provenance.json',dict(version=PLAN['name'],inputs=prior['inputs'],parent=digest(stage/'provenance.json'),
         features=code_hashes(),hashes={p.name:digest(p) for p in dest.glob('*.parquet')}))
    print('CLOCK',x.shape,z.shape,x.count().min(),x.count().max())
if __name__=='__main__':
    import sys
    extend(*map(Path,sys.argv[1:]))

