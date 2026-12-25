"""Additional pre-open path hypotheses. Fixed random filters, no learned global transforms."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from .core import ONE,SEED,devbars,schedule,save,read,digest,code_hashes,PLAN,require
from .feature import snapshots
from .specs import spec

def path_filters(a,seed=SEED,kernels=36):
    """ROCKET-inspired maximum and fraction positive. Dilation determined before seeing outcomes."""
    rng=np.random.default_rng(seed)
    n,m=a.shape
    valid=np.isfinite(a).all(axis=1)
    norm=np.where(np.isfinite(a),a,0.)
    norm=norm/(norm.std(1,keepdims=True)+.01)
    out={}
    for j in range(kernels):
        k=int(rng.choice([7,9,11]))
        dilation=int(2**rng.uniform(0,np.log2((m-1)/(k-1))))
        weights=rng.normal(size=k)
        weights=(weights-weights.mean())/np.sqrt(k)
        bias=rng.uniform(-1,1)
        size=m-(k-1)*dilation
        f=np.full((n,size),bias)
        for t,z in enumerate(weights):
            f+=z*norm[:,t*dilation:t*dilation+size]
        out['max'+str(j)]=np.where(valid,f.max(1),np.nan)
        out['pos'+str(j)]=np.where(valid,(f>0).mean(1),np.nan)
    return out

def edge_sign(r,k):
    b=(r>0).astype(int);m=b.shape[1]-k
    code=np.zeros((len(r),m),int)
    for lag in range(k):
        code=2*code+b[:,lag:lag+m]
    def counts(x,n):
        return np.bincount((x+np.arange(len(x))[:,None]*n).ravel(),minlength=len(x)*n).reshape(-1,n)
    def entropy(x,n):
        p=counts(x,n)/m
        return -(p*np.log2(p.clip(1e-8))).sum(1)
    dest=b[:,k:];pairs=2*code+dest
    I=entropy(code,2**k)+entropy(dest,2)-entropy(pairs,2**(k+1))
    # Conditional odds estimated without the final move, assessed against that move and next context.
    tail=sum(2**j*b[:,-1-j] for j in range(k))
    loc=np.arange(len(r));last=code[:,-1]
    cnt=counts(pairs[:,:-1],2**(k+1))
    context=counts(code[:,:-1],2**k)
    p=(cnt[loc,2*last+1]+.5)/(context[loc,last]+1)
    surprise=np.where(dest[:,-1]==1,1-p,-p)
    projected=(cnt[loc,2*tail+1]+.5)/(context[loc,tail]+1)
    return I,surprise,projected

def path_statistics(d,s):
    all_features={}
    for prefix,end in [('on',s.open-ONE),('pr',s.close.shift().fillna(s.open.iloc[0]))]:
        hist=snapshots(d,end,241,['b_close','a_close','b_open','a_open'])
        c=.5*(hist['a_close']+hist['b_close'])
        o=.5*(hist['a_open']+hist['b_open'])
        sp=hist['a_close']-hist['b_close']
        r=np.diff(np.log(c),axis=1)*1e4
        if prefix=='pr':
            # 240 minutes must fit in the preceding RTH. Do not mix in a premarket minute.
            short=((s.close-s.open).shift()<240*ONE).to_numpy()
            r[0]=np.nan
            r[short,:-180]=np.nan
            c[0]=np.nan;sp[0]=np.nan
        for tag,arr in [('rv',r[:,-128:]),('sp',np.diff(sp,axis=1)[:,-128:])]:
            for k,v in path_filters(arr,kernels=24 if tag=='rv' else 12).items():all_features[prefix+tag+'_'+k]=v
        for span in (1,3,5,10):
            base=r.reshape(len(r),-1,span).sum(axis=2)
            limit=np.isfinite(base).all(axis=1)
            for k in (1,2,3,4):
                for key,v in zip(('MI','surprise','next'),edge_sign(base,k)):
                    all_features[prefix+'mem_'+key+str(k)+'x'+str(span)]=np.where(limit,v,np.nan)
        for j in (20,60,120,240):
            seg=r[:,-j:]
            for down,sgn in [('dn',-1),('up',1)]:
                x=np.maximum(sgn*seg,0.)
                threshold=np.quantile(x,.9,axis=1)
                excess=(x-threshold[:,None]).clip(min=0.)
                count=(excess>0.).sum(1).clip(min=1)
                amp=excess.sum(1)/count
                sigma=(excess**2).sum(1)/count-amp**2
                shape=(.5*(1.-amp**2/(sigma+.00001))).clip(-1.,.45)
                tail=1.-np.sum((excess[:,-max(1,j//4):])**2,axis=1)/((excess**2).sum(1)+.0001)
                for k,v in [('shape',shape),('amp',amp),('past',tail)]:
                    all_features[prefix+'pot_'+down+k+str(j)]=v
            all_features[prefix+'pot_asym'+str(j)]=np.max(seg,1)+np.min(seg,1)
        # Lead/lag and spread moves (two quote sides, no interpretation as traded volume).
        ra=np.diff(hist['a_close'],axis=1)[:,-60:]
        rb=np.diff(hist['b_close'],axis=1)[:,-60:]
        if prefix=='pr':ra[0]=np.nan;rb[0]=np.nan
        for k in (1,2,4,8):
            cv=(ra[:,k:]*rb[:,:-k]-rb[:,k:]*ra[:,:-k]).mean(1)
            all_features[prefix+'lead_cov'+str(k)]=cv/(ra.std(1)*rb.std(1)+.0001)
            all_features[prefix+'lead_sign'+str(k)]=(np.sign(ra[:,k:])*np.sign(rb[:,:-k])-np.sign(rb[:,k:])*np.sign(ra[:,:-k])).mean(1)
    return pd.DataFrame(all_features,index=s.index)

def extend(root,stage,dest):
    d=devbars(root);s=schedule(d.index.min(),d.index.max())
    dest.mkdir(exist_ok=False,parents=True)
    prior=read(stage/'provenance.json')
    require(prior['inputs']==digest(root/'development/M1.parquet'),'WRONG_INPUT')
    x=path_statistics(d,s)
    old=pd.read_parquet(stage/'features.parquet')
    require(x.index.equals(old.index) and not set(old).intersection(x),'INDEX')
    z=pd.concat([old,x],axis=1)
    z.to_parquet(dest/'features.parquet')
    for f in ('terminal.parquet','daily.parquet','labels.parquet'):
        (dest/f).write_bytes((stage/f).read_bytes())
    save(dest/'provenance.json',dict(version=PLAN['name'],inputs=prior['inputs'],parent=digest(stage/'provenance.json'),
         features=code_hashes(),hashes={p.name:digest(p) for p in dest.glob('*.parquet')}))
    print('SEQUENCE',x.shape,z.shape)

def experiments(series,folder,prior):
    if series!='sequence':
        from .refine import tuned
        return tuned(series,folder,prior)
    out=[]
    gs=['onrv','prrv','onsp','prsp','onmem','prmem','onpot','prpot','onlead','prlead',
        'prmem+onmem','onpot+prpot','onlead+prlead','onrv+prrv','onsp+prsp',
        'PD19+E11+onmem','PD19+E11+prpot','PD19+E11+onrv','PD19+E11+prlead','PD19+E11+onlead',
        'PD19+E11+onpot','prpot+onmem','prrv+onmem','onlead+onmem+prpot']
    for j,g in enumerate(gs):
        for i,(alg,w,step,par) in enumerate([('ridge_logit',6,1,dict(penalty=.15)),
                    ('ridge_logit',0,1,dict(penalty=1.)),('screen',12,3,dict(reg=.40,rank=8)),
                    ('pca',0,3,dict(reg=.12,rank=6)),('extra',12,3,dict(n=38,depth=3,leaf=18))]):
            out.append(spec(f'PATH_{j:02d}_{i}',alg,g,w,step,family='Ścieżki · '+alg,**par))
    return out,'Czy cechy sekwencji M1, sploty o stałych filtrach i zależności między BID/ASK uzupełniają sygnał D19–E11?'
if __name__=='__main__':
    import sys
    extend(*map(Path,sys.argv[1:]))

