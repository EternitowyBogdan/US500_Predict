"""Falsification on development data. Never condition trials or verdicts on the final period."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import PLAN,SEED,now,save,read,require,digest,code_hashes
from .metrics import hit,stats
from .portable import roots,replay,legal
from .models import forecast
from .walk import Sample
from .checks import null_max,all_recount

def reordered(rng,sign,eligible,block=1):
    ix=np.flatnonzero(eligible&(sign!=0))
    y=sign.copy()
    if block==1:src=rng.permutation(ix)
    else:
        z=[ix[a:a+block] for a in range(0,len(ix),block)]
        src=np.concatenate([z[j] for j in rng.permutation(len(z))])
    y[ix]=sign[src]
    return y

def counterfactual(d,s,mat,y):
    idx,names=d.fields(s['group'])
    prob=np.full(len(y),np.nan)
    for t,q in d.folds(s['window'],s['step']):
        prob[q]=forecast(s,mat[t],(y[t]>0).astype(float),mat[q],names,d.ord[t],d.ord[q],
                    d.terminal[t],d.ret[t],None)
    return prob

def comparisons(d,reg,champ,n=199):
    k,cal=roots(reg,champ)
    require(legal(reg,champ),'CONTROL_MODEL')
    sp=reg[k]
    mask=(d.ix>='2023')&(d.ix<'2026')&d.labels
    x=d.mat[:,d.fields(sp['group'])[0]]
    def record(label,index,y,v):
        # The magnitude calibrator preserves decisions exactly. Controls evaluate direction only.
        pred=counterfactual(d,sp,v,y)
        z=stats(y[mask],pred[mask])
        return dict(case=label,rep=index,n=z['n'],acc=z['acc'],balanced=z['balanced'],hits=z['hits'],
                  up=(y[mask]>0).mean(),delta_up=z['acc']-(y[mask]>0).mean(),
                  choices=(pred[mask]>=.5).sum())
    yield record('fixed',0,d.sign,x)
    for h in (1,2,5,20,60):
        shifted=np.full_like(x,np.nan)
        shifted[h:]=x[:-h]
        yield record('older_inputs',h,d.sign,shifted)
    for i in range(n):
        rng=np.random.default_rng(SEED+2000+i)
        for size in (1,5,20):
            y=reordered(rng,d.sign,d.labels,size)
            yield record('permute_'+str(size),i,y,x)
        v=rng.normal(size=x.shape)
        yield record('random_features',i,d.sign,v)
        synthetic=rng.choice([-1.,1.],size=len(x))
        yield record('synthetic_null',i,synthetic,v)

def check_change(d,reg,key,reference):
    cut=np.flatnonzero(d.ix>='2025-03-19')[0]
    x=d.x.copy()
    y=d.y.copy()
    dest=d.terminal.copy()
    x.iloc[cut+1:]=np.random.default_rng(SEED).normal(size=x.iloc[cut+1:].shape)
    dest[cut:]=np.roll(dest[cut:],2)
    for col in ['y','bps']:y.iloc[cut:,y.columns.get_loc(col)]*=-1
    y.iloc[cut:,y.columns.get_loc('o')]*=1.5
    y.iloc[cut:,y.columns.get_loc('c')]*=.5
    shifted=Sample(x,y,dest)
    origin=roots(reg,key)[0]
    t1=shifted.simulate(reg[origin])
    np.testing.assert_allclose(t1[:cut+1],reference[origin].to_numpy()[:cut+1],rtol=0.,atol=2e-10,equal_nan=True)
    pert,_=replay(shifted,reg,key)
    np.testing.assert_allclose(pert[:cut+1],reference[key].to_numpy()[:cut+1],rtol=0.,atol=2e-10,equal_nan=True)
    require(np.max(abs(pert[cut+1:]-reference[key].to_numpy()[cut+1:]))>1.e-4,'NEGATIVE_CONTROL_NO_POWER')
    return dict(date=str(d.ix[cut].date()),checked=int(np.isfinite(pert[:cut+1]).sum()),result='UNCHANGED')

def development(folder,meta,out,n=199):
    out.mkdir(exist_ok=False,parents=True)
    d=Sample.development(folder)
    reg=read(meta/'specs.json')
    p=pd.read_parquet(meta/'OOF.parquet')
    table=pd.read_csv(meta/'leaderboard.csv',index_col=0)
    plan=folder.parent/'transfer.json'
    key=read(plan)['primary'] if plan.exists() else table.index[0]
    focus=key if legal(reg,key) else 'C_16_magnitude_12'
    save(out/'plan.json',dict(utc=now(),source=code_hashes(),forecast=digest(meta/'OOF.parquet'),
            model=key,control_model=focus,reps=n,blocks=[5,10,20]))
    mask=(d.ix>='2023')&d.labels
    info=all_recount(d.sign[mask],p.loc[mask],table)
    info['future']=check_change(d,reg,focus,p)
    print(info,flush=True)
    save(out/'audit.json',info)
    paired=[null_max(d.sign[mask],p.loc[mask],d.ord[mask],key,b,10000,size)
            for b in ['UP','HIST','A5'] for size in [5,10,20]]
    pd.DataFrame(paired).to_csv(out/'max_test.csv',index=False)
    print('MAX',paired[0],flush=True)
    rows=[]
    for row in comparisons(d,reg,focus,n):
        rows.append(row)
        if len(rows)%150==0:print('CONTROLS',len(rows),flush=True)
    r=pd.DataFrame(rows)
    require(np.isclose(r.iloc[0].acc,table.loc[focus,'acc']),'CONTROL_REPLAY')
    r.to_csv(out/'refits.csv',index=False)
    agg=[]
    for label,q in r.groupby('case'):
        agg.append(dict(name=label,n=len(q),median=q.acc.median(),mean=q.acc.mean(),lo=q.acc.quantile(.025),
            hi=q.acc.quantile(.975),highest=q.acc.max(),mean_above_up=q.delta_up.mean(),
            p_fixed=(1+(q.acc>=r.iloc[0].acc).sum())/(1+len(q)) if len(q)==n else np.nan))
    print(pd.DataFrame(agg).round(4).to_string(index=False),flush=True)
    pd.DataFrame(agg).to_csv(out/'controls.csv',index=False)
    save(out/'receipt.json',dict(utc=now(),checks={p.name:digest(p) for p in out.iterdir() if p.is_file()}))

if __name__=='__main__':
    import sys
    development(*map(Path,sys.argv[1:4]),int(sys.argv[4]) if len(sys.argv)>4 else 199)

