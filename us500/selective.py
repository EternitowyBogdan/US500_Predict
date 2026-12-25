"""Abstention forecasts use only OOF history, never a post hoc quantile of test confidence."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from .core import PLAN,SEED,require,digest,now,read,save
from .models import scale,ridge_logit,random_features
from .specs import CORE
from .metrics import hit,stats,block_report
from .walk import Sample

COVERAGE=PLAN['coverage_grid']
GOALS={'A':(.75,1.),'B':(.75,.75),'C':(.75,.5),'D':(.75,.25),'E':(.80,.20),'F':(.85,.10)}
MIX=CORE+['MEM_00_1_0','MEM_01_3_2','MEM_01_1_2','F502','PD19','E11','S17','HIST']
DEFAULTS=['A1','A4','A5','A6_GB','A7','F501','F502','PD19','E11','S17','MEM_00_1_0','MEM_01_3_2',
        'P_joint_0_median','C_09_magnitude_0','L45_0_1','N_first_0_3_top7','N_full_0_3_top7',
        'ENV_hidden_0_0_2','SAFE_01_5_0','HIST']

def confidence_features(d,p,key):
    experts=p[MIX].to_numpy()
    center=experts.mean(1)
    votes=(experts>=.5).mean(1)
    main=p[key].to_numpy()
    conf=abs(main-.5)
    agree=np.where(main>=.5,votes,1.-votes)
    ref=np.c_[main,conf,(main>=.5).astype(float),abs(center-.5),experts.std(1),agree,
             abs(main-center),abs(votes-.5),p.S10.abs().to_numpy()-.5,p.S17.abs().to_numpy()-.5]
    more=d.mat[:,d.fields('risk+macro+timeaxes')[0]]
    return ref,more

def score_sources(d,p,key):
    basic,more=confidence_features(d,p,key)
    meta=np.column_stack([basic,more])
    conf=basic[:,1]
    strength=(abs(basic[:,8])+abs(basic[:,9]))/2
    z={'strength':conf,'agreement':basic[:,5]+.05*conf,'S10_S17':strength,
       'joint':conf*(.2+basic[:,5])/(.2+basic[:,4])}
    for mk in ('past','environment'):
        z[mk]=np.full(len(p),np.nan)
    signed_hit=hit(d.sign,p[key].to_numpy()).astype(float)
    for t,q in d.folds(0,1):
        sel=t[(d.ix[t]>='2022-01-01')&np.isfinite(conf[t])][-504:]
        if len(sel)<85 or min(signed_hit[sel].sum(),len(sel)-signed_hit[sel].sum())<12:
            z['past'][q]=.5+conf[q]
            z['environment'][q]=.5+conf[q]
            continue
        for ar,k in [(basic,'past'),(meta,'environment')]:
            A,Q=scale(ar[sel],ar[q])
            z[k][q]=ridge_logit(A,signed_hit[sel],Q,.3)
    return z

def eligibility_mask(d,source):
    """Thresholds updated once per month from as many as 252 prior eligible forecasts."""
    values=source.copy()
    # Resolve exact ties independently of price/outcome with a frozen, date-ordered pseudorandom number.
    jitter=random_features(d.ord,SEED+7).ravel()*1.e-10
    v=values+jitter
    threshold=np.full((len(d.ix),len(COVERAGE)),np.nan)
    threshold[:,0]=-np.inf
    qlevels=1-np.asarray(COVERAGE[1:])/100
    for t,q in d.folds(0,1):
        earlier=t[np.isfinite(v[t])&(d.ix[t]>='2022-01-01')][-252:]
        if len(earlier)>=70:
            threshold[q,1:]=np.quantile(v[earlier],qlevels)
    return v[:,None]>=threshold,threshold

def sources(d,p,keys):
    for key in dict.fromkeys(keys):
        for kind,src in score_sources(d,p,key).items():
            yes,thr=eligibility_mask(d,src)
            yield key,kind,src,yes,thr

def frontier(d,p,keys,test=False,specs=None):
    if test:period=d.ix>='2026-01-01'
    else:period=(d.ix>=PLAN['oos_start'])&(d.ix<'2026-01-01')
    eligible=period&d.labels
    y=d.sign[eligible]
    orders=d.ord[eligible]
    rows=[];flags={};scores={};thresholds={}
    codes=d.ix[eligible].to_period('M').factorize()[0]
    count=np.bincount(codes)
    rates={k:(np.bincount(codes,weights=hit(y,p[k].to_numpy()[eligible]))/count)[codes] for k in keys}
    for key,kind,raw,take,thr in sources(d,p,keys):
        m=p[key].to_numpy()
        require(np.isfinite(m[eligible]).all(),'INCOMPLETE')
        for j,c in enumerate(COVERAGE):
            if c==100 and kind!='strength':continue
            sel=take[:,j]
            accept=sel[eligible]
            x=np.where(accept,m[eligible],np.nan)
            sid=f'{key}__{kind}_{c}'
            one=stats(y,x)
            base=hit(y,np.ones(len(y)))
            up=base[accept].mean() if accept.any() else np.nan
            matched=rates[key]@accept
            accuracy=one['selective']
            rnd=matched/max(1,sum(accept))
            rows.append(dict(sid=sid,id=key,gate=kind,nominal=c,**one,
                    up_cond=up,matched=rnd,delta_up=accuracy-up,delta_timing=accuracy-rnd))
            flags[sid]=sel
            if specs is not None and sid in specs:
                scores[sid]=raw
                thresholds[sid]=thr[:,j]
    result=pd.DataFrame(rows).set_index('sid')
    # Vectorized paired block CIs on both denominators. A block with no selected day contributes zero weight.
    from .metrics import bootstrap_counts
    group,w,count=bootstrap_counts(orders,5,3000)
    sel=np.column_stack([flags[u][eligible] for u in result.index])
    ok=np.column_stack([hit(y,p[k].to_numpy()[eligible]) for k in result.id])&sel
    A=np.zeros((len(count),len(result)))
    B=np.zeros_like(A)
    np.add.at(A,group,ok)
    np.add.at(B,group,sel)
    n=w.astype(float)@B
    correct=w.astype(float)@A
    with np.errstate(divide='ignore',invalid='ignore'):
        sample=correct/n
        total=correct/(w@count)[:,None]
    for k,z in [('cond',sample),('total',total)]:
        usable=np.isfinite(z).any(0)
        ci=np.full((2,z.shape[1]),np.nan)
        ci[:,usable]=np.nanquantile(z[:,usable],[.025,.975],axis=0)
        result[k+'_lo'],result[k+'_hi']=ci
    result['selected_blocks']=(B>0).sum(axis=0)
    return result,pd.DataFrame(flags,index=d.ix),scores,thresholds

def winners(z):
    selected={}
    for name,(goal,coverage) in GOALS.items():
        sub=z[(z.coverage>=coverage)&(z.emitted>=60)]
        # Penalize tiny unstable groups. The chosen rule is applied without reselection on holdout.
        rank=sub.sort_values(['cond_lo','selective','acc'],ascending=False,kind='stable')
        if len(rank):selected[name]=rank.index[0]
    return selected

def main():
    import sys
    folder,meta,out=map(Path,sys.argv[1:4])
    d=Sample.development(folder)
    p=pd.read_parquet(meta/'OOF.parquet')
    keys=list(dict.fromkeys(DEFAULTS+sys.argv[4:]))
    out.mkdir(exist_ok=False,parents=True)
    save(out/'plan.json',dict(utc=now(),keys=keys,script=digest(Path(__file__)),nominal=COVERAGE,
                              data=digest(meta/'OOF.parquet'),rank='conditional lower 95% bound, >=60 selected'))
    result,flags,_,_=frontier(d,p,keys)
    result.to_csv(out/'frontier.csv')
    flags.to_parquet(out/'decisions.parquet')
    win=winners(result)
    prior=folder.parent/'transfer.json'
    if prior.is_file():
        save(out/'descriptive.json',win)
        win=read(prior)['selective']
        require(set(win.values()).issubset(result.index),'UNAVAILABLE_GATE')
    save(out/'chosen.json',win)
    cols=['coverage','nominal','emitted','hits','acc','selective','cond_lo','cond_hi','up_cond']
    print(result.loc[list(win.values()),cols].round(4).to_string())
    print('MAXIMUMS, diagnostic only')
    for key,(target,floor) in GOALS.items():
        z=result[result.coverage>=floor]
        print(key,z.selective.max(),int((z.selective>=target).sum()))
if __name__=='__main__':main()

