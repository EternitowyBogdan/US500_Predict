"""Independent clock, price and inference controls. Contains no training code."""
from decimal import Decimal
from math import sqrt,ceil
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import binomtest
from .core import NY,SEED,require

def independent_labels(raw,s):
    # Traverse the exchange schedule in civil time; never read label/feature computations.
    result=[]
    for date,op,cl in s.itertuples(name=None):
        open_local=pd.Timestamp(str(date.date())+' 09:30:00',tz=NY)
        end=cl.tz_convert(NY)
        require(op==open_local and end.hour in (13,16) and end.minute==0,'RTH_CIVIL')
        last=end-pd.Timedelta(seconds=60)
        if open_local not in raw.index or last not in raw.index:
            result.append(np.nan)
            continue
        def exact(t,f):
            return sum(Decimal(str(raw.at[t,side+'_'+f])) for side in ('b','a'))/Decimal('2')
        move=round(exact(last,'close')-exact(open_local,'open'),6)
        result.append(1 if move>0 else -1 if move<0 else 0)
    return pd.Series(result,index=s.index,dtype=float)

def recount(y,p):
    corr=0;tp=tn=fp=fn=abst=flat=0
    loss=0.;valid=0
    require(len(y)==len(p),'INDEPENDENT_KEYS')
    for actual,value in zip(y,p,strict=True):
        if not np.isfinite(actual):raise ValueError('UNKNOWN_OUTCOME')
        if not np.isfinite(value):
            abst+=1;continue
        side=1 if value>=.5 else -1
        if actual==0:flat+=1;continue
        if actual==side:corr+=1
        if actual>0:
            if side==1:tp+=1
            else:fn+=1
        else:
            if side==1:fp+=1
            else:tn+=1
        loss+=(value-float(actual>0))**2;valid+=1
    return dict(n=len(y),hits=corr,acc=corr/len(y),coverage=(len(y)-abst)/len(y),
                brier=loss/valid if valid else np.nan,tp=tp,tn=tn,fp=fp,fn=fn,zero=flat,abstain=abst)

def all_recount(y,p,table):
    # Independent row loop on every model, including constant and diagnostic controls.
    a=np.asarray(y,dtype=float)
    for k in p:
        alt=recount(a,p[k].to_numpy())
        primary=table.loc[k]
        for field,v in alt.items():
            require(abs(primary[field]-v)<1e-10 or (pd.isna(primary[field]) and pd.isna(v)),'INDEPENDENT_'+field+'_'+k)
    return dict(models=len(p.columns),n=len(y),observations=len(p.columns)*len(y),status='MATCH')

def null_max(y,probs,orders,key,baseline='UP',repeats=10000,size=5):
    """Fixed-matrix sensitivity analysis. Null of exchangeable signs of blockwise excess hits.
    This does not account for adaptive generation of the candidates themselves.
    """
    true=np.asarray(y)
    m=np.asarray(probs)
    wins=((m>=.5)&(true[:,None]>0))|((m<.5)&(true[:,None]<0))
    loc=probs.columns.get_loc(key)
    diff=wins.astype(float)-wins[:,[probs.columns.get_loc(baseline)]].astype(float)
    blocks=(orders-orders[0])//size
    n=int(blocks.max())+1
    D=np.zeros((n,diff.shape[1]))
    np.add.at(D,blocks,diff)
    rng=np.random.default_rng(SEED+size)
    observed=diff.sum(0)
    sampled=[]
    for _ in range(0,repeats,500):
        flips=rng.choice([-1.,1.],size=(min(500,repeats-_),n))
        sampled.extend((flips@D).max(axis=1))
    maxima=np.asarray(sampled)
    return dict(control=baseline,model=key,repeats=repeats,block=size,models=len(probs.columns),n=len(m),
        selected_extra_hits=observed[loc],max_extra_hits=observed.max(),
        null_median=np.median(maxima),null_q95=np.quantile(maxima,.95),null_q99=np.quantile(maxima,.99),
        p_selected=(1+(maxima>=observed[loc]).sum())/(1+repeats),
        p_any=(1+(maxima>=observed.max()).sum())/(1+repeats))

def paired_size(hits,base,orders,step=5,increment=.03,power=.80):
    """Approximation for a prechosen paired accuracy lift with clustered binary outcomes."""
    diff=hits.astype(float)-base.astype(float)
    avg=diff.mean()
    grp=(orders-orders[0])//step
    counts=np.bincount(grp)
    score=np.bincount(grp,weights=diff-avg)
    n=len(diff)
    robust=np.sum(score**2)/n*len(counts)/max(1,len(counts)-1)
    raw=diff.var(ddof=1)
    variance=max(robust,raw)
    require(0<increment<1 and .5<power<1,'POWER_PARAMS')
    out=dict(assumed_lift=increment,power=power,n=n,variance=variance,
        fixed_n_approx=ceil((ndtri(.975)+ndtri(power))**2*variance/increment**2) if variance>0 else None,
        mde_approx=(ndtri(.975)+ndtri(power))*sqrt(variance/n) if variance>0 else None)
    if np.count_nonzero(diff):
        out['mcnemar_exact_iid_sensitive']=binomtest(int((diff>0).sum()),int(np.count_nonzero(diff)),alternative='greater').pvalue
    return out

def success(y,prob,base,orders,level=.75):
    """Simultaneous superiority requires beating each of three prechosen controls."""
    from .metrics import hit,block_report,paired,stats
    base_stats=stats(y,prob)
    a=hit(y,prob)
    controls={};cl=[]
    for k,b in base.items():
        scores=hit(y,np.asarray(b))
        diffs={str(sz):paired(y,prob,np.asarray(b),orders,sz,20000) for sz in (5,10,20)}
        controls[k]=dict(diffs=diffs,base_hits=int(scores.sum()),improved=int((a&~scores).sum()),
            damaged=int((~a&scores).sum()),power=paired_size(a,scores,orders))
    for k in (5,10,20):
        stat=block_report(a,orders,size=k,B=20000)
        cl.append(dict(size=k,**{f:x[0] for f,x in stat.items() if f!='p'}))
    return dict(accuracy=base_stats['acc'],observed=base_stats['acc']>=level,
        supported=all(t['diffs']['5']['p']<.05 and t['diffs']['5']['lo']>0 for t in controls.values()),
        lower_bound=cl[0]['lo']>=level,ci=cl,vs=controls)

