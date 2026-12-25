"""Denominators, paired differences and calibration. Returns fractions, not percents."""
import numpy as np
from scipy.special import stdtr
from scipy.stats import rankdata
import pandas as pd
from .core import require,SEED

def div(a,b):
    return float(a)/b if b else np.nan

def f1(tp,fp,fn):
    return div(2*tp,2*tp+fp+fn)

def direction(P):
    return np.where(~np.isfinite(P),0,np.where(P>=.5,1,-1))

def hit(y,P):
    y=np.asarray(y)
    if np.ndim(P)>1:y=y[:,None]
    return (y!=0)&(direction(P)==y)

def bins(y,p):
    group=np.minimum((p*10).astype(int),9)
    for k in range(10):
        mask=group==k
        if mask.any():
            yield dict(bin=k,n=int(mask.sum()),mean_p=p[mask].mean(),rate=y[mask].mean())

def stats(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    require(np.isfinite(y).all() and len(y)==len(p),'INELIGIBLE_OR_MISALIGNED')
    n=len(y);valid=np.isfinite(p);tried=int(valid.sum())
    signed=direction(p)
    correct=int(hit(y,p).sum())
    tp=int(((y>0)&(signed>0)).sum());tn=int(((y<0)&(signed<0)).sum())
    fp=int(((y<0)&(signed>0)).sum());fn=int(((y>0)&(signed<0)).sum())
    tpr=div(tp,tp+fn);tnr=div(tn,tn+fp)
    den=((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**.5
    ok=(y!=0)&valid
    yy=(y[ok]>0).astype(float);pr=p[ok]
    pos=int(yy.sum());neg=len(yy)-pos
    auc=div(rankdata(pr)[yy>0].sum()-pos*(pos+1)/2,pos*neg)
    ece=div(sum(g['n']*abs(g['mean_p']-g['rate']) for g in bins(yy,pr)),len(yy))
    u=np.clip(pr,1e-8,1-1.e-8)
    return dict(n=n,emitted=tried,hits=correct,wrong=tried-correct,misses=n-correct,abstain=n-tried,
          zero=int((y==0).sum()),coverage=div(tried,n),acc=div(correct,n),selective=div(correct,tried),
          target_gap=div(correct,n)-.75,balanced=(tpr+tnr)/2,precision_up=div(tp,tp+fp),
          precision_down=div(tn,tn+fn),recall_up=tpr,recall_down=tnr,f1_up=f1(tp,fp,fn),
          f1_down=f1(tn,fn,fp),mcc=div(tp*tn-fp*fn,den),up_share=div(int((signed==1).sum()),tried),
          tp=tp,tn=tn,fp=fp,fn=fn,roc_auc=auc,brier=div(np.sum((pr-yy)**2),len(yy)),
          log_loss=div(-np.sum(yy*np.log(u)+(1-yy)*np.log(1-u)),len(yy)),ece=ece)

def score_array(y,P,periods):
    """Fixed utility for comparisons using past OOF outcomes only."""
    y=np.asarray(y)
    P=np.asarray(P,dtype=float)
    hits=hit(y,P)
    acc=hits.mean(0)
    bal=.5*(hits[y>0].mean(0)+hits[y<0].mean(0))
    brier=((P[y!=0]-(y[y!=0]>0)[:,None])**2).mean(0)
    rows=[hits[periods==k].mean(axis=0) for k in np.unique(periods) if (periods==k).sum()>=35]
    per=np.vstack(rows) if rows else acc[None,:]
    worst=per.min(0)
    std=per.std(0)
    utility=.60*acc+.20*worst+.12*bal+.08*(1.-brier)-.15*std
    return dict(acc=acc,balanced=bal,brier=brier,worst=worst,dispersion=std,utility=utility)

def bootstrap_counts(orders,size=5,B=5000,seed=SEED):
    ords=np.asarray(orders,dtype=int)
    require(len(ords)>0,'EMPTY_BOOTSTRAP')
    codes=(ords-ords.min())//size
    n=codes.max()+1
    counts=np.bincount(codes,minlength=n)
    w=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=B)
    return codes,w,counts

def block_report(values,orders,size=5,B=5000,seed=SEED):
    """Non-overlapping blocks indexed by scheduled session. Ratio of sums."""
    a=np.asarray(values,dtype=float)
    if a.ndim==1:a=a[:,None]
    require(len(orders)==len(a) and np.isfinite(a).all(),'BOOT_INPUT')
    group,w,count=bootstrap_counts(orders,size,B,seed)
    sums=np.zeros((len(count),a.shape[1]))
    np.add.at(sums,group,a)
    n=len(a)
    k=int((count>0).sum())
    den=w@count
    samples=(w[den>0].astype(float)@sums)/den[den>0,None]
    lo,hi=np.quantile(samples,[.025,.975],axis=0)
    mean=a.mean(0)
    var=(k/max(1,k-1))*np.sum((sums-mean*count[:,None])**2,axis=0)/n**2
    raw=a.var(axis=0,ddof=1)/n if n>1 else np.zeros(a.shape[1])
    with np.errstate(divide='ignore',invalid='ignore'):
        neff=np.where((var>1e-15)&(raw>1e-15),np.minimum(n,n*raw/var),np.nan)
        p=np.where((var>1e-15)&(k>=12),stdtr(k-1,-mean/np.sqrt(var)),1.)
    return dict(lo=lo,hi=hi,n_eff=neff,p=p,blocks=np.full(a.shape[1],k))

def paired(y,p,b,ords,size=5,B=20000):
    diff=hit(y,p).astype(float)-hit(y,b).astype(float)
    v=block_report(diff,ords,size,B)
    return dict(delta=diff.mean(),**{k:z[0] for k,z in v.items()})

def first_level(frame,y,order,periods,B=3000):
    pp=frame.to_numpy(float)
    require(np.isfinite(pp).all(),'MISSING_PREDICTIONS')
    values=hit(y,pp).astype(float)
    board=pd.DataFrame([stats(y,p) for p in pp.T],index=frame.columns)
    sc=score_array(y,pp,np.asarray(periods))
    for k in ['worst','dispersion','utility']:board[k]=sc[k]
    report=block_report(values,order,B=B)
    for k in ['lo','hi','n_eff','blocks']:board[k]=report[k]
    for k in ['UP','HIST','A5']:
        if k not in frame:continue
        rel=values-values[:,[frame.columns.get_loc(k)]]
        report=block_report(rel,order,B=B)
        for f in ['p','lo','hi']:board[f+'_'+k]=report[f]
        board['delta_'+k]=rel.mean(0)
    board.index.name='id'
    ks=[k for k in ['UP','HIST','A5'] if k in frame]
    if ks:
        board['p_joint']=board[['p_'+k for k in ks]].max(axis=1)
        board['p_adjusted']=(board.p_joint*len(frame.columns)).clip(upper=1.)
    return board

