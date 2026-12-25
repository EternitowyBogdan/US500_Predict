"""Transparent coefficients and an independent forecasting replay. No unpickling."""
from pathlib import Path
import math,warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from .core import require,SEED,now,save,read,digest
from .walk import Sample

def roots(reg,key):
    s=reg[key]
    return (s['group'],s) if s['family']=='Kalibracja' else (key,None)

def legal(reg,key):
    k,cal=roots(reg,key)
    return (not cal or cal['algo']=='magnitude') and (reg[k]['algo'] in ['structured','ridge_logit'])

def transform_fit(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(np.where(np.isfinite(a),a,np.nan),axis=0)
    med[~np.isfinite(med)]=0.
    x=np.where(np.isfinite(a),a,med)
    mu=x.mean(axis=0)
    sd=x.std(axis=0);sd[sd<=1e-10]=1.
    return dict(median=med.tolist(),mean=mu.tolist(),sd=sd.tolist())

def design(fit,a):
    a=np.asarray(a,dtype=float)
    tr=fit['scale']
    x=np.where(np.isfinite(a),a,np.asarray(tr['median']))
    z=((x-np.asarray(tr['mean']))/np.asarray(tr['sd'])).clip(-5.,5.)
    h=fit['nonlinearity']
    z=np.asarray(fit['weights'])*((1.-h)*z+h*np.tanh(z))
    return np.column_stack([np.ones(len(z)),z])

def fit_logistic(a,y,order,names,formula):
    params=formula['params']
    h=0.;reg=float(params.get('penalty',.05))
    w=np.ones(len(y))
    cols=np.ones(len(names))
    if formula['algo']=='structured':
        u=params['point']
        h=u[4]
        reg=math.exp(-5.+6.*u[0])
        life=math.exp(3.2+4.3*u[1])
        w=np.exp2((order-order[-1])/life)
        w*=1.+.6*u[5]*(np.where(y>.5,.5/max(y.mean(),1e-8),.5/max(1-y.mean(),1e-8))-1.)
        w/=w.mean()
        for j,k in enumerate(names):
            if k.startswith(('PD19','clock','phase')):cols[j]=math.exp(2.*u[2]-1.)
            if k.startswith(('E11','pot')):cols[j]=math.exp(2.*u[3]-1.)
    else:require(formula['algo']=='ridge_logit' and set(params.keys()).issubset({'penalty'}),'UNSUPPORTED_LOGIT')
    fit=dict(scale=transform_fit(a),fields=list(names),weights=cols.tolist(),nonlinearity=h,penalty=reg)
    X=design(fit,a)
    beta=np.zeros(X.shape[1])
    pen=np.full(len(beta),reg*len(y));pen[0]=1e-7
    for _ in range(6):
        eta=expit(X@beta)
        grad=X.T@(w*(eta-y))+pen*beta
        curvature=X.T@((eta*(1.-eta)*w)[:,None]*X)
        curvature.flat[::len(beta)+1]+=pen
        move=np.linalg.solve(curvature,grad)
        beta-=move
        if abs(move).max()<1.e-7:break
    fit['beta']=beta.tolist()
    return fit

def confidence_fit(p,y):
    correct=((p>=.5)==y).astype(float)
    return fit_logistic(abs(p.clip(.005,.995)-.5)[:,None],correct,np.arange(len(y)),['abs_edge'],
                        {'algo':'ridge_logit','params':{'penalty':.10}})

def raw_prob(fit,data):
    return expit(design(fit,data)@np.asarray(fit['beta']))

def probability(model,data):
    base=raw_prob(model['model'],data)
    if not model['cal']:return base
    strength=raw_prob(model['cal'],abs(base.clip(.005,.995)-.5)[:,None]).clip(.500001,.97)
    return np.where(base>=.5,strength,1.-strength)

def month_bundle(d,reg,key,base_preds,idx):
    require(legal(reg,key),'UNSUPPORTED_SERIALIZATION')
    k,cal=roots(reg,key)
    cfg=reg[k];w=cfg['window'];step=cfg['step']
    t,q=next((t,q) for t,q in d.folds(w,step) if idx in q)
    require(min((d.sign[t]>0).sum(),(d.sign[t]<0).sum())>=3,'ONE_CLASS')
    fields,names=d.fields(cfg['group'])
    fit=fit_logistic(d.mat[np.ix_(t,fields)],(d.sign[t]>0).astype(float),d.ord[t],names,cfg)
    calibration=None;used=[]
    if cal:
        ct,cq=next((s,z) for s,z in d.folds(cal['window'],cal['step']) if idx in z)
        used=ct[d.ix[ct]>='2022-01-01']
        if len(used)>=75:
            require(np.isfinite(base_preds[used]).all(),'CALIBRATION_COVERAGE')
            calibration=confidence_fit(base_preds[used],(d.sign[used]>0).astype(float))
    return dict(id=key,source=k,n=len(t),model=fit,cal=calibration,training_start=str(d.ix[t[0]].date()),
        training_last=str(d.ix[t[-1]].date()),predict_month=str(d.ix[idx].to_period('M')),
        cal_n=len(used),cal_last=str(d.ix[used[-1]].date()) if len(used) else None,
        first_fit_date=str(d.ix[q[0]].date()),train_ord_last=int(d.ord[t[-1]]),
        first_ord=int(d.ord[q[0]]),asset='USA500IDXUSD',live=False)

def replay(d,reg,key,expected=None,start='2023-01-01',base=False):
    """No query block is given to a training routine. Every returned fit uses only closed labels."""
    k,_=roots(reg,key)
    require(legal(reg,key),'UNSUPPORTED_SERIALIZATION')
    out=np.full(len(d.ix),np.nan)
    raw=np.full(len(d.ix),np.nan)
    states={}
    fields,names=d.fields(reg[k]['group'])
    for _,q in d.folds(0,1):
        month=month_bundle(d,reg,key,raw,q[0])
        x=d.mat[np.ix_(q,fields)]
        raw[q]=raw_prob(month['model'],x)
        out[q]=probability(month,x)
        if d.ix[q[-1]]>=pd.Timestamp(start):states[month['predict_month']]=month
    if expected is not None:
        valid=d.ix>=pd.Timestamp(start)
        np.testing.assert_allclose(out[valid],np.asarray(expected)[valid],rtol=0.,atol=2.e-10)
    if base:return out,states,raw
    return out,states

def attribution(d,reg,key,models,expected,start='2023-01-01',stop='2025-12-31',reps=25):
    """Replace one descriptor or a family with values from an earlier training day.
    Sampling the same earlier row for a whole family preserves within-family dependence.
    """
    sp=reg[roots(reg,key)[0]]
    idx,names=d.fields(sp['group'])
    groups={v:[i] for i,v in enumerate(names)}
    for j,k in enumerate(names):groups.setdefault(k.split('_')[0],[]).append(j)
    dates=(d.ix>=start)&(d.ix<=stop)&d.labels
    yy=d.sign[dates]
    orig=np.asarray(expected)[dates]
    accuracy=np.mean(np.where(orig>=.5,1,-1)==yy)
    brier=np.mean((orig-(yy>0))**2)
    arr=[]
    rows=[]
    for _,q in d.folds(0,1):
        q=q[dates[q]]
        if not len(q):continue
        model=models[str(d.ix[q[0]].to_period('M'))]
        t=np.flatnonzero((d.ix>=model['training_start'])&(d.ix<=model['training_last'])&d.labels&(d.sign!=0))
        rng=np.random.default_rng(SEED+int(q[0]))
        draws=rng.choice(t,size=len(q)*reps)
        baseline=d.mat[np.ix_(q,idx)]
        influence=design(model['model'],baseline)[:,1:]*np.asarray(model['model']['beta'])[None,1:]
        arr.append(pd.DataFrame(influence,columns=names,index=d.ix[q]))
        prob=[]
        for name,cols in groups.items():
            current=np.tile(baseline,(reps,1))
            current[:,cols]=d.mat[np.ix_(draws,idx[cols])]
            prob.append(probability(model,current).reshape(reps,-1))
        rows.append(np.stack(prob))
    imp=pd.concat(arr)
    forecasts=np.concatenate(rows,axis=2)
    bs=np.mean((forecasts-(yy[None,None,:]>0))**2,axis=2)
    acc=np.mean(np.where(forecasts>=.5,1,-1)==yy[None,None,:],axis=2)
    result=pd.DataFrame(dict(feature=list(groups),n=len(yy),loss_accuracy=accuracy-acc.mean(1),
        sd_accuracy=acc.std(1),increase_brier=bs.mean(1)-brier,
        avg_abs_logit=[np.abs(imp.iloc[:,idx].sum(axis=1)).mean() for idx in groups.values()]))
    return result.sort_values('loss_accuracy',ascending=False),imp

if __name__=='__main__':
    import sys
    folder,meta,out=map(Path,sys.argv[1:4])
    d=Sample.development(folder)
    reg=read(meta/'specs.json')
    p=pd.read_parquet(meta/'OOF.parquet')
    key=pd.read_csv(meta/'leaderboard.csv',index_col=0).index[0]
    out.mkdir(exist_ok=False,parents=True)
    preds,states=replay(d,reg,key,p[key])
    save(out/'model.json',states)
    f,imp=attribution(d,reg,key,states,p[key])
    f.to_csv(out/'importance.csv',index=False)
    imp.to_parquet(out/'local.parquet')
    print(key,len(states),np.nanmax(abs(preds-p[key])),f.round(4).head(8).to_string(index=False))

