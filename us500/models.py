"""Readouts fitted only on mature earlier labels. No filesystem, broker or network calls."""
import time, warnings, math
import numpy as np
from scipy.special import expit,ndtr,logit
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from .core import require,SEED
from .specs import RULE_INPUT

def scale(a,b):
    # Median imputation affects statistics only, never raw candles or labels.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(np.where(np.isfinite(a),a,np.nan),axis=0)
    med=np.where(np.isfinite(med),med,0.)
    A=np.where(np.isfinite(a),a,med)
    Q=np.where(np.isfinite(b),b,med)
    mu=A.mean(0)
    sd=A.std(0)
    sd=np.where(sd>1e-10,sd,1.)
    return np.clip((A-mu)/sd,-5,5),np.clip((Q-mu)/sd,-5,5)

def ridge_logit(A,y,Q,penalty=.05,balance=False,offset=False,wt=None,iterations=6):
    n=len(y)
    x=np.c_[np.ones(n),A]
    z=np.c_[np.ones(len(Q)),Q]
    weights=np.where(y>0,.5/max(y.mean(),1e-8),.5/max(1-y.mean(),1e-8)) if balance else np.ones(n)
    if wt is not None:weights*=wt/wt.mean()
    reg=np.eye(x.shape[1])*penalty*n
    reg[0,0]=1e-7
    coef=np.zeros(x.shape[1])
    for _ in range(iterations):
        p=expit(x@coef)
        step=np.linalg.solve(x.T@(x*(weights*p*(1-p))[:,None])+reg,x.T@(weights*(y-p))-reg@coef)
        coef+=step
        if abs(step).max()<1.e-7:break
    margin=z@coef
    return margin if offset else expit(margin)

def state_model(a,y,b,terminal=None,strength=20.):
    prior=y.mean()
    est=lambda v,base:(float(v.sum())+base*strength)/(len(v)+strength)
    out=np.full(len(b),prior)
    for k in np.unique(b[np.isfinite(b)]):
        ok=a==k
        p=est(y[ok],prior)
        if terminal is not None:
            e=terminal[ok]
            mask=np.isfinite(e)&(e>=0)
            w=np.bincount(e[mask].astype(int),minlength=4)+1
            by=np.array([est(y[ok][e==j],p) for j in range(4)])
            p=w@by/w.sum()
        out[b==k]=p
    return out

def fusion(a,y,b,fields,params):
    prefix='P' if fields[0].startswith('P') else ''
    d=np.array([q.startswith(prefix+'D22_') for q in fields])
    s=np.array([q.startswith(prefix+'S24_') for q in fields])
    def enc(arr):
        x=arr[:,d]
        codes=np.where(np.isfinite(x),x,-1).astype(int)
        bits=(codes[:,:,None]==np.arange(4)[None,None,:]).reshape(len(x),-1)
        return np.c_[bits,arr[:,~(s|d)]]
    long,test=scale(enc(a),enc(b))
    short,st=scale(a[:,~d],b[:,~d])
    up=ridge_logit(long,y,test,balance=True,offset=True,**params)
    dn=ridge_logit(short,1-y,st,balance=True,offset=True,**params)
    return expit((up-dn)/2)

def random_features(ix,seed,n=1):
    # Stable across prefix replays. Seed and session number are independent of labels.
    data=np.random.default_rng(seed).standard_normal((int(np.max(ix))+1,n))
    return data[ix]

def rule(k,s,a,y,b,ti,qi):
    if k=='UP':return np.ones(len(b))
    if k=='DOWN':return np.zeros(len(b))
    if k in ['HIST','ROLL']:return np.full(len(b),y.mean())
    if k in RULE_INPUT:
        sign=-1. if k in ('INV','MR','GAP_REV') else 1.
        z=b[:,0]*sign
        return np.where(np.isfinite(z)&(z!=0),(z>0).astype(float),y.mean())
    if k=='RANDOM':return (random_features(qi,s['seed']).ravel()>0).astype(float)
    if k=='NOISE':return ridge_logit(random_features(ti,s['seed'],12),y,random_features(qi,s['seed'],12))
    raise KeyError(k)

def forecast(s,a,y,b,fields,ti,qi,terminal=None,ret=None,context=None):
    k=s['algo'];p=s['params'].copy();key=s['id'];seed=int(s['seed'])
    n=len(y)
    require(n>10 and np.isfinite(y).all() and set(np.unique(y)).issubset({0,1}),'TRAIN_LABELS')
    if k=='rule':return rule(key,s,a,y,b,ti,qi)
    if min(y.sum(),n-y.sum())<3:return np.full(len(b),(y.sum()+.5)/(n+1))
    if k=='state':return state_model(a[:,0],y,b[:,0],terminal if s['group']=='A4' else None,**p)
    if k=='fusion':return fusion(a,y,b,fields,p)
    A,Q=scale(a,b)
    if k in ['pa','adagrad','dist','esn','invariant','rotated','drift','structured']:
        from .adaptive import adaptive
        return adaptive(s,A,y,Q,ti,qi,ret,fields)
    if k in ['asym','multitask','robust','bags','changepoint','bayes_mix']:
        from .refine import small_expert
        return small_expert(s,A,y,Q,ti,qi,ret,a)
    if k=='ridge_logit':return ridge_logit(A,y,Q,**p)
    if k=='logit':
        clf=LogisticRegression(C=p.get('C',1.),max_iter=1500,random_state=seed)
    elif k=='gb':
        clf=GradientBoostingClassifier(n_estimators=p.get('n',50),max_depth=p.get('depth',2),
                   learning_rate=p.get('lr',.05),min_samples_leaf=p.get('leaf',15),random_state=seed)
    elif k=='tree':clf=DecisionTreeClassifier(max_depth=p.get('depth',3),min_samples_leaf=p.get('leaf',25),random_state=seed)
    else:
        from .challengers import predict
        return predict(s,A,y,Q,ti,qi,ret,context)
    clf.fit(A,y.astype(int))
    return clf.predict_proba(Q)[:,1]

