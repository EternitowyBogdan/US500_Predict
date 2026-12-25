"""Additional robust readouts after identifying memory and extreme-move features in development."""
import numpy as np
from scipy.special import expit,logit
from .core import SEED
from .specs import spec
from .models import ridge_logit

def small_expert(s,A,y,Q,ti,qi,ret,raw):
    p=s['params']
    reg=p.get('reg',.10)
    k=s['algo']
    n=len(y);prior=(1+y.sum())/(n+2)
    if k=='asym':
        # Interpolate between equal day weights and class-balanced weights.
        alpha=p['alpha']
        wt=1-alpha+alpha*np.where(y>.5,.5/prior,.5/(1-prior))
        return ridge_logit(A,y,Q,reg,wt=wt)
    if k=='robust':
        # Huberize training covariates and cap score influence from days with extreme shocks.
        lim=p['lim']
        a=np.clip(A,-lim,lim)
        b=np.clip(Q,-lim,lim)
        wt=np.minimum(1.,(np.median(abs(ret))+.1)*lim/(abs(ret)+.1))
        return ridge_logit(a,y,b,reg,wt=wt)
    if k=='bags':
        # Deterministic subagging over blocks of five consecutive training sessions.
        rng=np.random.default_rng(s['seed'])
        groups=(ti-ti[0])//5
        pred=[]
        for i in range(14):
            take=rng.random(groups.max()+1)[groups]<.78
            if take.sum()<20 or len(np.unique(y[take]))<2:continue
            pr=ridge_logit(A[take],y[take],Q,reg)
            pred.append(pr)
        if not len(pred):return np.full(len(Q),prior)
        return np.mean(pred,axis=0)
    if k=='multitask':
        # Factor the daily sign into tail probability and conditional sign.
        barrier=np.median(abs(ret))*p['tail']
        heavy=abs(ret)>barrier
        if any(min(y[t].sum(),len(y[t])-y[t].sum())<7 for t in (heavy,~heavy)):
            return ridge_logit(A,y,Q,reg)
        ph=ridge_logit(A,heavy.astype(float),Q,reg)
        return (ph*ridge_logit(A[heavy],y[heavy],Q,reg)+
                 (1.-ph)*ridge_logit(A[~heavy],y[~heavy],Q,reg))
    if k=='changepoint':
        # Bayesian run length for the binary class rate with a constant hazard.
        h=p['hazard']
        prob=np.ones(1)
        su=np.array([0.])
        for i,t in enumerate(y):
            pp=(su+2)/(np.arange(len(prob))+4)
            post=prob*(pp if t>0 else 1.-pp)
            prob=np.r_[h*.5,(1.-h)*post]
            prob=prob/prob.sum()
            su=np.r_[0.,su+t]
        w=(np.cumsum(prob[::-1])[::-1][1:])[::-1]
        return ridge_logit(A,y,Q,reg,wt=.15+w)
    if k=='bayes_mix':
        # A regularization mixture estimated only from inner rolling scores.
        regs=[.01,.05,.25,1.25,6.25]
        loss=np.zeros(len(regs))
        for left,right in ((.5,.75),(.75,1.)):
            edge=int(n*left)
            tr=slice(0,edge-1);va=slice(edge,int(n*right))
            if edge<24 or min(sum(y[tr]),sum(1.-y[tr]))<4:continue
            # Refit location and scale from raw training covariates inside this smaller fit.
            from .models import scale
            a,b=scale(raw[tr],raw[va])
            for i,c in enumerate(regs):
                score=ridge_logit(a,y[tr],b,c)
                prob=np.where(y[va]>.5,score,1-score)
                loss[i]+=np.log(prob.clip(.005)).sum()
        probs=np.exp(.35*(loss-loss.max()))
        return probs@np.stack([ridge_logit(A,y,Q,c) for c in regs])/probs.sum()
    raise KeyError(k)

def tuned(series,folder,prior):
    if series!='robust':
        from .alignment import extras
        return extras(series)
    g=['PD19+E11','PD19+E11+S17','PD19+E11+onpot','E11','PD19','compact','stat','coreplus']
    params=[('asym',dict(alpha=.5,reg=.16)),('asym',dict(alpha=1.,reg=.16)),
            ('robust',dict(lim=1.5,reg=.06)),('bags',dict(reg=.12)),('multitask',dict(tail=1.,reg=.22)),
            ('multitask',dict(tail=1.7,reg=.22)),('changepoint',dict(hazard=.02,reg=.15)),
            ('bayes_mix',{})]
    specs=[]
    for j,key in enumerate(g):
        for i,(alg,par) in enumerate(params):
            for l,(w,step) in enumerate([(6,1),(12,1),(0,3)]):
                specs.append(spec(f'SAFE_{j:02d}_{i}_{l}',alg,key,w,step,family='Odporność · '+alg,**par))
    return specs,'Czy spadki są źle prognozowane z powodu niezrównoważonych klas, obserwacji skrajnych lub zmian reżimu?'

