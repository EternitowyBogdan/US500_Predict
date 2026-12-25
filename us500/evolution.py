"""Small, bounded grammar search inside one past training fold, never on future scores."""
import numpy as np
from .models import ridge_logit,scale

def apply_code(code,x):
    if isinstance(code,int):return x[:,code]
    op,l,r=code
    a=apply_code(l,x);b=apply_code(r,x)
    if op==0:z=a+b
    elif op==1:z=a-b
    elif op==2:z=a*b
    elif op==3:z=a/(1.+abs(b))
    elif op==4:z=np.tanh(a)*np.sign(b)
    else:z=np.minimum(a,b)
    return z.clip(-5,5)

def program(A,y,Q,params,seed):
    # Reward stable association in early, middle and late subperiods. No use of Q in selection.
    rng=np.random.default_rng(seed)
    pop=[int(i) for i in range(A.shape[1])]
    store={}
    groups=np.array_split(np.arange(len(y)),3)
    for gen in range(4):
        for j in range(36):
            a=pop[rng.integers(len(pop))]
            b=int(rng.integers(A.shape[1])) if rng.random()<.6 else pop[rng.integers(len(pop))]
            code=(int(rng.integers(6)),a,b)
            if code in store:continue
            val=apply_code(code,A)
            corrs=[(val[ix]@(y[ix]-y[ix].mean()))/len(ix)/(.01+val[ix].std()) for ix in groups]
            store[code]=abs(np.mean(corrs))-.35*np.std(corrs)-.0002*len(str(code))
        pop=sorted(store,key=store.get,reverse=True)[:12]
    kept=pop[:params.get('n',6)]
    blocks=[np.column_stack([apply_code(c,x) for c in kept]) for x in (A,Q)]
    a,b=scale(*blocks)
    return ridge_logit(np.c_[A,a],y,np.c_[Q,b],params.get('reg',.4))

