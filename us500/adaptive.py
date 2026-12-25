"""Inner chronological optimization and genuinely different, bounded online learners."""
import numpy as np
from scipy.special import expit,ndtr,softmax,logit
from scipy.spatial.distance import cdist
from .specs import spec
from .models import scale,ridge_logit
from .core import require,SEED

def transform(A,names,param):
    p=np.asarray(param)
    w=np.array([np.exp(2*(p[2]-.5)) if k.startswith(('PD19','clock','phase')) else
                np.exp(2*(p[3]-.5)) if k.startswith(('E11','pot')) else 1. for k in names])
    return ((1.-p[4])*A+p[4]*np.tanh(A))*w

def structured(A,y,Q,ti,names,param):
    p=np.asarray(param)
    reg=np.exp(-5.+6.*p[0])
    halflife=np.exp(3.2+p[1]*4.3)
    weights=np.exp2((ti-ti[-1])/halflife)
    weights*=1.+p[5]*.6*(np.where(y>.5,.5/max(y.mean(),1e-8),.5/max(1-y.mean(),1e-8))-1.)
    return ridge_logit(transform(A,names,p),y,transform(Q,names,p),reg,wt=weights)

def online_mirror(A,y,Q,reg,mode):
    """Update from known labels exclusively. No look-ahead updates within a test block."""
    a=np.c_[np.ones(len(A)),A]
    x=np.c_[np.ones(len(Q)),Q]
    weights=np.zeros(a.shape[1]);total=np.zeros_like(weights)
    g2=np.ones_like(weights)
    for i,(u,v) in enumerate(zip(a,y)):
        p=expit(weights@u)
        if mode=='pa':
            m=(2*v-1.)
            change=min(.25,max(0.,1.-m*(weights@u))/(u@u+reg))
            weights*=.99;weights+=m*u*change
        else:
            delta=(p-v)*u+reg*weights
            delta[0]=(p-v)
            g2=.99*g2+delta*delta
            weights-=.18*delta/np.sqrt(g2+.001)
        total=.965*total+.035*weights
    return expit(x@total)

def dist_model(a,y,q,ret,par):
    """Distribution of returns tilted by a robust linear location estimate, residuals are empirical."""
    reg=par['reg'];n=len(y)
    scale_ret=np.median(abs(ret))+.1
    z=(ret/scale_ret).clip(-3,3)
    A=np.c_[np.ones(n),a];Q=np.c_[np.ones(len(q)),q]
    R=np.eye(A.shape[1])*n*reg;R[0,0]=1e-8
    b=np.linalg.solve(A.T@A+R,A.T@z)
    for _ in range(5):
        e=abs(z-A@b)
        wt=np.minimum(1.,par['band']/(e+.0001))
        b=np.linalg.solve(A.T@(wt[:,None]*A)+R,A.T@(z*wt))
    loc=Q@b;res=z-A@b
    return ndtr((loc[:,None]+res[None,:])/.28).mean(1)

def specialist(a,y,q,ti,qi,reg):
    """A fixed-size echo state on historical day vectors, continued in forward order."""
    rng=np.random.default_rng(SEED+22)
    n=20
    W=rng.normal(size=(n,n))
    W*=.85/max(abs(np.linalg.eigvals(W)))
    feed=rng.normal(size=(a.shape[1],n))/np.sqrt(a.shape[1])
    path=np.vstack([a,q])
    ts=np.r_[ti,qi]
    past=np.zeros(n);states=np.empty((len(path),n))
    for j,u in enumerate(path):
        if j:past*=.5**max(0,ts[j]-ts[j-1]-1)
        past=.35*past+.65*np.tanh(u@feed+past@W)
        states[j]=past
    m=len(a)
    A,Q=scale(states[:m],states[m:])
    return ridge_logit(np.c_[a,.55*A],y,np.c_[q,.55*Q],reg)

def adaptive(s,A,y,Q,ti,qi,ret,names):
    mode=s['algo'];par=s['params']
    if mode=='structured':return structured(A,y,Q,ti,names,par['point'])
    if mode in ['pa','adagrad']:return online_mirror(A,y,Q,par['reg'],mode)
    if mode=='dist':return dist_model(A,y,Q,ret,par)
    if mode=='esn':return specialist(A,y,Q,ti,qi,par['reg'])
    if mode=='invariant':
        # Reweight unstable slopes according to temporal variance of past subperiods only.
        parts=np.array_split(np.arange(len(y)),4)
        scores=np.stack([A[k].T@(y[k]-y[k].mean())/len(k) for k in parts])
        strength=np.abs(scores.mean(0))/(.03+scores.std(0))
        w=.15+np.tanh(strength)
        return ridge_logit(A*w,y,Q*w,par['reg'])
    if mode=='rotated':
        pred=[];rng=np.random.default_rng(s['seed'])
        for _ in range(12):
            Z=rng.normal(size=(A.shape[1],min(5,A.shape[1])))
            U=np.linalg.qr(Z,mode='reduced')[0]
            pred.append(ridge_logit(np.tanh(A@U),y,np.tanh(Q@U),par['reg']))
        return np.mean(pred,0)
    if mode=='drift':
        # Relevance weights use a separate reference population that ends in the training block.
        n=len(A);tail=max(20,n//5)
        lab=(np.arange(n)>=n-tail).astype(float)
        shift=ridge_logit(A,lab,A,.25,balance=True).clip(.2,.8)
        return ridge_logit(A,y,Q,par['reg'],wt=shift/(1.-shift))
    raise ValueError(mode)

def alternatives():
    algs=[('pa',dict(reg=.45)),('adagrad',dict(reg=.02)),('dist',dict(reg=.15,band=.45)),
          ('dist',dict(reg=.35,band=1.5)),('esn',dict(reg=.32)),('invariant',dict(reg=.12)),
          ('rotated',dict(reg=.15)),('drift',dict(reg=.2))]
    groups=['PD19+E11','PD19+E11+S17','rth','anchor','compact','five','macro','liq','stat','PD19+pot240q950+S17']
    result=[]
    for i,(k,par) in enumerate(algs):
        for j,g in enumerate(groups):
            for h,(w,step) in enumerate([(6,1),(12,1),(0,3)]):
                result.append(spec(f'ADP_{i}_{j}_{h}',k,g,w,step,family='Adaptacja · '+k,**par))
    return result,'Czy odporna estymacja rozkładu, pamięć rekurencyjna lub uczenie przyrostowe poprawiają rozpoznanie spadków?'

def expected_improvement(points,observed,rewards,count=8):
    # GP surrogate over fixed Sobol proposals. Isotropic Matern 3/2 and predictive noise.
    def kernel(x,z):
        r=cdist(x,z)*np.sqrt(3)/.65
        return (1.+r)*np.exp(-r)
    X=points[observed];Y=np.asarray(rewards)
    u=kernel(points,X)
    v=kernel(X,X)+np.eye(len(X))*.12
    B=np.linalg.solve(v,u.T)
    mu=(Y-Y.mean())@B
    sigma=np.sqrt((1.-(u*B.T).sum(1)).clip(.001))*max(.002,Y.std())
    gain=mu-(Y.max()-Y.mean())-.0005
    score=gain*ndtr(gain/sigma)+sigma*np.exp(-.5*(gain/sigma)**2)/np.sqrt(2*np.pi)
    score[observed]=-np.inf
    chosen=[]
    for j in range(count):
        take=int(np.argmax(score))
        chosen.append(take)
        score*=1.-np.exp(-cdist(points,points[[take]]).ravel()**2/.09)
        score[take]=-np.inf
    return chosen

def gp_proposals(round_no,previous,registry):
    from scipy.stats import qmc
    sites=qmc.Sobol(d=6,scramble=True,seed=SEED).random_base2(10)
    families=[('PD19+E11',6),('PD19+E11+S17',12),('PD19+E11+S17',6),('PD19+pot240q950+S17',6)]
    result=[]
    for j,(g,w) in enumerate(families):
        if round_no==0:
            keep=list(range(16))
        else:
            old=[k for k in registry if k.startswith(f'GPX_{j}_')]
            found=[int(k.split('_')[-1]) for k in old]
            require(len(old)==16+8*(round_no-1),'INCOMPLETE_SURROGATE')
            keep=expected_improvement(sites,found,previous.loc[old,'utility'].tolist(),count=8)
        for t in keep:
            result.append(spec(f'GPX_{j}_{t:04d}','structured',g,w,1,family='Optymalizacja GP',
                title=f'{g} · GP etap {round_no+1}',point=sites[t].tolist()))
    return result

