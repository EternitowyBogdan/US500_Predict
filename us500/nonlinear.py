"""Small-sample statistical, geometric, dynamic and probabilistic alternatives."""
import logging, math
import numpy as np
from scipy.special import expit,ndtr,logit,softmax,logsumexp
from scipy.spatial.distance import cdist
from .models import ridge_logit,scale
from .core import require

def log_prior(y):
    return logit((y.sum()+1.)/(len(y)+2.))

def smooth_rate(weights,y,base,shrink=15.):
    return (weights@y+base*shrink)/(weights.sum(axis=1)+shrink)

def probit(A,y,Q,penalty):
    x=np.c_[np.ones(len(A)),A]
    b=np.zeros(x.shape[1])
    R=np.eye(x.shape[1])*len(A)*penalty
    R[0,0]=1e-5
    for _ in range(8):
        s=np.clip(x@b,-4.,4.)
        q=ndtr(s)
        phi=np.exp(-.5*s**2)/np.sqrt(2*np.pi)
        fac=phi/(q*(1-q))
        b+=np.linalg.solve(x.T@(x*(phi*fac)[:,None])+R,x.T@(fac*(y-q))-R@b)
    return ndtr(np.c_[np.ones(len(Q)),Q]@b)

def state_filter(A,y,Q,decay):
    """Discounted dynamic Bayesian logit, assimilating realized training labels in order."""
    a=np.c_[np.ones(len(A)),A];q=np.c_[np.ones(len(Q)),Q]
    m=np.zeros(a.shape[1]);V=np.eye(len(m))*.12
    for f,t in zip(a,y):
        V/=decay
        u=V@f
        r=f@u
        p=expit(m@f)
        gain=u/(1+p*(1-p)*r)
        m+=gain*(t-p)
        V-=np.outer(gain,u)*p*(1-p)
        V=.5*(V+V.T)
    return expit((q@m)/np.sqrt(1+np.pi*np.sum((q@V)*q,axis=1).clip(min=0)/8))

def features(kind,A,Q,y,p,seed):
    n=A.shape[1]
    if kind=='pca':
        from sklearn.decomposition import PCA
        op=PCA(n_components=min(p.get('rank',7),n,len(A)-2),svd_solver='full')
        return scale(op.fit_transform(A),op.transform(Q))
    if kind=='clustercols':
        from sklearn.cluster import FeatureAgglomeration
        op=FeatureAgglomeration(n_clusters=min(p.get('rank',6),n))
        return scale(op.fit_transform(A),op.transform(Q))
    if kind=='gam':
        def f(a):
            return np.c_[a,np.abs(a),np.maximum(a-.8,0),np.maximum(-a-.8,0),np.tanh(a*1.6)]
        return scale(f(A),f(Q))
    if kind in ['symbolic','product']:
        # A bounded grammar of products, contrasts and signed minima, train-only screening.
        pairs=np.triu_indices(n,1)
        def f(x):
            z=x[:,pairs[0]]
            r=x[:,pairs[1]]
            if kind=='product':return z*r
            return np.c_[z*r,np.tanh(z)*r,z/(.6+abs(r)),np.sign(z*r)*np.minimum(abs(z),abs(r)),abs(z-r)]
        z,w=scale(f(A),f(Q))
        # Two-subperiod agreement protects against a single outlier.
        m=len(y)//2
        a=z[:m].T@(y[:m]-y[:m].mean())/m
        b=z[m:].T@(y[m:]-y[m:].mean())/(len(y)-m)
        best=np.argsort(-(a*b))[:min(10,len(a))]
        return np.c_[A,z[:,best]],np.c_[Q,w[:,best]]
    if kind=='screen':
        # Select a small number of uncorrelated columns, recomputed on each training fold.
        rank=np.argsort(-abs(A.T@(y-y.mean())))
        kept=[]
        for j in rank:
            if len(kept)==p.get('rank',12):break
            if len(kept) and abs(A[:,j]@A[:,kept]/len(A)).max()>.8:continue
            kept.append(j)
        return A[:,kept],Q[:,kept]
    if kind=='random_fourier':
        from numpy.random import default_rng
        rng=default_rng(seed)
        W=rng.normal(size=(n,p.get('rank',36)))/np.sqrt(n*.7)
        phase=rng.uniform(-np.pi,np.pi,W.shape[1])
        return scale(np.cos(A@W+phase),np.cos(Q@W+phase))
    raise KeyError(kind)

def regime_model(kind,A,y,Q,G,H,p,ti,qi,seed):
    n=p.get('states',3)
    if kind in ['kmeans','gmm','hidden','markov','stress']:
        if kind=='kmeans':
            from sklearn.cluster import KMeans
            km=KMeans(n_clusters=n,n_init=3,random_state=seed).fit(G)
            u=np.eye(n)[km.predict(G)];v=np.eye(n)[km.predict(H)]
        elif kind=='gmm':
            from sklearn.mixture import GaussianMixture
            z=GaussianMixture(n_components=n,covariance_type='diag',reg_covar=.12,max_iter=40,random_state=seed)
            z.fit(G);u=z.predict_proba(G);v=z.predict_proba(H)
        elif kind=='hidden':
            from hmmlearn.hmm import GaussianHMM
            logging.getLogger('hmmlearn.base').setLevel(logging.ERROR)
            z=GaussianHMM(n_components=n,covariance_type='diag',min_covar=.05,n_iter=20,random_state=seed)
            z.fit(G)
            # Model parameters only from training. No smoothed posterior on query sequences.
            trans=(z.transmat_+.001);trans/=trans.sum(axis=1,keepdims=True)
            var=np.maximum(z._covars_,.04)
            def update(obs,q):
                ll=-.5*np.sum(np.log(var)+(obs-z.means_)**2/var,axis=1)
                return softmax(ll+np.log(np.maximum(q,1e-10)))
            probs=[]
            state=z.startprob_
            for j,g in enumerate(G):
                if j:state=state@np.linalg.matrix_power(trans,int(ti[j]-ti[j-1]))
                state=update(g,state)
                probs.append(state)
            u=np.stack(probs)
            v=np.stack([update(h,state@np.linalg.matrix_power(trans,int(j-ti[-1]))) for h,j in zip(H,qi)])
        else:
            def group(x):return np.where(x[:,1]>.6,2,np.where(x[:,2]<-.3,0,1))
            train=group(G);test=group(H)
            u=np.eye(3)[train];v=np.eye(3)[test]
            if kind=='markov':
                counts=u[:-1].T@u[1:]+.75
                trans=counts/counts.sum(axis=1,keepdims=True)
                m=(u.T@y+12*y.mean())/(u.sum(axis=0)+12)
                return .55*(v@m)+.45*(v@trans@m)
        base=ridge_logit(A,y,Q,.20)
        pool=[]
        for j,w in enumerate(u.T):
            if w.sum()<50 or min(w@y,w@(1-y))<12:pool.append(base)
            else:
                local=ridge_logit(A,y,Q,.16,wt=w)
                pool.append(.75*local+.25*base)
        return (np.vstack(pool).T*v).sum(axis=1)
    raise KeyError(kind)

def statistical(s,A,y,Q,ti,qi,ret,context):
    p=s['params'];k=s['algo'];seed=int(s['seed']);n=len(A)
    reg=p.get('reg',.10)
    if k=='probit':return probit(A,y,Q,reg)
    if k=='dynlogit':return state_filter(A,y,Q,p.get('decay',.997))
    if k=='bayes':
        from sklearn.linear_model import BayesianRidge
        mdl=BayesianRidge(alpha_1=.1,lambda_1=.1).fit(A,2*y-1)
        mu,sd=mdl.predict(Q,return_std=True)
        return ndtr(mu/np.maximum(sd,.2))
    if k in ['lda','qda','nb']:
        if k=='lda':
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            est=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
        elif k=='qda':
            from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
            est=QuadraticDiscriminantAnalysis(reg_param=.8)
        else:
            from sklearn.naive_bayes import GaussianNB
            est=GaussianNB(var_smoothing=.05)
        prob=est.fit(A,y.astype(int)).predict_proba(Q)[:,1]
        return expit(.35*logit(np.clip(prob,.001,.999))+.65*log_prior(y))
    if k in ['elastic','lasso']:
        from sklearn.linear_model import LogisticRegression
        est=LogisticRegression(C=p.get('C',.09),penalty='elasticnet',l1_ratio=1. if k=='lasso' else .5,
              solver='saga',max_iter=900,random_state=seed,tol=2e-4)
        return est.fit(A,y).predict_proba(Q)[:,1]
    if k=='mlp':
        from sklearn.neural_network import MLPClassifier
        z=MLPClassifier(hidden_layer_sizes=(p.get('hidden',6),),alpha=p.get('alpha',12.),activation='tanh',
                solver='lbfgs',shuffle=False,random_state=seed,max_iter=150,tol=2.e-4)
        return z.fit(A,y).predict_proba(Q)[:,1]
    if k=='svm':
        from sklearn.svm import SVC
        # Avoid sklearn's random internal calibration folds.
        z=SVC(kernel=p.get('kernel','rbf'),C=p.get('C',.8),gamma='scale',probability=False)
        return expit(.45*z.fit(A,y).decision_function(Q))
    if k in ['knn','kernel','analog','cosine']:
        D=cdist(Q,A,'cosine' if k=='cosine' else 'sqeuclidean')
        D=np.nan_to_num(D,nan=1.)
        if k=='kernel':w=np.exp(-D/(2.*A.shape[1]))
        else:
            num=min(n,p.get('k',max(15,int(np.sqrt(n)*2))))
            loc=np.argpartition(D,num-1,axis=1)[:,:num]
            w=np.zeros_like(D);np.put_along_axis(w,loc,1.,axis=1)
            if k=='analog':
                scale0=np.maximum(.01,np.take_along_axis(D,loc,axis=1).mean(1,keepdims=True))
                w*=np.exp(-.7*D/scale0)*np.exp((ti[None,:]-ti[-1])/252)
        return smooth_rate(w,y,y.mean(),p.get('shrink',12.))
    if k=='gp':
        # Low-rank RBF Gaussian regression on the centered binary target.
        m=min(64,n);landmarks=A[np.linspace(0,n-1,m,dtype=int)]
        K=lambda a,b:np.exp(-cdist(a,b,'sqeuclidean')/(2.*A.shape[1]))
        F=K(A,landmarks)
        H=F.T@F+(.7*K(landmarks,landmarks)+np.eye(m)*.05)
        shift=K(Q,landmarks)@np.linalg.solve(H,F.T@(y-y.mean()))
        return expit(log_prior(y)+2*shift)
    if k in ['gam','pca','clustercols','random_fourier','product','symbolic','screen']:
        A,Q=features(k,A,Q,y,p,seed)
        return ridge_logit(A,y,Q,reg)
    if k=='weighted':
        w=2.**((ti-ti[-1])/p.get('half',63.))
        return ridge_logit(A,y,Q,reg,wt=w)
    if k=='robust_ret':
        # Forecast return sign via a regularized nonlinear expectation of winsorized returns.
        B=np.c_[np.ones(n),A];Z=np.c_[np.ones(len(Q)),Q]
        sc=np.median(abs(ret))+.1
        z=np.tanh(ret/sc)
        R=np.eye(B.shape[1])*reg*n;R[0,0]=0
        coef=np.linalg.solve(B.T@B+R,B.T@z)
        return expit(2*(Z@coef))
    if k in ['stress','markov','gmm','kmeans','hidden']:
        G,H=scale(*context)
        return regime_model(k,A,y,Q,G,H,p,ti,qi,seed)
    if k=='symbol_evo':
        from .evolution import program
        return program(A,y,Q,p,seed)
    raise ValueError('UNKNOWN_MODEL_'+k)

