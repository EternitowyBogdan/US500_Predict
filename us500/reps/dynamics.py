"""28 state estimators, from nonlinear dynamics to symbolic text. Only past M5.
Each is a separate representation for the common out-of-sample learner.
The original specialized tools are neither imported nor executed.
"""
from collections import Counter
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

EPS=1e-8

def _hist(a,n):
    t=np.arange(len(a))[:,None]*n+a
    return np.bincount(t.ravel(),minlength=len(a)*n).reshape(-1,n)

def _H(count):
    p=count/np.maximum(count.sum(-1,keepdims=True),EPS)
    return -(p*np.log2(np.maximum(p,EPS))).sum(-1)

def _mean(values,w):
    return (values*w).sum(-1)/(w.sum(-1)+EPS)

def _strings(bits,tokens):
    # LZ78 parsing versus byte pair merges, both with local dictionaries.
    lz=[]; merges=[]
    for a,b in zip(bits,tokens):
        x=a.tobytes(); seen=set(); i=0; longest=0; last=0
        while i<len(x):
            j=i+1
            while j<=len(x) and x[i:j] in seen:j+=1
            if j<=len(x):
                seen.add(x[i:j])
                longest=max(longest,j-i)
            last=min(j,len(x))-i
            i=j
        lz.append((len(seen),longest,last))
        s=b.tobytes(); lens=[1]*4
        for code in range(4,9):
            pair=Counter(zip(s,s[1:])).most_common(1)[0][0]
            s=s.replace(bytes(pair),bytes([code]))
            lens.append(lens[pair[0]]+lens[pair[1]])
        merges.append((len(s),lens[s[-1]],len(set(s)),s.count(s[-1])))
    return np.array(lz),np.array(merges)

def _batch(r,range_,logp):
    out={}
    def emit(k,*a):out[f'D{k:02d}']=np.column_stack(a).astype('float64')
    n=len(r)
    ii=np.arange(n)
    # Scale by realised RMS of the available sequence, retaining drift sign.
    x=r/(np.sqrt(np.mean(r*r,axis=1,keepdims=True))+EPS)
    vec=windows(x,3,axis=1)
    query=vec[:,-1,:]
    X=vec[:,:-4,:]
    nxt=x[:,3:-3]
    dist=np.linalg.norm(X-query[:,None,:],axis=2)
    nn=np.argpartition(dist,3,axis=1)[:,:4]
    ds=np.take_along_axis(dist,nn,axis=1)
    y=np.take_along_axis(nxt,nn,axis=1)
    w=np.exp(-np.minimum(100,ds/(ds.min(1,keepdims=True)+EPS)))
    emit(1,_mean(y,w),_mean(y>0,w),ds.mean(1))
    w=np.exp(-2*dist/(dist.mean(1,keepdims=True)+EPS))
    aug=np.concatenate((np.ones((n,X.shape[1],1)),X-query[:,None,:]),axis=-1)
    lhs=(aug*w[:,:,None]).transpose(0,2,1)@aug
    rhs=aug.transpose(0,2,1)@(w*nxt)[:,:,None]
    coeff=np.linalg.solve(lhs+np.eye(4)*1.e-4,rhs).squeeze(-1)
    emit(2,coeff,np.linalg.norm(coeff[:,1:],axis=1))

    # Geometry of the recent attractor. Exclude temporally adjacent neighbours.
    u=vec[:,-35:,:]
    delta=np.abs(u[:,:,None,:]-u[:,None,:,:])
    d=np.sqrt((delta**2).sum(-1))
    pairs=np.abs(np.arange(32)[:,None]-np.arange(32))>3
    d0=d[:,:32,:32]
    neighbor=np.argmin(d0+1.e7*(~pairs),axis=2)
    logd=np.stack([np.log(d[ii[:,None],np.arange(32)+j,neighbor+j]+1.e-5) for j in range(4)],axis=2)
    growth=logd@np.array([-.3,-.1,.1,.3])
    emit(3,growth.mean(1),growth.std(1),(growth>0).mean(1))
    dp=d0[:,pairs]
    corr=np.stack([(dp<rad).mean(1) for rad in (.4,.8,1.6)],axis=1)
    slopes=np.diff(np.log2(corr+1/dp.shape[1]),axis=1)
    emit(4,slopes.mean(1),slopes[:,0]-slopes[:,1],corr[:,1])
    ratios=[]
    for j in [1,2]:
        dd=np.linalg.norm(delta[:,:32,:32,:j],axis=3)
        idx=np.argmin(dd+1.e7*(~pairs),axis=2)
        small=dd[ii[:,None],np.arange(32),idx]
        extra=delta[ii[:,None],np.arange(32),idx,j]
        ratios.append((extra>10*(small+EPS)).mean(1))
    emit(5,*ratios)
    ok=~np.eye(35,dtype=bool)
    match=delta<.25
    a=(match[:,:,:,0]&match[:,:,:,1])&ok
    c2=a.sum((1,2));c3=(a&match[:,:,:,2]).sum((1,2))
    emit(6,-np.log((c3+1)/(c2+1)),c2/(35*34))

    # Hurst R/S and detrended fluctuation analysis use different scale statistics.
    rs=[];fluct=[]
    for scale in [8,16,32,64]:
        q=x.reshape(n,-1,scale)
        walk=(q-q.mean(-1,keepdims=True)).cumsum(-1)
        rs.append((np.ptp(walk,axis=-1)/(q.std(-1)+EPS)).mean(-1))
        tt=np.arange(scale)-.5*(scale-1)
        residual=walk-walk.mean(-1,keepdims=True)-((walk@tt)/(tt@tt))[:,:,None]*tt
        fluct.append(np.sqrt((residual**2).mean((1,2))))
    for k,m in [(7,rs),(27,fluct)]:
        curve=np.log2(np.stack(m,axis=1)+EPS)
        emit(k,curve@np.array([-.3,-.1,.1,.3]),curve[:,3]-curve[:,2]-curve[:,1]+curve[:,0])

    # Recurrence line structures, synchronous recurrence, graph transitivity.
    R=(d<.8)&ok
    diag=R[:,1:,1:]&R[:,:-1,:-1]
    supported=np.zeros_like(R)
    supported[:,1:,1:]|=diag
    supported[:,:-1,:-1]|=diag
    den=R.sum((1,2))+EPS
    emit(8,R.mean((1,2)),supported.sum((1,2))/den,
         (R[:,1:]&R[:,:-1]).sum((1,2))/den)
    v=range_[:,-35:]
    V=(np.abs(v[:,:,None]-v[:,None,:])<.4*(v.std(1)[:,None,None]+EPS))&ok
    joint=V&R
    emit(9,joint.mean((1,2)),joint.sum((1,2))/den,
         joint[:,-1].sum(1)/(V[:,-1].sum(1)+EPS))
    A=R.astype(float)
    deg=A.sum(-1); tri=((A@A)*A).sum(-1)
    local=tri/(deg*(deg-1)+EPS)
    emit(10,local.mean(1),local[:,-1],deg[:,-1]-deg.mean(1),tri.sum(1)/((deg*(deg-1)).sum(1)+EPS))

    # Horizontal visibility, with the last point seen from the past only.
    v=logp[:,-24:]
    degree=np.zeros_like(v)
    for lag in range(1,24):
        seen=np.ones_like(v[:,:-1],dtype=bool) if lag==1 else np.minimum(v[:,:-lag],v[:,lag:])>tall
        degree[:,:-lag]+=seen
        degree[:,lag:]+=seen
        if lag==1:tall=v[:,1:-1]
        elif lag<23:tall=np.maximum(tall[:,:-1],v[:,lag:-1])
    emit(11,degree[:,-1],degree.mean(1),degree.std(1),degree.max(1))

    # 4-bin transition field as an image. Compute direction and block texture.
    tok=(x[:,-32:,None]>np.quantile(x[:,-32:],[.25,.5,.75],axis=1).T[:,None,:]).sum(2)
    C=_hist(tok[:,:-1]*4+tok[:,1:],16).reshape(n,4,4)
    T=C/(C.sum(-1,keepdims=True)+EPS)
    image=T[ii[:,None,None],tok[:,:,None],tok[:,None,:]]
    emit(12,image[:,:16,16:].mean((1,2))-image[:,16:,:16].mean((1,2)),
         np.abs(np.diff(image,axis=1)).mean((1,2)),image[:,-1,:].mean(1),image.std((1,2)))

    # Ordinal motifs from rank order of triples of consecutive closes.
    a,b,c=np.moveaxis(windows(logp[:,-66:],3,axis=1),2,0)
    # Lehmer rank. Ties are resolved by earlier occurrence.
    s=2*((a>b).astype(int)+(a>c).astype(int))+(b>c).astype(int)
    C=_hist(6*s[:,:-1]+s[:,1:],36).reshape(n,6,6)
    u=C[ii,s[:,-1]]
    emit(13,_H(u),(u>0).sum(1),_mean(np.array([1,0,1,0,1,0]),u),
         np.abs(C-C.transpose(0,2,1)).sum((1,2))/126)
    P=_hist(s,6)/64
    H=_H(P); js=_H((P+1/6)/2)-.5*H-.5*np.log2(6)
    emit(14,H/np.log2(6),H*js/np.log2(6),(P==0).sum(1))

    # Binary symbolic information measures.
    sign=(x>0).astype(int)
    z=(range_[:,1:]>range_[:,:-1]).astype(int)
    prev=sign[:,1:-1];dest=sign[:,2:]
    src=z[:,:-1]
    def entropy(t,m):return _H(_hist(t,m))
    def te(a,b,c):
        return entropy(a*2+b,4)+entropy(b*2+c,4)-entropy(b,2)-entropy(a*4+b*2+c,8)
    forward=te(src,prev,dest)
    reverse=te(prev,src,z[:,1:])
    emit(15,forward,reverse)
    mi=[]
    for lag in [1,3,6,12]:
        a=sign[:,:-lag];b=sign[:,lag:]
        mi.append(entropy(a,2)+entropy(b,2)-entropy(a*2+b,4))
    m=np.stack(mi,axis=1)
    best=np.array([1,3,6,12])[m.argmax(1)]
    emit(16,m,m.max(1)*(sign[ii,-best]*2-1))
    tok=np.digitize(x,[-.8,0,.8])
    a=_hist(tok[:,:-32],4)/96
    b=_hist(tok[:,-32:],4)/32
    shift=np.sqrt(np.maximum(_H((a+b)/2)-.5*(_H(a)+_H(b)),0))
    emit(17,shift,shift*np.sign((b-a)@np.array([-2,-1,1,2])))
    lz,merges=_strings(sign[:,-64:].astype(np.uint8),tok[:,-64:].astype(np.uint8))
    emit(18,lz); emit(21,merges)
    context=4*sign[:,:-3]+2*sign[:,1:-2]+sign[:,2:-1]
    nextbit=sign[:,3:]
    pairs=2*context+nextbit
    info=entropy(context,8)+entropy(nextbit,2)-entropy(pairs,16)
    joint=_hist(pairs,16)
    local=np.log2((joint[ii,pairs[:,-1]]*125)/(_hist(context,8)[ii,context[:,-1]]*_hist(nextbit,2)[ii,nextbit[:,-1]]))
    emit(19,info,local,local*(nextbit[:,-1]*2-1))

    # Interpolated Kneser-Ney bigram model with absolute discount .75.
    C=_hist(tok[:,:-1]*4+tok[:,1:],16).reshape(n,4,4)
    p0=(C>0).sum(1)/(C>0).sum((1,2))[:,None]
    count=C[ii,tok[:,-1]]
    prob=(np.maximum(0,count-.75)+.75*(count>0).sum(1)[:,None]*p0)/np.maximum(1,count.sum(1)[:,None])
    prob=np.where(count.sum(1)[:,None]>0,prob,p0)
    emit(20,prob[:,1:],_H(prob))
    segment=logp[:,-24:]
    norm=(segment-segment.mean(1,keepdims=True))/(segment.std(1,keepdims=True)+EPS)
    word=np.digitize(norm.reshape(n,6,4).mean(-1),[-.67449,0,.67449])
    emit(22,word)

    # Align recent 6-bar motifs with 12 non-overlapping historical exemplars.
    hist=x[:,-90:-6].reshape(n,12,7)
    a=hist[:,:,:6]; b=x[:,None,-6:]
    for k in [23,25]:
        D=np.full((n,12,7,7),np.inf)
        D[:,:,0,0]=0
        if k==23:
            D[:,:,0,:]=np.arange(7)
            D[:,:,:,0]=np.arange(7)
        for t in range(1,7):
            for s in range(1,7):
                cost=(a[:,:,t-1]>0)!=(b[:,:,s-1]>0) if k==23 else (a[:,:,t-1]-b[:,:,s-1])**2
                add=int(k==23)
                D[:,:,t,s]=np.minimum(np.minimum(D[:,:,t-1,s],D[:,:,t,s-1])+add,D[:,:,t-1,s-1]+cost)
        d=D[:,:,6,6]
        if k==25:d=np.sqrt(d)
        w=d==d.min(1,keepdims=True)
        emit(k,d.min(1),_mean(hist[:,:,6],w),d.mean(1)-d.min(1))
    # Causal (left) matrix profile value at the rightmost subsequence.
    v=windows(x,12,axis=1)
    v=(v-v.mean(-1,keepdims=True))/(v.std(-1,keepdims=True)+EPS)
    d=np.sqrt(((v[:,:-13]-v[:,-1:])**2).sum(2))
    near=d.argmin(1)
    emit(24,d.min(1),x[ii,near+12],(len(v[0])-1-near)/116)

    # TextRank on co-occurrences of ordinal motifs within two token steps.
    a,b,c=np.moveaxis(windows(logp[:,-66:],3,axis=1),2,0)
    s=2*((a>b).astype(int)+(a>c).astype(int))+(b>c).astype(int)
    C=sum(_hist(s[:,:-l]*6+s[:,l:],36) for l in [1,2]).reshape(n,6,6)
    A=C+C.transpose(0,2,1)
    P=A/np.maximum(A.sum(2,keepdims=True),1)
    P=np.where(A.sum(2,keepdims=True)==0,1/6,P)
    rank=np.full((n,1,6),1/6)
    for _ in range(12):rank=.15/6+.85*(rank@P)
    emit(26,rank[:,0,1:],rank[ii,0,s[:,-1]])
    # BDS dependence residuals, not an asymptotic significance test.
    d=np.abs(x[:,-32:,None]-x[:,None,-32:])<.75*x.std(1)[:,None,None]
    d&=~np.eye(32,dtype=bool)
    one=d.sum((1,2))/(32*31)
    pair=d[:,:-1,:-1]&d[:,1:,1:]
    two=pair.sum((1,2))/(31*30)
    triple=pair[:,:-1,:-1]&pair[:,1:,1:]
    three=triple.sum((1,2))/(30*29)
    emit(28,two-one**2,three-one**3)
    return out

def make(f,rows_needed=None):
    """Output at index t uses closes t−128…t. Incomplete histories are neutral."""
    prices=f[['close','high','low']].to_numpy(dtype=float)
    p=np.log(prices[:,0])
    r=np.r_[np.nan,np.diff(p)]
    span=np.log(prices[:,1]/prices[:,2])
    if len(f)<129:return {k:np.zeros((len(f),v.shape[1])) for k,v in _batch(*[np.zeros((1,128))]*3).items()}
    mat=[windows(v[1:],128) for v in (r,span,p)]
    idx=np.flatnonzero(np.isfinite(mat[0]).all(1)&np.isfinite(mat[1]).all(1))
    if rows_needed is not None:idx=idx[np.isin(idx+128,rows_needed)]
    if not len(idx):return {k:np.zeros((len(f),v.shape[1])) for k,v in _batch(*[np.zeros((1,128))]*3).items()}
    result={}
    for i in range(0,len(idx),384):
        s=idx[i:i+384]
        for k,v in _batch(*(a[s] for a in mat)).items():
            if k not in result:result[k]=np.zeros((len(f),v.shape[1]))
            result[k][s+128]=v
    return dict(sorted(result.items()))
