"""Finite-memory adaptations from robotics, congestion control and quality engineering."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import softmax

def fatigue(x):
    # Four-point rainflow: opposing inner segments which close, plus residue.
    peaks=x[1:-1][np.diff(np.sign(np.diff(x)))!=0]
    stack=[];energy=0.;n=0
    for v in [x[0],*peaks,x[-1]]:
        stack.append(v)
        while len(stack)>=4:
            a,b,c,d=stack[-4:]
            if abs(c-b)>min(abs(b-a),abs(d-c)):break
            energy+=abs(b-c)**3
            n+=1
            del stack[-3:-1]
    return np.cbrt(energy),n,stack[-1]-stack[-2],max(stack)-min(stack)

def make(f):
    n=len(f); rng=np.random.default_rng(1287)
    Z=lambda:np.zeros(n)
    out={}
    def emit(*values):
        key='T%02d'%(len(out)+1)
        out[key]=np.column_stack(values).astype(float)
    def w(x,k):return sliding_window_view(np.pad(x,(k-1,0)),k)
    p=np.log(f.close.to_numpy())
    # All results with incomplete trailing histories are discarded below.
    r=np.nan_to_num(np.diff(p,prepend=p[0]))*1e4
    a=w(r,64)
    sd=np.maximum(a.std(axis=1),.01)
    u=np.clip(w(r,32)/sd[:,None],-6,6)
    H=np.nan_to_num(np.log(f.high/f.low).to_numpy())*1e4
    amp=w(H,32)/sd[:,None]
    x=np.cumsum(u,axis=1);last=x[:,-1];vel=u[:,-1]
    # Constant-velocity Kalman filter.
    m=np.zeros((n,2));P=np.eye(2);F=np.array([[1.,1.],[0,1.]])
    for y in x.T:
        P=F@P@F.T+np.diag([.04,.015])
        g=P[:,0]/(P[0,0]+1)
        m=m@F.T
        err=y-m[:,0];m+=err[:,None]*g
        P=P-np.outer(g,P[0])
    emit(m[:,1],err,last-m[:,0])
    # Interacting two-mode damped motion, reduced covariance.
    P=np.array([[.95,.05],[.1,.9]])
    pr=np.full((n,2),.5);dr=np.zeros((n,2))
    for y in u.T:
        prior=pr@P
        pred=((pr*dr)@P)/prior*np.array([.88,-.25])
        v=np.array([.72,1.7])
        pr=softmax(np.log(prior)-.5*((pred-y[:,None])**2/v+np.log(v)),axis=1)
        dr=pred+np.array([.21,.68])*(y[:,None]-pred)
    emit(pr[:,0],*dr.T,(pr*dr).sum(axis=1))
    # Deterministic common random numbers, systematic resampling of drift hypotheses.
    q=np.zeros((n,16))
    for y in u[:,-16:].T:
        q=.83*q+rng.normal(0,.35,(1,16))
        weights=softmax(-.8*(q-y[:,None])**2,axis=1)
        # Sorted thresholds with shared offset, flattened search within each CDF.
        shift=2*np.arange(n)[:,None]
        cdf=weights.cumsum(axis=1)+shift
        loc=np.searchsorted(cdf.ravel(),shift+(np.arange(16)+rng.random())/16)
        q=q.ravel()[loc]
    emit(q.mean(axis=1),q.std(axis=1),weights.max(axis=1))
    m=Z();drift=Z()
    meas=[w(np.nan_to_num(1e4*(np.log(f[k].to_numpy())-p)),16)/sd[:,None] for k in ('open','high','low','close')]
    for j in range(16):
        pred=m+drift
        d=np.stack([x[:,j+16]+v[:,j]-pred for v in meas],axis=1)
        weights=np.exp(-.3*d*d)
        total=weights.sum(axis=1)+.15
        inc=(weights*d).sum(axis=1)/total
        m=pred+inc;drift=.65*drift+.25*inc
    emit(last-m,drift,inc,.15/total)
    mu=x[:,-16:].mean(axis=1);err=mu-last
    accum=(x[:,-16:].mean(axis=1)[:,None]-x[:,-8:]).sum(axis=1)
    emit(.5*err+.06*accum-.22*vel,accum,np.sign(err)*np.sign(vel))
    a=x[:,:-1];t=np.arange(-15.,16.)
    slope=(a@t)/np.dot(t,t)
    cross=a.mean(axis=1)+16*slope-last
    angle=np.arctan(vel)-np.arctan(slope)
    emit(-angle+np.arctan2(cross,abs(vel)+.5),cross,angle)
    goal=a.mean(axis=1)+24*slope-last
    radius=np.sqrt(goal**2+64)
    alpha=np.arctan2(goal,8)-np.arctan(vel)
    emit(2*np.sin(alpha)/radius,alpha,np.cos(alpha)*radius)
    ceiling=a.max(axis=1)+1;floor=a.min(axis=1)-1
    trial=np.clip(vel[:,None]+np.linspace(-1.,1.,9),-2,2)
    distance=np.where(trial>0,(ceiling-last)[:,None],(last-floor)[:,None])
    clearance=distance-2*abs(trial)-trial**2/2
    score=np.minimum(clearance,0)-abs(trial-slope[:,None])+.35*abs(trial)
    best=score.argmax(axis=1)
    emit(trial[np.arange(n),best],score.max(axis=1),(clearance>=0).mean(axis=1))
    force=lambda v:1/(.4+np.abs(v))**2
    pot=force(last-floor)-force(ceiling-last)
    emit(pot+.15*err,pot,force(last-floor)+force(ceiling-last))
    B=np.array([[.5],[1.]])
    matrix=np.diag([1.,.15]);P=matrix.copy()
    for _ in range(8):
        gain=np.linalg.solve(1+B.T@P@B,B.T@P@F)
        P=matrix+F.T@P@(F-B@gain)
    state=np.c_[-err,vel]
    emit(-(state@gain.T).ravel(),np.sum(state*(state@P),axis=1))
    surface=u+.45*(x-mu[:,None])
    emit(np.sign(surface[:,-1]),np.tanh(surface[:,-1]*4),np.sum(np.diff(np.sign(surface),axis=1)!=0,axis=1))
    # Queue-based transformations. All queues reset at the start of the window.
    tokens=Z()+3;excess=Z()+2;loss=Z()
    for y in u.T:
        extra=np.maximum(tokens+.65-3,0)
        tokens=np.minimum(tokens+.65,3);excess=np.minimum(excess+extra,2)
        use=abs(y);norm=use<=tokens;other=(~norm)&(use<=excess)
        tokens-=norm*use;excess-=other*use
        loss+=y*(~(norm|other))
    emit(tokens,excess,loss)
    window=np.full((n,2),2.)
    for y in u.T:
        window=np.where(y[:,None]*np.array([1,-1])>0,window+1/window,np.maximum(1,window*.5))
    emit(*window.T,window[:,0]-window[:,1])
    size=Z()+3;peak=size.copy();age=Z()
    for y in u.T:
        event=abs(y)>1.5
        peak=np.where(event,size,peak);age=np.where(event,0,age+1)
        size=np.maximum(1,peak+.04*(age-np.cbrt(.3*peak/.04))**3)
    emit(np.log(size),np.log(peak),age)
    mean=Z()+3;dev=Z()+1;age=Z()
    for y in u.T:
        age+=1;event=abs(y)>1
        dev=np.where(event,.75*dev+.25*abs(age-mean),dev)
        mean=np.where(event,.875*mean+.125*age,mean)
        age=np.where(event,0,age)
    emit(mean,dev,age-mean-4*dev)
    q=Z();smooth=Z();shed=Z()
    for y in u.T:
        smooth=.8*smooth+.2*q
        drop=np.clip((smooth-.5)/3,0,1)
        q=np.maximum(0,q+abs(y)*(1-drop)-.55);shed+=drop*y
    emit(q,smooth,shed)
    q=Z();ages=[];age=Z()
    for y in u.T:
        q=np.maximum(0,q+abs(y)-.67);age=np.where(q>0,age+1,0);ages.append(age)
    minimum=np.min(ages[-8:],axis=0)
    emit(minimum,np.maximum(minimum-4,0),age)
    # Deficit round robin, indivisible packets represented by rounded price changes.
    credit=np.zeros((n,2));debt=credit.copy();flow=credit.copy()
    for i,y in enumerate(u.T):
        arrivals=np.maximum(0,y[:,None]*np.array([1,-1]))
        debt+=np.ceil(arrivals*2)
        lane=i%2;credit[:,lane]+=1
        served=np.where(credit[:,lane]>=debt[:,lane],debt[:,lane],0)
        debt[:,lane]-=served;credit[:,lane]-=served
        credit[debt==0]=0
        flow+=arrivals
        primary=np.minimum(flow,.325)
        flow-=primary;flow=np.maximum(0,flow-(.65-primary.sum(axis=1))[:,None])
    emit(*credit.T,*debt.T)
    emit(*flow.T,flow[:,0]-flow[:,1])
    interval=Z()+1;t=Z();cnt=Z();tx=Z();sg=Z()
    for y in u.T:
        reset=(y*sg<0)&(abs(y)>.5)
        interval=np.where(reset,1,interval);cnt=np.where(reset,0,cnt+(y*sg>0))
        t=np.where(reset,0,t)+1
        tx+=np.where((t>=interval)&(cnt<2),np.sign(y),0)
        complete=t>=interval;interval=np.where(complete,np.minimum(interval*2,16),interval)
        cnt[complete]=0;t[complete]=0;sg=np.sign(y)
    emit(interval,cnt,tx)
    alpha=Z();wnd=Z()+4
    for y,g in zip(np.split(u,8,axis=1),np.split(amp,8,axis=1)):
        ratio=(abs(y)*(g>1.5)).sum(axis=1)/(abs(y).sum(axis=1)+1e-8)
        alpha=.75*alpha+.25*ratio;wnd=(wnd+1)*(1-alpha/2)
    emit(alpha,wnd,ratio)
    hi=Z();lo=Z()
    for y in u.T:
        hi=np.maximum(0,hi+y-.4);lo=np.maximum(0,lo-y-.4)
    emit(hi,lo,hi-lo)
    signals=[]
    for threshold,k,count in [(3,1,1),(2,3,2),(1,5,4),(0,8,8)]:
        a=u[:,-k:]
        signals.append(((a>threshold).sum(axis=1)>=count).astype(float)-((a< -threshold).sum(axis=1)>=count))
    emit(*signals)
    mat=np.stack([u,amp],axis=2)
    diff=mat-mat[:,:-1].mean(axis=1,keepdims=True)
    cov=np.einsum('ngi,ngj->nij',diff[:,:-1],diff[:,:-1])/30+.025*np.eye(2)
    lastd=diff[:,-1];t2=np.sum(lastd*(np.linalg.inv(cov)@lastd[:,:,None]).squeeze(2),axis=1)
    emit(t2,t2*np.sign(lastd[:,0]),cov[:,0,1])
    cumulative=np.cumsum(np.sign(u)*np.log(.65/.35),axis=1)
    hit=abs(cumulative)>=np.log(19)
    j=hit.argmax(axis=1)
    emit(np.where(hit.any(axis=1),j,32),np.where(hit.any(axis=1),np.sign(cumulative[np.arange(n),j]),0),cumulative[:,-1].clip(-3,3))
    def accept(a):
        bad=(a<-.6).reshape(n,2,16).sum(axis=2)
        return np.select([bad[:,0]<=2,bad[:,0]>=6,bad.sum(axis=1)<=7],[1.,-1.,.5],default=-.5)
    emit(accept(u),accept(-u))
    emit(*np.array([fatigue(q) for q in x]).T)
    quick=Z();slow=Z();heat=Z()
    for y in u.T:
        heat+=(y-quick)**2/5+(y-slow)**2/20
        quick+=.2*(y-quick);slow+=.05*(y-slow)
    emit(quick-slow,slow,heat)
    limits=np.array([.5,1.,2.,4.]);relays=np.zeros((n,len(limits)))
    for y in x.T:
        relays=np.where(abs(y[:,None])>=limits,np.sign(y[:,None]),relays)
    emit(*relays.T)
    # Small neural and kernel representations, readouts fitted outside.
    state=np.zeros((n,8))
    input_weights=rng.normal(0,.35,(2,8))
    for y,g in zip(u.T,amp.T):
        state=.3*state+.7*np.tanh(np.c_[y,g-1]@input_weights+.72*np.roll(state,1,axis=1))
    emit(*state.T)
    path=np.c_[u[:,-6:],amp[:,-4:]]
    hidden=path@rng.normal(0,.45,(10,8))+rng.normal(0,.3,8)
    emit(*np.tanh(hidden).T)
    phi=u[:,-12:]@rng.normal(0,.27,(12,8))+rng.uniform(0,2*np.pi,8)
    emit(*np.cos(phi).T)
    code=(x[:,[31,27,19]]>x[:,[24,15,12]]).astype(int)@np.array([1,2,4])
    emit(*np.eye(8)[code].T[1:])
    proto=np.array([[0,0,0],[1,1,1],[-1,-1,-1],[1,-1,1],[-1,1,-1],[0,1,-1],[0,-1,1],[1,0,-1]])
    lag=u[:,-12:].reshape(n,3,4).sum(axis=2)/2
    emit(*np.exp(-.5*((lag[:,None,:]-proto)**2).sum(axis=2)).T)
    price=np.zeros((n,3));states=np.array([-1,0,1])
    penalty=2*abs(states[:,None]-states)
    for y in u.T:
        price=((y[:,None]-states)**2+np.min(price[:,:,None]+penalty,axis=1))
    emit(price[:,0]-price[:,2],price[:,1]-price.min(axis=1),price.min(axis=1))
    best=amp[:,-8:].argmin(axis=1)
    offset=x[:,-8:]-x[np.arange(n),best-8,None]
    emit(offset[:,-1],np.sqrt((offset**2).mean(axis=1)),best)
    valid=f.close.rolling(281).count().eq(281).to_numpy()
    for y in out.values():y[~valid]=np.nan
    return out
