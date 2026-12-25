"""E01–E28. Analogs from hydrology, climate, ecology and behavior.

All computations use windows ending at the observed M5. Non-finite rows
and incomplete history are excluded, never interpolated.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import comb, gammainc, ndtri
from scipy.spatial import ConvexHull, QhullError

def _w(a, n):
    return sliding_window_view(np.pad(a, (n-1, 0), mode='constant'), n)

def _area(points):
    try:
        return ConvexHull(points).volume
    except QhullError:
        return 0.

def _hydro(r):
    """Treat one side of the normalized bar move as precipitation."""
    x=_w(np.maximum(r,0.),72)
    rain=x[:,-24:]
    retention=10/(.5+x[:,:48].mean(axis=1))
    excess=np.maximum(0,rain.sum(axis=1)-.2*retention)
    runoff=excess**2/(excess+retention)
    wet=np.full(len(x),.15)
    out=np.zeros(len(x))
    for value in rain.T:
        intake=np.minimum(value,.18*(1+1.6/wet))
        wet+=intake
        out+=value-intake
    # Muskingum routing, time step 1, K=2, X=0.15.
    routing=x[:,0]
    for i in range(1,72):
        routing=(.4*x[:,i]+1.6*x[:,i-1]+2.4*routing)/4.4
    # Temperature-index reservoir, cold movement builds a snowpack.
    snow=np.zeros(len(x))
    for temperature in _w(r,64).T:
        melt=np.minimum(snow,.72*np.maximum(temperature,0))
        snow=snow+np.maximum(-temperature,0)-melt
    # Causal forward-only quickflow separation, no end reflection.
    quick=np.zeros(len(x))
    for i in range(1,72):
        quick=np.clip(.925*quick+.9625*(x[:,i]-x[:,i-1]),0,x[:,i])
    # Clark time-area histogram followed by a linear storage reservoir.
    t=np.arange(13)/12
    F=np.where(t<=.5,np.sqrt(2)*t**1.5,1-np.sqrt(2)*(1-t)**1.5)
    trans=_w(np.maximum(r,0.),12)@np.diff(F)[::-1]
    routed=_w(trans,40)@(.2*.8**np.arange(39,-1,-1))
    return np.column_stack((runoff,out,wet,routing,snow,melt,quick,x[:,-1]-quick,trans,routed))

def _climate(x):
    # SPI with moment-fitted Gamma on 20 historical blocks (12 M5 each).
    totals=_w(x,252).reshape(-1,21,12).sum(axis=2)
    ref=totals[:,:-1]
    mu=ref.mean(axis=1).clip(.01)
    var=ref.var(axis=1).clip(.01)
    spi=ndtri(gammainc(mu*mu/var,totals[:,-1]*mu/var).clip(1e-5,1-1e-5))
    # Block maxima and probability of latest maximum.
    maxima=_w(x,252).reshape(-1,21,12).max(axis=2)
    mx=maxima[:,:-1]
    beta=np.maximum(.02,mx.std(axis=1)*np.sqrt(6)/np.pi)
    location=mx.mean(axis=1)-.5772156649*beta
    gumbel=np.exp(-np.exp(np.clip(-(maxima[:,-1]-location)/beta,-60,60)))
    # Excess over a 90th percentile threshold. Moment shape regularized.
    prev=_w(x,241)[:,:-1]
    u=np.quantile(prev,.90,axis=1)
    exc=np.maximum(prev-u[:,None],0)
    count=(exc>0).sum(axis=1).clip(1)
    avg=exc.sum(axis=1)/count
    s2=np.maximum(1e-8,(exc**2).sum(axis=1)/count-avg**2)
    shape=np.clip(.5*(1-avg**2/s2),-1.,.45)
    scale=avg*(1-shape)
    q=scale*np.expm1(shape*np.log(10.))/np.where(abs(shape)<1e-10,1,shape)
    q=np.where(abs(shape)<1e-10,scale*np.log(10.),q)
    return spi,gumbel,location,shape,q

def _counts(a,n,k):
    return np.column_stack([_w((a==i).astype(float),n).sum(axis=1) for i in range(k)])

def make(f):
    o,h,l,c=f[['open','high','low','close']].to_numpy(float).T
    valid=np.isfinite([o,h,l,c]).all(axis=0)
    usable=_w(valid.astype(int),281).sum(axis=1)==281
    # Zero working memory outside the mask cannot enter any returned sample.
    r=np.where(valid,1e4*np.log(c/o),0.)
    width=np.where(valid,1e4*np.log(h/l),0.)
    bias=np.where(valid,1e4*np.log(c*o/(h*l)),0.)
    amp=np.abs(r)
    norm=np.maximum(.5,_w(amp,48).mean(axis=1))
    z=r/norm
    n=len(z)
    result={}
    def add(*columns):
        a=np.column_stack(columns).astype(float)
        a[~usable]=np.nan
        result[f'E{len(result)+1:02d}']=a
    a,b=_hydro(z),_hydro(-z)
    add(a[:,0],b[:,0])
    add(a[:,1],b[:,1],a[:,2]-b[:,2])
    add(a[:,3],b[:,3],z-a[:,3]+b[:,3])
    add(a[:,4],b[:,4],a[:,5]-b[:,5])
    add(a[:,6]-b[:,6],a[:,7]-b[:,7],(a[:,6]+b[:,6])/(abs(z)+.1))
    add(a[:,8]-b[:,8],a[:,9]-b[:,9],a[:,8]-a[:,9]+b[:,8]-b[:,9])
    del a,b
    a=_climate(np.maximum(r,0.))
    b=_climate(np.maximum(-r,0.))
    add(a[0],b[0])
    # Growing season onset and termination by sequences of six warm/cold bars.
    heat=_w(z,3).mean(axis=1)
    hot=_w((heat>.2).astype(int),6).sum(axis=1)==6
    cold=_w((heat<-.2).astype(int),6).sum(axis=1)==6
    state=np.zeros(n)
    length=np.zeros(n)
    for begin,end in zip(_w(hot,90).T,_w(cold,90).T):
        state=np.where(begin,1,np.where(end,-1,state))
        length=np.where(length*state>0,length+state,state)
    add(state,length,length*heat)
    # Longest directional wet spell.
    spells=[]
    for wet in (z>.4,z<-.4):
        current=longest=np.zeros(n)
        for flag in _w(wet,48).T:
            current=(current+1)*flag
            longest=np.maximum(current,longest)
        spells.extend([longest,current])
    add(*spells)
    add(a[1],b[1],a[2]-b[2])
    add(a[3],b[3],a[4],b[4])
    # Pseudo inter-beat durations: time per unit of realized price travel.
    dt=1/(.3+width/norm)
    q=_w(dt,64)
    sd1=np.diff(q,axis=1).std(axis=1)/np.sqrt(2)
    sd2=(q[:,1:]+q[:,:-1]).std(axis=1)/np.sqrt(2)
    add(sd1,sd2,sd1/(sd2+.005),dt-q.mean(axis=1))
    d=np.diff(q,axis=1)
    inflect=d[:,1:]*d[:,:-1]<=0
    add(inflect.mean(axis=1),(inflect[:,1:]&inflect[:,:-1]).mean(axis=1),
        inflect[:,-8:].sum(axis=1))
    hist=_counts(np.clip((dt*12).astype(int),0,29),64,30)
    peak=hist.argmax(axis=1)
    add(64/hist.max(axis=1),peak,dt-(peak+.5)/12)
    # Three descriptors of each bar define 24 pseudo-species.
    species=(np.sign(r)>0).astype(int)*12+np.digitize(amp/norm,[.4,1,2])*3+np.digitize(bias/norm,[-.3,.3])
    recent=_counts(species,24,24)
    old=_counts(species,48,24)-recent
    add(np.abs(recent-old).sum(axis=1)/48,
        (recent[np.arange(n),species]-old[np.arange(n),species])/24)
    pop=_counts(species,72,24)
    rare=1-comb(72-pop,10)/comb(72,10)
    add(rare.sum(axis=1),rare[:,12:].sum(axis=1)-rare[:,:12].sum(axis=1))
    once=(pop==1).sum(axis=1)
    twice=(pop==2).sum(axis=1)
    unseen=once*(once-1)/(2*(1+twice))
    add((pop>0).sum(axis=1)+unseen,unseen,(pop[np.arange(n),species]==1).astype(int))
    agg=[]
    for mask in (z>1,z<-1):
        plots=_w(mask.astype(float),96).reshape(n,12,8).sum(axis=2)
        count=plots.sum(axis=1)
        agg.append(12*(plots*(plots-1)).sum(axis=1)/np.maximum(1,count*(count-1)))
    add(*agg)
    # Functional dispersion in signed body, wick pressure and normalized range.
    x=np.stack([_w(v,32) for v in (z,bias/norm,width/norm)],axis=2)
    wt=1+x[:,:,2]
    wt/=wt.sum(axis=1,keepdims=True)
    offsets=x-(x*wt[:,:,None]).sum(axis=1,keepdims=True)
    radii=np.linalg.norm(offsets,axis=2)
    add((radii*wt).sum(axis=1),radii[:,-1],offsets[:,-1,1])
    del x,offsets,radii
    # Animal track in a plane of directional body and wick imbalance.
    dx,dy=_w(z,32),_w(bias/norm,32)
    X,Y=np.cumsum(dx,axis=1),np.cumsum(dy,axis=1)
    px=X-X[:,-1:]
    py=Y-Y[:,-1:]
    # Backward exit from a radius around the current location.
    dist=np.hypot(px,py)
    passed=dist[:,::-1]>2
    ix=np.where(passed.any(axis=1),passed.argmax(axis=1),31)
    add(ix,px[np.arange(n),31-ix],py[np.arange(n),31-ix])
    tracks=np.stack([px,py],axis=2)
    area=np.fromiter((_area(track) for track in tracks[usable]),float)
    values=np.zeros(n)
    values[usable]=area
    add(values,np.hypot(px.mean(axis=1),py.mean(axis=1))/np.sqrt(1+values))
    # Historical midpoint bridge density at the current position. Last leg excluded.
    u=(px[:,:-2]+px[:,1:-1])/2
    v=(py[:,:-2]+py[:,1:-1])/2
    var=.25*(dx[:,:-1].var(axis=1)+dy[:,:-1].var(axis=1))/2+.05
    dens=np.exp(-.5*(u*u+v*v)/var[:,None])/(2*np.pi*var[:,None])
    add(dens.mean(axis=1),(dens*u).mean(axis=1),(dens*v).mean(axis=1))
    step=np.hypot(dx,dy)
    turn=np.diff(np.unwrap(np.arctan2(dy,dx),axis=1),axis=1)
    add(1.18*turn.std(axis=1)/np.sqrt(step.mean(axis=1)+.01),turn.mean(axis=1))
    length=np.maximum(step.sum(axis=1),1e-8)
    add(np.hypot(X[:,-1],Y[:,-1])/length,X[:,-1]/length,Y[:,-1]/length)
    # Associative learning. Each directional cue predicts reward on the next bar.
    seq=_w(np.tanh(z),49)
    values=np.zeros((n,2))
    idx=np.arange(n)
    for i in range(48):
        key=(seq[:,i]>0).astype(int)
        surprise=seq[:,i+1]-values[idx,key]
        values[idx,key]+=.22*surprise
    add(values,values[idx,(r>0).astype(int)],surprise)
    # Gain-loss action values in calm or turbulent states. Actions are directions.
    Q=np.zeros((n,2,2))
    for i in range(48):
        state=(abs(seq[:,i])>.65).astype(int)
        new=(abs(seq[:,i+1])>.65).astype(int)
        gain=seq[:,i+1,None]*np.array([-1.,1.])
        delta=gain+.65*Q[idx,new].max(axis=1,keepdims=True)-Q[idx,state]
        Q[idx,state]+=np.where(delta>0,.28,.12)*delta
    add(Q.reshape(n,4),Q[idx,new,1]-Q[idx,new,0])
    # Delay discounting between realized rewards and present.
    ages=np.arange(47,-1,-1)
    discount=1/(1+.18*ages)
    rewards=_w(z,48)
    add(np.maximum(rewards,0)@discount,np.maximum(-rewards,0)@discount,
        rewards[:,0:24]@discount[:24]-rewards[:,24:]@discount[24:])
    # Diffusion-like accumulation with collapsing Weibull bounds.
    sums=np.cumsum(seq[:,-32:],axis=1)
    bounds=1+3*np.exp(-(np.arange(1,33)/18)**2)
    crossed=abs(sums)>=bounds
    first=np.where(crossed.any(axis=1),crossed.argmax(axis=1),31)
    choice=sums[idx,first]
    add(np.sign(choice)*crossed.any(axis=1),first,choice,sums[:,-1]-choice)
    return result
