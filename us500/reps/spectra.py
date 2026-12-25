"""28 finite-window, past-only representations inspired by audio, imaging and remote sensing.

The primitives only transform raw XNYS OHLC. No model or target is fitted here.
The separate XLAB training stage estimates a mapping for each horizon and each ID.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, signal
from scipy.fft import dct

EPS = 1e-10
N = 129   # 128 returns, ending at the observed M5 close
def _sum(a):
    return a.sum(axis=-1)

def _unit(a):
    return a / np.sqrt((a*a).mean(axis=-1,keepdims=True)+EPS)

def _bank():
    # 128 fictive samples per second mapped to an 8 kHz speech recording.
    mel=np.linspace(0,np.log1p(4000/700),16)
    hz=700*np.expm1(mel)
    grid=np.linspace(0,4000,65)
    left=(grid-hz[:-2,None])/(hz[1:-1,None]-hz[:-2,None])
    right=(hz[2:,None]-grid)/(hz[2:,None]-hz[1:-1,None])
    return np.maximum(0,np.minimum(left,right))

def _block(data,bank,tapers,chirp,filters,sg):
    o,h,l,c=data
    d={}
    def emit(num,*vec):
        d[f'S{num:02d}']=np.column_stack(vec)
    idx=np.arange(len(c))
    r=np.diff(c,axis=1)
    raw=r[:,-64:]
    a=_unit(raw)
    x=_unit(r)
    p=c[:,-64:]-c[:,-1,None]
    s=np.sqrt((raw**2).mean(axis=1)+EPS)
    q=p/s[:,None]

    # 1. YIN normalized squared-difference trough. Forecast phase at one step.
    lag=np.arange(1,33)
    err=np.column_stack([np.mean((x[:,-64:]-x[:,-64-j:-j])**2,axis=1) for j in lag])
    cmnd=err*lag/(err.cumsum(axis=1)+EPS)
    trough=(cmnd[:,1:-1]<cmnd[:,:-2])&(cmnd[:,1:-1]<=cmnd[:,2:])&(cmnd[:,1:-1]<.7)
    per=np.where(trough.any(axis=1),trough.argmax(axis=1)+2,cmnd[:,1:].argmin(axis=1)+2)
    quality=1-cmnd[idx,per-1]
    emit(1,per,quality,x[idx,-per]*quality,x[idx,1-per]*quality)

    # 2. Burg recursion, order 6. Only the current window determines the AR coefficients.
    fw=a[:,1:]; bw=a[:,:-1]
    ar=np.ones((len(c),1))
    for j in range(6):
        k=np.clip(-2*_sum(fw*bw)/(_sum(fw*fw+bw*bw)+EPS),-.999,.999)[:,None]
        padded=np.pad(ar,((0,0),(0,1)))
        ar=padded+k*padded[:,::-1]
        fw,bw=(fw+k*bw)[:,1:],(bw+k*fw)[:,:-1]
    emit(2,ar[:,1:],-_sum(ar[:,1:]*raw[:,-1:-7:-1]),np.sqrt((fw**2).mean(axis=1)))

    # 3. Log triangular Mel-band energies and cosine cepstrum, no actual acoustic Hz.
    spect=np.abs(np.fft.rfft(r*np.hanning(128)))**2
    cep=dct(np.log(spect@bank.T+EPS),type=2,norm="ortho")[:,:8]
    emit(3,cep)

    # 4. Harmonic/percussive source separation using perpendicular median masks.
    frames=sliding_window_view(x,32,axis=1)[:,::8,:]
    Z=np.fft.rfft(frames*np.hanning(32))
    amp=np.abs(Z)
    harm=np.median(amp[:,-5:,:],axis=1)
    perc=ndimage.median_filter(amp[:,-1,:],size=(1,5),mode='nearest')
    mask=harm**2/(harm**2+perc**2+EPS)
    base=Z[:,-1,:]
    hh=np.fft.irfft(base*mask)
    ph=np.fft.irfft(base*(1-mask))
    emit(4,_sum(mask*np.abs(base)**2)/(_sum(np.abs(base)**2)+EPS),
         _sum(hh[:,-10:]),_sum(ph[:,-10:]),np.max(np.abs(ph),axis=1))

    # 5. Spectral novelty of a new window relative to the preceding window.
    spec=np.log1p(amp**2)
    prev=ndimage.maximum_filter1d(spec[:,:-1],3,axis=-1,mode='nearest')
    flux=np.maximum(spec[:,1:]-prev,0)
    curve=flux.mean(axis=-1)
    emit(5,curve[:,-1],curve[:,-1]-curve[:,-2],curve[:,-1]/(.05+curve[:,:-1].mean(axis=1)),
         flux[:,-1,1:5].mean(axis=1),flux[:,-1,9:].mean(axis=1))

    # 6. Teager-Kaiser energy centered on the last fully observed triple.
    tk=raw[:,1:-1]**2-raw[:,:-2]*raw[:,2:]
    emit(6,tk[:,-1],np.mean(np.abs(tk[:,-5:]),axis=1),_sum(np.sign(raw[:,-9:-1])*tk[:,-8:]),
         _sum(tk[:,-4:])/(EPS+_sum(np.abs(tk))))

    # 7. Pulse compression with a fixed quadrature chirp over recent lags.
    wave=sliding_window_view(a,32,axis=1)[:,-12:,:]
    corr=(wave@chirp.conj())/np.sqrt(_sum(wave**2)+EPS)
    at=np.abs(corr).argmax(axis=1)
    peak=corr[idx,at]
    emit(7,peak.real,peak.imag,abs(peak),11-at,corr[:,-1].real,corr[:,-1].imag)

    # 8. One-sided cell-averaging CFAR, 32 training cells, 3 guards, nominal Pfa .01.
    power=x*x
    energy=sliding_window_view(power,36,axis=1)[:,-16:,:]
    alpha=32*(.01**(-1/32)-1)
    ratio=energy[:,:,-1]/(alpha*energy[:,:,:32].mean(axis=2)+EPS)
    alarm=ratio>1
    emit(8,np.log1p(ratio[:,-1]),_sum(alarm),_sum(x[:,-16:]*alarm),
         np.where(alarm.any(axis=1),alarm[:,::-1].argmax(axis=1),16))

    # 9. Onset of a seismic burst, ratio of short and long mean energy.
    segments=sliding_window_view(power,64,axis=1)[:,-16:,:]
    stalta=segments[:,:,-6:].mean(axis=2)/(segments.mean(axis=2)+EPS)
    emit(9,stalta[:,-1],stalta[:,-1]-stalta[:,-4],stalta.max(axis=1),
         stalta[:,-1]*np.sign(_sum(x[:,-6:])))

    # 10. Maeda change-point picker with finite minimum segment lengths.
    j=np.arange(6,59)
    u=raw.cumsum(axis=1); v=(raw*raw).cumsum(axis=1)
    m1=u[:,j-1]/j
    m2=(u[:,-1,None]-u[:,j-1])/(64-j)
    v1=np.maximum(v[:,j-1]/j-m1*m1,EPS)
    v2=np.maximum((v[:,-1,None]-v[:,j-1])/(64-j)-m2*m2,EPS)
    aic=j*np.log(v1)+(63-j)*np.log(v2)
    at=aic.argmin(axis=1)
    emit(10,64-j[at],m2[idx,at],(m2-m1)[idx,at],np.log(v2/v1)[idx,at],
         aic.mean(axis=1)-aic[idx,at])

    # 11. Flinn polarization of the body and two wicks as three seismic components.
    axes=np.stack([c-o,h-np.maximum(o,c),np.minimum(o,c)-l],axis=-1)[:,-48:]
    dev=axes-axes.mean(axis=1,keepdims=True)
    eig,U=np.linalg.eigh(dev.transpose(0,2,1)@dev)
    eig=np.maximum(eig,0)
    direction=U[:,:,-1]
    # Remove the arbitrary orientation of the leading eigenvector.
    ray=direction*np.where(direction[:,0:1]>=0,1,-1)
    emit(11,1-np.sqrt(eig[:,1]/(eig[:,2]+EPS)),1-2*eig[:,0]/(eig[:,1]+eig[:,2]+EPS),
         ray[:,1:],_sum(dev[:,-1,:]*ray))

    # 12. Hilbert analytic envelope with the last point taken inside a tapered edge.
    analytic=signal.hilbert(a*np.hanning(64))
    phase=analytic[:,-6]/(np.abs(analytic[:,-6])+EPS)
    freq=np.angle(analytic[:,-6]*np.conj(analytic[:,-7]))
    emit(12,phase.real,phase.imag,freq,abs(analytic[:,-6]),_sum(abs(analytic[:,-12:-4])**2))

    # 13. Complex Morlet localized scales, negative time support only.
    cm=x@filters.T.conj()
    emit(13,cm.real,cm.imag)

    # 14. Decimated Haar detail coefficients and multiscale energy fractions.
    bands=[]; y=a
    for _ in range(4):
        detail=(y[:,::2]-y[:,1::2])/np.sqrt(2)
        y=(y[:,::2]+y[:,1::2])/np.sqrt(2)
        bands.extend([detail[:,-1],_sum(detail**2)/64])
    emit(14,*bands)

    # 15. Thomson multitaper spectrum with DPSS. Peak and power by band.
    mt=np.abs(np.fft.rfft(a[:,None,:]*tapers[None,:,:]))**2
    psd=mt.mean(axis=1)
    emit(15,np.argmax(psd[:,1:],axis=1)+1,psd[:,1:5].mean(axis=1),
         psd[:,5:16].mean(axis=1),psd[:,16:].mean(axis=1),mt.var(axis=1).mean(axis=1))

    # 16. GCC-PHAT arrival delay for innovations of high and low.
    cross=np.fft.rfft(np.diff(h[:,-65:]))*np.conj(np.fft.rfft(np.diff(l[:,-65:])))
    gcc=np.fft.irfft(cross/(np.abs(cross)+EPS))
    near=gcc[:,np.arange(-6,7)]
    emit(16,near.argmax(axis=1)-6,near[:,6],near[:,:6].max(axis=1),
         near[:,7:].max(axis=1),_sum(near[:,7:]-near[:,5::-1]))

    # 17. Discrete delay-Doppler ambiguity on the same sequence, no wrap-around.
    ambiguity=[]
    for delay in (1,3,7,15):
        af=np.abs(np.fft.rfft(a[:,delay:]*a[:,:-delay],n=64))/64
        ambiguity.extend([af[:,1:].max(axis=1),af[:,1:].argmax(axis=1)+1])
    emit(17,*ambiguity)

    # 18. Causal derivative estimates at the right boundary of a cubic polynomial fit.
    poly=p[:,-17:]@sg.T
    emit(18,poly[:,[0,2,3]],poly[:,1]+.5*poly[:,2]+poly[:,3]/6)

    # 19. Adaptive local Wiener estimate with expected noise from window variances.
    strips=sliding_window_view(p,7,axis=1)
    var=strips.var(axis=2); mu=strips.mean(axis=2)
    gain=np.maximum(0,1-var.mean(axis=1,keepdims=True)/(var+EPS))
    clean=mu+gain*(strips[:,:,-1]-mu)
    emit(19,gain[:,-1],clean[:,-1],clean[:,-1]-clean[:,-5],clean[:,-8:].std(axis=1))

    # 20. Bilateral distance filter on recent prices.
    z=q[:,-24:]
    weights=np.exp(-.5*((np.arange(-23,1)/7)**2+(z/2)**2))
    loc=_sum(z*weights)/_sum(weights)
    emit(20,loc,_sum(weights),_sum(weights*(z-loc[:,None])**2)/_sum(weights),
         _sum(weights*np.arange(-23,1))/_sum(weights))

    # 21. White and black morphological top hats.
    opened=ndimage.grey_opening(q,size=(1,7),mode='nearest')
    closed=ndimage.grey_closing(q,size=(1,7),mode='nearest')
    white=q-opened; black=closed-q
    emit(21,white[:,-1],black[:,-1],_sum(white[:,-14:]-black[:,-14:]),
         white[:,-14:].max(axis=1),black[:,-14:].max(axis=1))

    # 22. Discretized slope/intercept Hough accumulator on 32 price samples.
    slopes=np.linspace(-.75,.75,17)
    off=(q[:,None,-32:]-slopes[None,:,None]*np.arange(-31,1))
    bins=np.clip(np.rint(off).astype(int)+48,0,96)
    count=np.bincount((bins+97*np.arange(len(c)*17).reshape(-1,17,1)).ravel(),
                      minlength=len(c)*17*97).reshape(len(c),17,97)
    line=count.reshape(len(c),-1).argmax(axis=1)
    emit(22,slopes[line//97],line%97-48,count.reshape(len(c),-1).max(axis=1)/32,
         count[:,:,:48].max(axis=(1,2))-count[:,:,49:].max(axis=(1,2)))

    # Candle image with common scale over both 24-bar frames; no human chart needed.
    axis=np.linspace(0,1,16)[None,None,:]
    low=l[:,-48:].min(axis=1)[:,None]
    denom=h[:,-48:].max(axis=1)[:,None]-low+EPS
    image=np.zeros((len(c),48,16))
    for lower,upper,weight in [(l,h,.4),(np.minimum(c,o),np.maximum(c,o),.6)]:
        below=((lower[:,-48:]-low)/denom)[:,:,None]
        above=((upper[:,-48:]-low)/denom)[:,:,None]
        distance=np.maximum(np.maximum(below-axis,axis-above),0)
        image+=weight*np.exp(-.5*(distance*24)**2)
    im=image[:,24:,:]
    dx,dy=np.gradient(im,axis=(1,2))

    # 23. Unsigned histogram of oriented gradients, one globally normalized block.
    orientation=(np.arctan2(dy,dx)%np.pi*8/np.pi).astype(int)%8
    hist=np.bincount((orientation+8*idx[:,None,None]).ravel(),weights=np.hypot(dx,dy).ravel(),
                     minlength=len(c)*8).reshape(-1,8)
    emit(23,hist/np.sqrt(_sum(hist*hist)[:,None]+EPS))

    # 24. Rotation-invariant binary neighborhoods, binned by run complexity.
    center=im[:,1:-1,1:-1]
    neighbors=[im[:,:-2,:-2],im[:,:-2,1:-1],im[:,:-2,2:],im[:,1:-1,2:],
               im[:,2:,2:],im[:,2:,1:-1],im[:,2:,:-2],im[:,1:-1,:-2]]
    bits=np.stack([v>=center for v in neighbors],axis=3)
    turns=(bits!=np.roll(bits,1,axis=-1)).sum(axis=-1)
    nbits=bits.sum(axis=-1)
    emit(24,*[(turns==i).mean(axis=(1,2)) for i in (0,2,4)],
         *[(nbits==i).mean(axis=(1,2)) for i in (0,2,4,6)])

    # 25. Harris tensor and corner response.
    def pool(a):return ndimage.uniform_filter(a,size=(1,3,3),mode='nearest')
    xx,yy,xy=pool(dx*dx),pool(dy*dy),pool(dx*dy)
    response=xx*yy-xy**2-.04*(xx+yy)**2
    strong=response.reshape(len(c),-1).argmax(axis=1)
    emit(25,response.max(axis=(1,2)),response.min(axis=(1,2)),strong//16,strong%16,
         response[:,-5:].mean(axis=(1,2)))

    # 26. 1D total variation denoising with projected dual ascent, lambda = 1.
    v=q[:,-32:]
    dual=np.zeros_like(v[:,:-1])
    for _ in range(24):
        u=v+np.diff(np.pad(dual,((0,0),(1,1))),axis=1)
        dual=np.clip(dual+.24*np.diff(u,axis=1),-1,1)
    u=v+np.diff(np.pad(dual,((0,0),(1,1))),axis=1)
    emit(26,u[:,-1],u[:,-1]-u[:,-6],_sum(abs(np.diff(u,axis=1))),
         _sum(abs(np.diff(u,axis=1))>.2))

    # 27. Gray-level co-occurrence of nearby image intensities across time.
    vals=np.minimum(7,(im*8).astype(int))
    pair=vals[:,:-2,:]*8+vals[:,2:,:]
    gl=np.bincount((pair+64*idx[:,None,None]).ravel(),minlength=len(c)*64).reshape(-1,8,8)/(22*16)
    difference=np.arange(8)[:,None]-np.arange(8)[None,:]
    emit(27,(gl*difference**2).sum(axis=(1,2)),(gl/(1+difference**2)).sum(axis=(1,2)),
         (gl*gl).sum(axis=(1,2)),(gl*difference).sum(axis=(1,2)))

    # 28. Lucas-Kanade on a single region, using temporal and spatial gradients.
    early=image[:,:24,:]
    ex,ey=np.gradient(.5*(im+early),axis=(1,2))
    et=im-early
    def dot(u,v):return (u*v).sum(axis=(1,2))
    aa=dot(ex,ex)+.01; bb=dot(ey,ey)+.01; ab=dot(ex,ey)
    ax=dot(ex,et); by=dot(ey,et)
    det=aa*bb-ab*ab
    vx=(ab*by-bb*ax)/det; vy=(ab*ax-aa*by)/det
    res=et+vx[:,None,None]*ex+vy[:,None,None]*ey
    emit(28,vx,vy,dot(res,res)/(dot(et,et)+EPS),det/(aa+bb)**2)
    return d

def make(f,rows_needed=None):
    """Output missing until a complete footprint. Windows use no price beyond t."""
    log_price=np.log(f[['open','high','low','close']].to_numpy(dtype=float))*1e4
    if len(f)<N:raise ValueError('Need at least 129 M5 rows')
    windows=sliding_window_view(log_price,N,axis=0)
    valid=np.flatnonzero(np.isfinite(windows).all(axis=(1,2)))
    if rows_needed is not None:valid=valid[np.isin(valid+N-1,rows_needed)]
    bank=_bank()
    tapers=signal.windows.dpss(64,2.5,Kmax=4)
    t=np.arange(32)
    chirp=np.exp(2j*np.pi*(t/32+.4*t*t/64))/np.sqrt(32)
    t=np.arange(-127,1)
    filters=[]
    for scale in [2.,4.,8.,16.]:
        u=(t+2*scale)/scale
        g=np.exp(-u**2/2)*np.exp(5j*u)
        g-=g.mean()
        filters.append(g/np.linalg.norm(g))
    sg=np.array([signal.savgol_coeffs(17,3,deriv=j,pos=16,use='dot') for j in range(4)])
    out={}
    for i in range(0,len(valid),512):
        loc=valid[i:i+512]
        rows=windows[loc].transpose(1,0,2)
        block=_block(rows,bank,tapers,chirp,np.array(filters),sg)
        for k,arr in block.items():
            if k not in out:out[k]=np.full((len(f),arr.shape[1]),np.nan)
            if not np.isfinite(arr).all():raise ValueError('Non-finite '+k)
            out[k][loc+N-1]=arr
    return out
