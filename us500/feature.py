"""Causal daily and pre-session features. No target, FX or other market inputs."""
from __future__ import annotations
from pathlib import Path
import math, warnings
import numpy as np
import pandas as pd
import pywt
from scipy.special import expit
from .core import ONE,NY,require,devbars,schedule,save,read,digest,PLAN,SEAL,code_hashes
from .history import rth_daily,calendar_features,example_labels
from .legacy import rth_legacy,overnight_legacy

def safe(a,b,eps=1e-8):
    return a/(np.abs(b)+eps)

def window_shape(values, order):
    """Unbiased sample skew or Fisher excess kurtosis with strictly local centering.

    An incremental rolling implementation can lose precision after large returns.
    Center each short window separately so extending a series cannot affect it.
    """
    if order not in (3, 4):
        raise ValueError('MOMENT_ORDER')
    x = values[np.isfinite(values)]
    n = len(x)
    if n < order:
        return np.nan
    centered = x - x.mean()
    second = np.mean(centered * centered)
    if np.ptp(x) == 0 or second == 0:
        return 0.0 if order == 3 else -3.0
    if order == 3:
        g1 = np.mean(centered ** 3) / second ** 1.5
        return math.sqrt(n * (n - 1)) * g1 / (n - 2)
    g2 = np.mean(centered ** 4) / second ** 2 - 3.0
    return (n - 1) * ((n + 1) * g2 + 6) / ((n - 2) * (n - 3))

def history_features(r):
    """Features on completed sessions. Final shift applies to the entire frame."""
    o,c,h,l=[r[k] for k in ['open','close','high','low']]
    ret=1e4*np.log(c/c.shift())
    dr=1e4*np.log(c/o)
    gap=1e4*np.log(o/c.shift())
    width=1e4*np.log(h/l)
    t=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr=t.ewm(alpha=1/14,adjust=False,min_periods=12).mean()
    loc=(c-l)/(h-l).clip(lower=.01)
    body=(c-o)/(h-l).clip(lower=.01)
    upside=(h-np.maximum(o,c))/(h-l).clip(lower=.01)
    downside=(np.minimum(o,c)-l)/(h-l).clip(lower=.01)
    pos=ret.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    neg=(-ret).clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    feat={'pa_ret':ret,'pa_oc':dr,'pa_gap':gap,'pa_body':body,'pa_close_loc':loc,'pa_shadow_u':upside,
          'pa_shadow_d':downside,'pa_asym':downside-upside,'pa_width':width,'pa_rv':r.rv,
          'pa_imbalance':r.imb,'pa_eff':safe(dr,r.tv),'pa_accel':ret.diff(),'pa_gap_decay':gap*dr,
          'pa_reversal':np.sign(dr)*np.sign(dr.shift()),'pa_obs':r.fraction,
          'tec_atr':atr/c*1e4,'tec_rsi':safe(pos,pos+neg),'tec_macd':safe(c.ewm(span=12).mean()-c.ewm(span=26).mean(),atr),
          'vol_jumps':r.jump,'vol_up':r.rvup,'vol_dn':r.rvdown,'vol_asym':safe(r.rvup-r.rvdown,r.rv),
          'vol_width':width,'vol_rv':r.rv,'vol_largest':r.largest,'vol_skew1':r['skew'],
          'vol_bv':np.sqrt(r.bp),'micro_end':r.endspread,'micro_sp':r.spread,'micro_max':r.maxspread}
    streak=dr.groupby((np.sign(dr)!=np.sign(dr.shift())).cumsum()).cumcount()+1
    feat['pa_run']=streak*np.sign(dr)
    du=h.diff();dl=-l.diff()
    pdm=du.where((du>dl)&(du>0),0.).ewm(alpha=1/14,adjust=False).mean()
    mdm=dl.where((dl>du)&(dl>0),0.).ewm(alpha=1/14,adjust=False).mean()
    feat['tec_adx']=safe(abs(pdm-mdm),pdm+mdm).ewm(alpha=1/14).mean()
    feat['tec_di']=safe(pdm-mdm,atr)
    typ=(c+h+l)/3
    feat['tec_cci']=safe(typ-typ.rolling(20).mean(),.015*typ.rolling(20).apply(lambda v:np.mean(abs(v-v.mean())),raw=True))
    for k in (1,5,15,30,60,120,180):
        feat['intra_first'+str(k)]=r['first'+str(k)]
        feat['intra_last'+str(k)]=r['last'+str(k)]
    feat['intra_h4']=r.h4
    feat['intra_first_last']=r.first60*r.last60
    feat['intra_pressure']=r.last30-r.first30
    feat['intra_mid']=dr-r.first60-r.last60
    feat['intra_spread_impulse']=safe(r.endspread,r.spread)
    feat['tec_keltner']=safe(c-c.ewm(span=20,adjust=False).mean(),atr)
    for k in (2,3,5,10,20,40,63,126,252):
        n=str(k);m=max(2,int(.8*k))
        win=lambda z:z.rolling(k,min_periods=m)
        vol=win(ret).std()
        feat['trend_roc'+n]=1e4*np.log(c/c.shift(k))
        feat['trend_t'+n]=safe(win(ret).mean(),vol)*k**.5
        feat['trend_intraday'+n]=win(dr).mean()
        feat['trend_win'+n]=win(np.sign(dr)).mean()
        feat['trend_gap'+n]=win(gap).mean()
        feat['trend_ema'+n]=safe(c-c.ewm(span=k,adjust=False,min_periods=m).mean(),atr)
        feat['trend_draw'+n]=1e4*np.log(c/win(h).max())
        feat['trend_rebound'+n]=1e4*np.log(c/win(l).min())
        feat['vol_sd'+n]=vol
        feat['vol_rv'+n]=win(r.rv).mean()
        if k in [5,20,63]:
            hi=win(h).max();lo=win(l).min()
            feat['tec_stoch'+n]=safe(c-lo,hi-lo)
            feat['tec_donch'+n]=safe(c-hi.shift(),atr)
            feat['tec_will'+n]=safe(hi-c,hi-lo)
            feat['tec_bb'+n]=safe(c-win(c).mean(),win(c).std())
            feat['tec_bw'+n]=4*win(c).std()/win(c).mean()
            feat['vol_vov'+n]=win(r.rv).std()
            feat['vol_comp'+n]=safe(r.rv,win(r.rv).mean())
            feat['vol_down'+n]=np.sqrt(win(dr.clip(upper=0)**2).mean())
            feat['vol_up'+n]=np.sqrt(win(dr.clip(lower=0)**2).mean())
            feat['vol_jump'+n]=win(r.jump).mean()
            feat['vol_skew'+n]=win(ret).apply(window_shape, raw=True, args=(3,))
            feat['vol_kurt'+n]=win(ret).apply(window_shape, raw=True, args=(4,))
            feat['vol_tail'+n]=safe(win(ret).min(),vol)
            if k>=20:
                yh=1e4*np.log(h/o);yl=1e4*np.log(l/o)
                rs=yh*(yh-dr)+yl*(yl-dr)
                coeff=.34/(1.34+(k+1)/(k-1))
                feat['vol_yz'+n]=np.sqrt((win(gap).var()+coeff*win(dr).var()+(1-coeff)*win(rs).mean()).clip(lower=0))
                feat['vol_pk'+n]=np.sqrt(win(width**2).mean()/(4*np.log(2)))
                feat['vol_gk'+n]=np.sqrt(win((width**2)*.5-(2*np.log(2)-1)*dr**2).mean().clip(lower=0))
                feat['vol_rs'+n]=np.sqrt(win(rs).mean().clip(lower=0))
                feat['stat_gap'+n]=win(gap).corr(dr)
                feat['stat_overnight'+n]=win(dr.shift()).corr(gap)
                feat['stat_ar'+n]=win(dr).corr(dr.shift())
                feat['stat_rho'+n]=win(ret).corr(ret.shift())
                feat['stat_cluster'+n]=win(abs(ret)).corr(abs(ret.shift()))
                feat['stat_flip'+n]=win((dr*dr.shift()<0).astype(float)).mean()
                feat['stat_slope'+n]=win(dr).cov(gap)/(1+win(gap).var())
                feat['stat_drift'+n]=safe(win(dr).mean(),win(dr).std())
                feat['stat_run'+n]=win(np.sign(dr)).sum()/np.sqrt(k)
    feat['vol_squeeze']=safe(feat['vol_sd5'],feat['vol_sd63'])
    feat['vol_expand']=safe(feat['vol_rv5'],feat['vol_rv20'])
    feat['vol_ewma']=np.sqrt(ret.pow(2).ewm(alpha=.06,adjust=False).mean())
    # Fixed asymmetric GJR-type recursion, initialized independently of future data.
    gvar=100.**2
    vals=[]
    for v in ret:
        if np.isfinite(v):gvar=100.+.87*gvar+(.06+.08*(v<0))*v*v
        vals.append(gvar**.5)
    feat['vol_gjr']=vals
    for lag in range(1,11):
        feat[f'lag_oc{lag}']=dr.shift(lag-1)
        feat[f'lag_gap{lag}']=gap.shift(lag-1)
        feat[f'lag_abs{lag}']=dr.abs().shift(lag-1)
    z=pd.DataFrame(feat,index=r.index)
    return z.shift(1)

def snapshots(d,edge,width,cols):
    """Right-exclusive history. Contains no bar starting at edge or later."""
    idx=pd.DatetimeIndex(edge).as_unit('ns')
    look=idx.asi8[:,None]-np.arange(width,0,-1,dtype='int64')*60_000_000_000
    ix=pd.DatetimeIndex(look.reshape(-1),tz='UTC')
    pos=d.index.get_indexer(ix)
    return {col:np.where(pos>=0,d[col].to_numpy(dtype=float)[pos],np.nan).reshape(len(edge),width) for col in cols}

def entropy_bits(b):
    def ent(count):
        p=count/count.sum(axis=1,keepdims=True).clip(min=1)
        return -(p*np.log2(np.maximum(p,1e-10))).sum(axis=1)
    def H(a,k):return ent(np.stack([(a==i).sum(1) for i in range(k)],axis=1))
    e=H(b,2)
    joint=H(b[:,1:]*2+b[:,:-1],4)
    code=b[:,:-2]*4+b[:,1:-1]*2+b[:,2:]
    return e,joint-e,2*e-joint,H(code,8)

def signal_blocks(x):
    """A fixed linear bank and nonlinear path statistics, evaluated inside each row."""
    out={}
    a=x[:,-128:]
    complete=np.isfinite(a).all(1)
    a=np.where(np.isfinite(a),a,0.)
    sd=np.sqrt(np.mean(a*a,axis=1))+.02
    a=np.clip(a/sd[:,None],-12.,12.)
    p=a.cumsum(axis=1)
    for k in (1,2,3,5,10,20):
        u=a[:,:-k];v=a[:,k:]
        out['stat_ac'+str(k)]=safe((u*v).mean(1),u.std(1)*v.std(1))
    rho=out['stat_ac1']
    out['stat_pac2']=safe(out['stat_ac2']-rho**2,1-rho**2)
    out['stat_hurst']=np.log((p.max(1)-p.min(1)+.01)/(a.std(1)+.01))/np.log(128)
    out['stat_katz']=np.log(128)/np.maximum(.1,np.log(128)+np.log((abs(p-p[:,0,None]).max(1)+.01)/(abs(a).sum(1)+.01)))
    b=(a>0).astype(int)
    for k,v in zip(['h','cond','mi','word'],entropy_bits(b)):out['stat_'+k]=v
    # Ordinal entropy on triples.
    perm=np.argsort(np.lib.stride_tricks.sliding_window_view(p,3,axis=1),axis=2,kind='stable')
    order=perm[:,:,0]*3+perm[:,:,1]
    pr=np.stack([(order==i).mean(1) for i in (1,2,3,5,6,7)],axis=1)
    out['stat_perm']=-(pr*np.log(np.maximum(pr,1e-12))).sum(1)/np.log(6)
    for k in [2,3]:
        v=np.lib.stride_tricks.sliding_window_view(a[:,-48:],k,axis=1)[:,:46]
        close=np.ones((len(a),46,46),dtype=bool)
        for j in range(k):
            close&=abs(v[:,:,None,j]-v[:,None,:,j])<.3
        out['stat_phi'+str(k)]=np.log(close.mean(2)).mean(1)
        out['stat_rec'+str(k)]=(close.sum((1,2))-46)/2070
    out['stat_apen']=out['stat_phi2']-out['stat_phi3']
    out['stat_sampen']=np.log((out['stat_rec2']+.0005)/(out['stat_rec3']+.0005))
    spec=abs(np.fft.rfft(a,axis=1))[:,1:]**2
    frac=spec/(spec.sum(1,keepdims=True)+1e-10)
    out['freq_entropy']=-(frac*np.log(frac+1e-10)).sum(1)
    out['freq_centroid']=frac@np.linspace(1/128,.5,64)
    out['freq_peak']=frac.max(1)
    out['freq_low']=frac[:,:8].sum(1)
    for j,w in enumerate(pywt.wavedec(a,'db2',axis=1,level=4,mode='symmetric')):
        out['freq_wave'+str(j)]=np.sqrt((w*w).mean(1))
        out['freq_tail'+str(j)]=w[:,-1]
    out['freq_flips']=np.mean(b[:,1:]!=b[:,:-1],axis=1)
    out['freq_scale']=np.log((np.std(a.reshape(len(a),16,8).sum(2),axis=1)+.05)/(np.std(a,axis=1)+.05))/np.log(8.)
    for j in (0.03,.15,.4):
        base=p[:,0].copy()
        for v in p[:,1:].T:base+=j*(v-base)
        out['state_lag'+str(int(j*100))]=p[:,-1]-base
    for k in (8,32):
        out['state_jump'+str(k)]=np.log((.01+a[:,-k:].std(1))/(.01+a[:,:-k].std(1)))
        out['state_mean'+str(k)]=a[:,-k:].mean(1)-a[:,:-k].mean(1)
    drift=p-np.arange(1,129)*p[:,-1,None]/128
    out['state_change']=np.argmax(abs(drift),axis=1)
    out['state_cusum']=np.max(abs(drift),axis=1)/np.sqrt(128)
    # deterministic echo-state reservoir with independent recurrent states for each day
    rng=np.random.default_rng(550)
    W=rng.normal(size=(24,24));W*=.82/max(abs(np.linalg.eigvals(W)))
    bias=rng.normal(scale=.13,size=24)
    F=rng.normal(scale=.28,size=(2,24))
    a0=np.zeros((len(a),24))
    for t in a.T:a0=.4*a0+.6*np.tanh(a0@W+np.c_[t,abs(t)]@F+bias)
    for j,col in enumerate(a0.T):out['res_'+str(j)]=col
    for key in out:out[key]=np.where(complete,out[key],np.nan)
    return out


def premkt(d,s,prior):
    end=s.open-ONE
    cols=['b_open','a_open','b_close','a_close','b_high','a_high','b_low','a_low']
    cols+=[k for k in ('b_volume','a_volume','ticks') if k in d]
    a=snapshots(d,end,900,cols)
    close=(a['b_close']+a['a_close'])/2
    op=(a['b_open']+a['a_open'])/2
    hi=(a['b_high']+a['a_high'])/2
    lo=(a['b_low']+a['a_low'])/2
    spread=a['a_close']-a['b_close']
    dlog=np.diff(np.log(close),axis=1,prepend=np.log(op[:,:1]))*1e4
    price=close[:,-1]
    out={}
    out['pre_gap']=1e4*np.log(price/prior.close)
    out['pre_pd_high']=1e4*np.log(price/prior.high)
    out['pre_pd_low']=1e4*np.log(price/prior.low)
    out['pre_gapscale']=safe(out['pre_gap'],prior.rv)
    out['pre_vs_body']=safe(out['pre_gap'],1.+1e4*np.abs(np.log(prior.close/prior.open)))
    out['pre_spread']=spread[:,-1]
    out['pre_spread_bp']=1e4*spread[:,-1]/price
    out['pre_last_m1']=dlog[:,-1]
    out['pre_span_1']=1e4*np.log(hi[:,-1]/lo[:,-1])
    out['pre_gap_last30']=out['pre_gap']*np.sign(prior.last30)
    out['pre_gap_ret']=out['pre_gap']*np.sign(prior.close-prior.open)
    out['pre_abs']=np.abs(out['pre_gap'])
    out['pre_gap_spread']=safe(out['pre_gap'],1+out['pre_spread'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for k in [3,5,10,15,30,59,60,90,120,240,389,600,840]:
            r=dlog[:,-k:]
            mid=close[:,-k:]
            width=spread[:,-k:]
            name=str(k)
            rv=np.sqrt(np.nansum(r**2,1))
            mx=np.nanmax(hi[:,-k:],axis=1)
            mn=np.nanmin(lo[:,-k:],axis=1)
            z=1e4*np.log(price/op[:,-k])
            valid=np.isfinite(mid).sum(1)>=max(2,int(.75*k))
            out['mom_r'+name]=z
            out['mom_z'+name]=np.where(valid,safe(z,rv+1),np.nan)
            out['mom_loc'+name]=np.where(valid,safe(price-mn,mx-mn)-.5,np.nan)
            out['mom_eff'+name]=np.where(valid,safe(z,np.nansum(abs(r),1)+1),np.nan)
            if k not in [5,15,30,60,120,240,840]:continue
            for key,arr in {
                'vpre_rv':rv,'vpre_range':1e4*np.log(mx/mn),'vpre_down':np.sqrt(np.nansum(r.clip(max=0)**2,1)),
                'vpre_tail':np.nanmax(abs(r),1),'vpre_pressure':safe(np.nansum(r*abs(r),axis=1),1+rv**2),
                'vpre_dist':safe(price-np.nanmean(mid,1),np.nanstd(mid,1)+.01),
                'micro_mean':np.nanmean(width,1),'micro_sd':np.nanstd(width,1),
                'micro_q90':np.nanquantile(width,.9,axis=1),'micro_impulse':width[:,-1]-np.nanmedian(width,1),
                'micro_quoteimb':np.nanmean(np.sign(np.diff(a['b_close'][:,-k:],axis=1))-np.sign(np.diff(a['a_close'][:,-k:],axis=1)),1),
                'micro_signed':np.nanmean((width-np.nanmean(width,1,keepdims=True))*np.sign(r),1),
                'micro_flat':np.nanmean(np.where(np.isfinite(r),r==0,np.nan),axis=1),
                'micro_pressure':safe(np.nansum(r/(.01+width),1),np.nansum(abs(r)/(.01+width),1)+.1)
            }.items():
                out[key+name]=np.where(valid,arr,np.nan)
            if 'b_volume' in a and 'a_volume' in a:
                # Quoted side sizes only, never assumed to represent transactions.
                b=a['b_volume'][:,-k:];u=a['a_volume'][:,-k:]
                q=np.where((b+u)>0,(b-u)/(b+u),np.nan)
                out['quote_size'+name]=np.where(valid,np.nanmean(q,1),np.nan)
                out['quote_weight'+name]=np.where(valid,safe(np.nansum(r*q,1),np.nansum(abs(r),1)+1),np.nan)
                out['quote_vol'+name]=np.where(valid,np.log1p(np.nanmean(b+u,1)),np.nan)
        for k,m,tag in [(900,690,'evening'),(690,389,'asia'),(389,120,'europe'),(120,60,'early'),
                          (60,59,'before_data'),(59,54,'data5'),(59,44,'data15'),(44,14,'after'),(14,0,'auction')]:
            block=dlog[:,-k:(-m or None)]
            valid=np.isfinite(block).sum(1)>=max(1,int(.75*(k-m)))
            out['time_r_'+tag]=1e4*np.log(close[:,-1-m]/op[:,-k])
            out['time_rv_'+tag]=np.where(valid,np.sqrt(np.nansum(block**2,1)),np.nan)
            out['time_imb_'+tag]=np.where(valid,np.nanmean(np.sign(block),1),np.nan)
        out['time_accel']=out['mom_r15']-.5*out['mom_r30']
        out['time_overnight_reversal']=out['pre_gap']*out['mom_r60']
        out['time_diff']=out['time_r_asia']-out['time_r_europe']
        out['time_alignment']=np.sign(out['time_r_asia'])*np.sign(out['time_r_europe'])
        out['time_data_drift']=np.sign(out['time_r_data5'])*out['time_r_after']
        out['time_compression']=safe(out['vpre_rv30'],out['vpre_rv120'])
        out['time_end_reversal']=out['mom_r30']*prior.last30
        out.update(signal_blocks(dlog))
    return pd.DataFrame(out,index=s.index)

def session_frame(d,s,r=None):
    if r is None:r=rth_daily(d,s)
    z=pd.concat([history_features(r),calendar_features(s),premkt(d,s,r.shift(1))],axis=1)
    z['mix_gap_ret']=z.pre_gap*z.pa_oc
    z['mix_gap_trend']=z.pre_gap*z.trend_t20
    z['mix_sign']=np.sign(z.pa_oc)*np.sign(z.pre_gap)
    z['mix_shock']=z.pre_gapscale*z.vol_squeeze
    z['mix_impulse']=safe(z.pre_gap,z.vol_rv20)
    z['mix_break']=np.sign(z.pre_pd_high)+np.sign(z.pre_pd_low)
    z['mix_recoil']=z.pre_gap*z.tec_rsi
    z['mix_mom']=z.mom_z30*z.trend_t20
    z['mix_bear']=z.pre_gap*(z.trend_t63<-.5).astype(int)
    z['mix_tail']=z.vol_tail20*z.pre_gapscale
    z['mix_pos']=z.tec_bb20*z.mom_z60
    z['mix_overnight']=safe(z.vpre_rv240,z.vol_rv20)
    z['mix_spread']=safe(z.micro_mean30,z.micro_sp)
    z['mix_range']=safe(z.vpre_range120,z.pa_width)
    z['mix_opex']=z.pre_gap*z.cal_expiry_proxy
    z['mix_tom']=z.pre_gap*z.cal_tom
    z['mix_reversal']=z.tec_bb5*z.mom_eff60
    z['mix_session']=z.pa_eff*z.time_data_drift
    z['mix_jump']=z.vol_jumps*z.pre_gap
    z['mix_age']=z.pre_gap*z.cal_since_break
    z['mix_crowd']=np.sign(z.trend_t5)+np.sign(z.trend_t20)+np.sign(z.pre_gap)+np.sign(z.mom_r60)
    # Benchmark context for D22 and S24 (US500 only).
    for v in range(1,6):
        z[f'state_oday{v}']=z.pa_oc.shift(v-1).clip(-450,450)
    for k in [20,63]:
        w=z.pa_oc.rolling(k,min_periods=k-3)
        z[f'state_avg{k}']=w.mean()
        z[f'state_std{k}']=w.std()
    z['state_overnight_momentum']=z.mom_r240
    require(z.index.is_unique and z.columns.is_unique,'KEYS')
    return z.astype(float).replace([np.inf,-np.inf],np.nan)

def join_features(z,old):
    return pd.concat([z,old],axis=1).astype(float).replace([np.inf,-np.inf],np.nan)

def produce(d,s):
    r=rth_daily(d,s)
    z=session_frame(d,s,r)
    legacy,terminal=rth_legacy(d,s)
    p=overnight_legacy(d,s)
    return join_features(z,pd.concat([legacy,p],axis=1)),terminal,r

def create(root,target,reuse=False):
    from .history import example_labels
    d=devbars(root)
    s=schedule(d.index.min(),d.index.max())
    target.mkdir(exist_ok=True,parents=True)
    require(not (target/'features.parquet').exists(),'EXISTING_FEATURES')
    if not reuse:
        y=example_labels(d,s)
        z,T,r=produce(d,s)
        y.to_parquet(target/'labels.parquet')
        r.to_parquet(target/'daily.parquet')
        T.to_frame('terminal').to_parquet(target/'terminal.parquet')
    else:
        z=join_features(session_frame(d,s,pd.read_parquet(target/'daily.parquet')),pd.read_parquet(target/'legacy.parquet'))
    require(z.index.equals(s.index) and z.columns.is_unique,'INDEX')
    z.to_parquet(target/'features.parquet')
    save(target/'provenance.json',dict(version=PLAN['name'],inputs=digest(root/'development/M1.parquet'),
      features=code_hashes(),hashes={p.name:digest(p) for p in target.glob('*.parquet')}))
    print('FEATURES',z.shape,len(z.columns),z.index.min(),z.index.max())

if __name__=='__main__':
    import sys
    create(Path(sys.argv[1]),Path(sys.argv[2]),'--reuse' in sys.argv)

