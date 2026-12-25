"""Magnitude and price-level task, separate from the primary binary score."""
import numpy as np
import pandas as pd
from .models import scale
from .metrics import hit,block_report
from .core import require,SEAL,PLAN,now,save,read,digest
SCALE_GROUP='D16+pa_rv+vol_rv5+vol_rv20+vol_gjr+vol_sd20+pre_abs+vpre_rv60+vpre_rv120+vpre_range120+cal_short'

def predict_positive(a,y,b,penalty=.22):
    ok=np.isfinite(y)&(y>=0)
    require(ok.sum()>=30,'INSUFFICIENT_MAGNITUDES')
    u,v=scale(a[ok],b)
    A=np.c_[np.ones(len(u)),u];B=np.c_[np.ones(len(v)),v]
    logy=np.log1p(y[ok]);n=len(logy)
    R=np.eye(A.shape[1])*n*penalty;R[0,0]=1e-8
    par=np.linalg.solve(A.T@A+R,A.T@logy)
    for _ in range(3):
        e=logy-A@par
        wt=np.minimum(1.,1./(.00001+abs(e)))
        par=np.linalg.solve(A.T@(wt[:,None]*A)+R,A.T@(wt*logy))
    res=logy-A@par
    # Conditional mean via a smearing estimator and median via a residual shift.
    median=np.maximum(0.,np.expm1(B@par+np.median(res)))
    mean=np.maximum(0.,np.exp(B@par)*np.exp(res).mean()-1)
    return median,mean

def scale_path(d,daily,p):
    require(daily.index.equals(d.ix) and len(d.ix)==len(p),'FORECAST_ORDER')
    ref=d.y.pre.to_numpy()
    true=d.y.c.to_numpy()
    ret=1e4*np.log(true/ref)
    daily_range=(1e4*np.log(daily.high/daily.low)).where(daily.fraction>=.985).to_numpy()
    mat=d.mat[:,d.fields(SCALE_GROUP)[0]]
    out=pd.DataFrame(index=d.ix,columns=['mag_med','mag_mean','mag_control','range_med','range_mean',
          'range_control','expected_bps','predicted','directional','q05','q95','interval_width_bp'],dtype=float)
    p=np.asarray(p,dtype=float)
    for t,q in d.folds(12,1):
        history=np.abs(d.ret[t])
        mag,mu=predict_positive(mat[t],history,mat[q])
        width,mean_width=predict_positive(mat[t],daily_range[t],mat[q])
        typical=np.median(history[-63:]);rmean=np.nanmedian(daily_range[t][-63:])
        # Two directions can have different conditional payoff magnitudes.
        up=np.mean(d.ret[t][d.ret[t]>0])
        dn=-np.mean(d.ret[t][d.ret[t]<0])
        if not (np.isfinite(up) and np.isfinite(dn)):up=dn=np.mean(history)
        expected=(p[q]*up-(1.-p[q])*dn)*mu/max(np.mean(history),.1)
        level=ref[q]*np.exp(expected/1e4)
        signed=ref[q]*np.exp(np.where(p[q]>=.5,mag,-mag)/1e4)
        center=out.expected_bps.to_numpy()[t]
        mult=out.mag_med.to_numpy()[t].clip(3)
        scores=np.abs((ret[t]-center)/mult)
        scores=scores[np.isfinite(scores)][-252:]
        if len(scores)>=70:
            k=min(len(scores)-1,int(np.ceil(.90*(len(scores)+1)))-1)
            offset=np.sort(scores)[k]*mag.clip(3)
        else:offset=np.full(len(q),np.nan)
        out.iloc[q]=np.column_stack([mag,mu,np.full(len(q),typical),width,mean_width,np.full(len(q),rmean),
                     expected,level,signed,ref[q]*np.exp((expected-offset)/1e4),
                     ref[q]*np.exp((expected+offset)/1e4),2.*offset])
    out['actual_move']=np.abs(d.ret);out['actual_range']=daily_range
    out['actual_close']=true;out['level_control']=ref
    return out

def performance(d,f,final=False):
    section=(d.ix>='2026') if final else ((d.ix>='2023')&(d.ix<'2026'))
    stats=[]
    for target,baseline,preds in [('actual_move','mag_control',['mag_med','mag_mean']),
            ('actual_range','range_control',['range_med','range_mean']),
            ('actual_close','level_control',['predicted','directional'])]:
        mask=section&d.labels&f[[target,baseline,*preds]].notna().all(axis=1).to_numpy()
        if not mask.any():continue
        real=f.loc[mask,target].to_numpy()
        error0=np.abs(f.loc[mask,baseline].to_numpy()-real)
        for k in preds+[baseline]:
            err=f.loc[mask,k].to_numpy()-real
            relative=error0-np.abs(err)
            b=block_report(relative,d.ord[mask],B=5000)
            stats.append(dict(target=target,key=k,n=len(err),mae=np.abs(err).mean(),
                median_ae=np.median(abs(err)),rmse=np.sqrt(np.mean(err**2)),bias=err.mean(),
                improvement=relative.mean(),lo=b['lo'][0],hi=b['hi'][0]))
    mask=section&d.labels&f[['q05','q95','actual_close']].notna().all(1).to_numpy()
    selected=f.loc[mask]
    inside=selected.actual_close.between(selected.q05,selected.q95)
    return pd.DataFrame(stats),dict(n=int(mask.sum()),contained=int(inside.sum()),rate=float(inside.mean()),
        mean_width=float((selected.q95-selected.q05).mean()),nominal=.9)

