"""Read-only, post-selection economic and source diagnostics. No new model search."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from us500.core import require,read,digest,now,save,schedule
from us500.lock import verify,verify_files
from us500.portable import probability
from us500.metrics import direction

def scaled_weights(candidate,reference,exposure):
    """Use only the last 21 exposures or 63 return pairs before the session."""
    require(candidate.index.equals(reference.index) and candidate.index.equals(exposure.index),'CLOCK')
    require(exposure.dropna().between(0.,1.).all(),'EXPOSURE')
    past=exposure.rolling(21,min_periods=21).mean().shift(1)
    ratio=candidate.rolling(63).std().shift(1)/reference.rolling(63).std().shift(1).replace(0.,np.nan)
    return pd.DataFrame(dict(exp21=past,vol63=ratio.clip(0.,1.)))

def paired(a,b,size=5,n=9999):
    """Moving-block CI for paired mean daily return difference in bp."""
    d=np.asarray(a)-np.asarray(b)
    require(a.index.equals(b.index) and np.isfinite(d).all() and len(d)>=size,'PAIRED')
    rng=np.random.default_rng(202612)
    levels=[]
    for i in range(0,n,300):
        start=rng.integers(len(d),size=(min(300,n-i),(len(d)+size-1)//size))
        idx=(start[:,:,None]+np.arange(size))%len(d)
        levels.extend(d[idx.reshape(len(start),-1)[:,:len(d)]].mean(axis=1))
    low,high=np.quantile(levels,[.025,.975])
    return dict(mean_gap_bp=d.mean()*10000,low_bp=low*10000,high_bp=high*10000)

def economics(lab,key,out):
    inputs=[]
    for phase,path in [('development',lab/'risk'),('test',lab/'test/risk')]:
        verify_files(path,read(path/'receipt.json')['hashes'])
        eq=pd.read_csv(path/'equity.csv',parse_dates=['date'],index_col='date')
        p=eq[[key,'UP','SPY_NAV_TR','A5']].pct_change(fill_method=None).iloc[1:].copy()
        clock=schedule(p.index.min(),p.index.max())
        book=pd.read_parquet(path/'trades_base.parquet')
        rows=book.loc[book.model.eq(key)]
        require(rows.index.equals(p.index) and p.index.equals(clock.index),'DIFFERENT_DATES')
        np.testing.assert_allclose(rows.net/rows.opening,p[key],rtol=0,atol=1.e-10)
        p['exposure']=rows.notional/rows.opening*rows.minutes/((clock.close-clock.open).dt.total_seconds()/60.)
        p['phase']=phase
        inputs.append(p)
    daily=pd.concat(inputs)
    require(daily.index.is_unique and daily.index.is_monotonic_increasing,'OVERLAP')
    weights=scaled_weights(daily[key],daily.SPY_NAV_TR,daily.exposure)
    daily=daily.join(weights)
    for k in weights:daily['SPY_'+k]=weights[k]*daily.SPY_NAV_TR
    daily.to_csv(out/'paths.csv',index_label='date')
    audit=[]
    for phase,z in daily.groupby('phase'):
        # Keep identical sessions for all comparisons. The first 63 development days only initialize weights.
        z=z.dropna(subset=['SPY_exp21','SPY_vol63'])
        for k,w in [(key,'exposure'),('UP',None),('A5',None),('SPY_NAV_TR',None),('SPY_exp21','exp21'),('SPY_vol63','vol63')]:
            a=z[k]
            if a.isna().any():continue
            curve=np.r_[1.,(1+a).cumprod()]
            audit.append(dict(phase=phase,control=k,n=len(a),begin=str(z.index[0].date()),last=str(z.index[-1].date()),
                ret=curve[-1]-1,end_pln=50000.*curve[-1],weight=z[w].mean() if w else (1. if k=='SPY_NAV_TR' else np.nan),
                maxdd=1.-np.min(curve/np.maximum.accumulate(curve)),vol=a.std()*np.sqrt(252),
                **paired(z[key],a)))
    metrics=pd.DataFrame(audit)
    metrics.to_csv(out/'weights.csv',index=False)
    print(metrics[metrics.phase.eq('test')][['control','n','ret','weight','vol','mean_gap_bp','low_bp','high_bp']].round(5).to_string(index=False))

def compare_sources(lab,key,out):
    """Attribute disagreements along the path X_A -> X_B -> fitted B on X_B.
    This is an order-dependent sensitivity. No third series or new accuracy test.
    """
    folder=lab/'report/history'
    a,b=[pd.read_parquet(folder/f) for f in ('historical.parquet','external.parquet')]
    z=a.loc[a.eligible & a.phase.ne('warmup')].join(b.loc[b.eligible].add_suffix('_other'),how='inner')
    require(len(z)>0 and (z.phase==z.phase_other).all(),'COMMON_SESSIONS')
    m=read(lab/'test/champion.json')['months']
    fields=list(m[max(m)]['model']['fields'])
    x,y=[pd.read_parquet(lab/f,columns=fields).loc[z.index] for f in ('test/stage/features.parquet','replication/features.parquet')]
    stats=[]
    attr=[]
    z['same_fit_sign']=0
    for month,g in z.groupby(z.index.strftime('%Y-%m')):
        model=m[month]
        require(fields==model['model']['fields'],'FEATURES')
        actual=direction(probability(model,x.loc[g.index].to_numpy()))
        np.testing.assert_array_equal(actual,g[key])
        alternate=direction(probability(model,y.loc[g.index].to_numpy()))
        z.loc[g.index,'same_fit_sign']=alternate
    for phase,v in z.groupby('phase'):
        q=x.loc[v.index]
        r=y.loc[v.index]
        for field in fields:
            feat=pd.concat([q[field],r[field]],axis=1,keys=['x','y']).dropna()
            corr=feat.x.corr(feat.y,method='spearman') if feat.nunique().min()>1 else np.nan
            std=(feat.x-feat.y).abs().median()/feat.x.std() if feat.x.std()>0. else np.nan
            stats.append(dict(phase=phase,feature=field,common=len(v),complete=len(feat),spearman=corr,
                              median_abs_std=std,missing_diff=int((q[field].isna()!=r[field].isna()).sum())))
        same_label=v.y==v.y_other
        first=v[key]!=v.same_fit_sign
        second=v.same_fit_sign!=v[key+'_other']
        flips=v[key]!=v[key+'_other']
        require((first^second).equals(flips),'BINARY_DIRECTION')
        attr.append(dict(phase=phase,count=len(v),label_changed=int((~same_label).sum()),
            prediction_changed=int(flips.sum()),input_only=int((first&~second).sum()),
            fitted_only=int((~first&second).sum()),cancelled=int((first&second).sum()),
            both_correct=int(((v[key]==v.y)&(v[key+'_other']==v.y_other)).sum()),
            both_wrong=int(((v[key]!=v.y)&(v[key+'_other']!=v.y_other)).sum())))
    pd.DataFrame(stats).to_csv(out/'fields.csv',index=False)
    pd.DataFrame(attr).to_csv(out/'sensitivity.csv',index=False)
    print(attr)

def run(lab,out):
    manifest=verify(lab)
    key=manifest['champions']['primary']
    verify_files(lab/'test',read(lab/'test/receipt.json')['hashes'])
    verify_files(lab/'report/history',read(lab/'report/history/receipt.json')['hashes'])
    out.mkdir(exist_ok=False,parents=True)
    save(out/'design.json',dict(utc=now(),primary=key,script=digest(Path(__file__)),protocol=digest(lab/'freeze.json'),
        exposure=21,vol=63,block=5,B=9999,seed=202612,scope='post_hoc_diagnostics_only',fit='fixed'))
    economics(lab,key,out)
    if (lab/'report/history/external.parquet').exists():compare_sources(lab,key,out)
    save(out/'receipt.json',dict(utc=now(),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
