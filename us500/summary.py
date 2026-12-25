"""Reporting-only statistics. No decisions or parameter selection are made in this module."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.special import xlogy
from .core import ONE,SEED,now,save,read,require,digest,PLAN,schedule
from .metrics import hit,stats,bins,direction,block_report
from .walk import Sample
from .portable import roots
from .scale import scale_path,performance
from .specs import RULES
from .economics import longest

def phase(lab,final):
    base=lab/'test' if final else lab
    folder=base/'stage'
    if final:
        obj=Sample(pd.read_parquet(folder/'features.parquet'),pd.read_parquet(folder/'labels.parquet'),
            pd.read_parquet(folder/'terminal.parquet').terminal.to_numpy(float))
    else:obj=Sample.development(folder)
    meta=base/'forward' if final else lab/'research/development'
    p=pd.read_parquet(meta/'OOF.parquet')
    require(p.index.equals(obj.ix),'REPORT_KEYS')
    return obj,p,pd.read_csv(meta/'leaderboard.csv',index_col=0),pd.read_parquet(folder/'daily.parquet')

def regime(x):
    # All fields are strictly pre-open and use training-free thresholds.
    state=np.select([x.vol_squeeze>1.45,x.trend_t20>=.80,x.trend_t20<=-.80,x.vol_squeeze<.70],
                ['Stres','Trend wzrostowy','Trend spadkowy','Kompresja'],default='Bez trendu')
    missing=x[['vol_squeeze','trend_t20']].isna().any(axis=1)
    return pd.Series(state,index=x.index).where(~missing,'Brak cech')

def assumptions(d,p,key):
    ix=d.ix
    a=d.x
    votes=p[['A1','A2','A3','A4','A5','A6','A6_GB','A7','F501','F502','F502P','PD19','E11','S17']]
    z=d.y[['issue','cutoff','open_ts','end_ts','ord','eligible','y','pre','o','c','ao','bo','ac','bc','bps','session_len']].copy()
    z['regime']=regime(a)
    z['weekday']=ix.dayofweek
    z['quarter']=ix.to_period('Q').astype(str)
    z['year']=ix.year
    z['month']=ix.to_period('M').astype(str)
    z['p']=p[key]
    z['side']=direction(p[key])
    z['confidence']=np.maximum(z.p,1.-z.p)
    z['correct']=pd.Series(hit(d.sign,z.p.to_numpy()),index=ix).astype('boolean').where(z.eligible)
    z['margin']=np.sign(z.y)*(z.p-.5)*2.
    z['vote_up']=(votes>=.5).mean(1)
    z['disagreement']=2.*np.minimum(z.vote_up,1.-z.vote_up)
    z['spread_in']=z.ao-z.bo;z['spread_out']=z.ac-z.bc
    z['reverse_gap']=(np.sign(a.pre_gap)!=np.sign(a.pa_oc))
    z['pre_gap']=a.pre_gap;z['prior_session']=a.pa_oc
    z['gap_state']=np.select([a.pre_gapscale.abs()>1.,a.pre_gapscale.abs()>.5],
                            ['Duża luka','Średnia luka'],default='Mała luka')
    z['vol_state']=np.select([a.vol_squeeze>1.25,a.vol_squeeze<.75],
                            ['Ekspansja','Kompresja'],default='Typowa zmienność')
    z['direction_true']=np.select([z.y>0,z.y<0,z.y==0],['UP','DOWN','FLAT'],default='UNAVAILABLE')
    z['confidence_bin']=pd.cut(z.confidence,[.499999,.525,.55,.575,.60,.625,.65,.70,.75,.80,1.],
                                labels=['50–52.5','52.5–55','55–57.5','57.5–60','60–62.5','62.5–65','65–70','70–75','75–80','80–100'])
    return z

def vector_segments(events,frame):
    """Output long compact tables for the complete model registry."""
    matrix=frame.to_numpy(dtype=float)
    y=events.y.to_numpy()
    idx=frame.columns
    h=hit(y,matrix)
    for kind in ['year','quarter','month','regime','weekday','direction_true','gap_state','vol_state']:
        by=events[kind].astype(str)
        for group in sorted(by.unique()):
            take=(by==group).to_numpy()
            n=int(take.sum())
            m=matrix[take];g=h[take]
            true=y[take]
            selected=(true!=0)
            up=true>0;down=true<0
            stats0=dict(dimension=kind,tag=group,id=idx,n=n,hits=g.sum(0),accuracy=g.mean(0),
                predicted_up=(m>=.5).mean(0),always_up=up.mean(),
                recall_up=g[up].mean(0) if up.any() else np.nan,
                recall_down=g[down].mean(0) if down.any() else np.nan,
                brier=((m[selected]-up[selected,None])**2).mean(0) if selected.any() else np.nan)
            yield pd.DataFrame(stats0)

def reliability(y,p):
    """Probability and conditional direction reliability for every model."""
    idx=p.columns
    m=p.to_numpy()
    good=y!=0
    z=m[good]
    h=hit(y[good],z)
    for label,values,actual in [('p_up',z,(y[good]>0)[:,None]),
                              ('confidence',np.maximum(z,1.-z),h)]:
        group=(values*10).astype(np.int8).clip(0,9)
        for j in range(0 if label=='p_up' else 5,10):
            mask=group==j
            n=mask.sum(0);keep=n>0
            nums=(mask*values).sum(0)
            hits=(mask&actual).sum(0)
            yield pd.DataFrame(dict(id=idx[keep],measure=label,bin=j,n=n[keep],
                   predicted=nums[keep]/n[keep],observed=hits[keep]/n[keep]))

def error_slices(ev):
    groups=[]
    for field in ['year','quarter','month','regime','weekday','vol_state','gap_state','confidence_bin','direction_true','missing_block','disagree_group']:
        for tag,z in ev.groupby(field,observed=True):
            info=stats(z.y.values,z.p.values)
            groups.append(dict(dimension=field,tag=str(tag),**info,mean_bps=z.bps.mean(),
                med_abs=z.bps.abs().median(),up=(z.y>0).mean(),mean_confidence=z.confidence.mean(),
                confidence_gap=z.confidence.mean()-info['acc']))
    return pd.DataFrame(groups)

def feature_drift(d,p,key,fields,mask):
    records=[]
    a=d.x[fields].copy()
    a['p_up']=p[key]
    eligible=d.labels
    for _,q in d.folds(0,1):
        ids=q[mask[q]&eligible[q]]
        if not len(ids):continue
        ref=np.flatnonzero((d.ord<d.ord[q[0]]-1)&eligible&(d.ix>='2022-01-01'))[-252:]
        if len(ref)<100:continue
        for col in a:
            x=a[col].to_numpy()
            before=x[ref];now=x[ids]
            normal=before[np.isfinite(before)]
            if len(normal)<60:continue
            boundaries=np.unique(np.quantile(normal,np.arange(.2,1.,.2)))
            def freq(v):
                hitbins=np.where(np.isfinite(v),np.digitize(v,boundaries),len(boundaries)+1)
                counts=np.bincount(hitbins,minlength=len(boundaries)+2)+.5
                return counts/counts.sum()
            f=freq(before);g=freq(now)
            psi=((g-f)*np.log(g/f)).sum()
            records.append(dict(month=str(d.ix[ids[0]].to_period('M')),field=col,n=len(ids),psi=psi,
                ref_n=len(ref),mean_before=normal.mean(),mean_after=np.nanmean(now) if np.isfinite(now).any() else np.nan,
                missing_now=(~np.isfinite(now)).mean(),missing_before=(~np.isfinite(before)).mean()))
    return pd.DataFrame(records)

def scientific(d,ix):
    x=d.sign[ix]
    r=d.ret[ix]
    records=[]
    for lag in (1,2,3,5,10,20):
        pairs=d.ord[ix][lag:]-d.ord[ix][:-lag]==lag
        a=x[:-lag][pairs];b=x[lag:][pairs]
        require(pairs.sum()>2,'SERIAL_SAMPLE')
        both=(a!=0)&(b!=0)
        tab=np.zeros((2,2))
        np.add.at(tab,((a[both]>0).astype(int),(b[both]>0).astype(int)),1)
        joint=tab/max(1,tab.sum())
        independent=joint.sum(0)[None,:]*joint.sum(1)[:,None]
        info=(xlogy(joint,joint/np.maximum(independent,1e-12))).sum()/np.log(2)
        uncond=-xlogy(joint.sum(0),joint.sum(0)).sum()/np.log(2)
        def ac(x):
            return np.corrcoef(x[:-lag][pairs],x[lag:][pairs])[0,1]
        records.append(dict(lag=lag,n=int(pairs.sum()),direction_ac=ac(x),return_ac=ac(r),
            abs_ac=ac(np.abs(r)),square_ac=ac(r*r),p_up_after_up=tab[1,1]/max(1.,tab[1].sum()),
            p_up_after_down=tab[0,1]/max(1.,tab[0].sum()),mi_bits=info,entropy=uncond,conditional_entropy=uncond-info))
    return pd.DataFrame(records)

def streaks(ev):
    wrong=~ev.correct.to_numpy(dtype=bool)
    start=(ev.ord.diff()!=1).to_numpy()
    seq=np.cumsum(start|np.r_[True,wrong[:-1]!=wrong[1:]])
    rows=[]
    for group,v in ev.groupby(seq):
        rows.append(dict(start=str(v.index[0].date()),last=str(v.index[-1].date()),n=len(v),
             correct=bool(v.correct.iloc[0]),avg_confidence=v.confidence.mean()))
    return pd.DataFrame(rows)

def make(lab,out,final=False):
    d,p,board,daily=phase(lab,final)
    picks=read(lab/'locked/choices.json')
    key=picks['primary']
    expected=read(lab/'transfer.json')['primary'] if (lab/'transfer.json').exists() else board.index[0]
    require(key==expected,'PICK_CHANGED')
    if final:period=d.ix>='2026'
    else:period=(d.ix>='2023')&(d.ix<'2026')
    mask=d.labels&period
    root=lab/'test' if final else lab/'locked'
    table=read(root/'champion.json')
    fields=next(iter(table['months'].values()))['model']['fields']
    f=assumptions(d,p,key)
    f['missing_block']=np.where(d.x[fields].isna().any(axis=1),'Niepełne cechy','Pełne cechy')
    f['disagree_group']=np.where(f.disagreement>=.7,'Podział głosów','Zgodność')
    freq=scale_path(d,daily,p[key])
    level,interval=performance(d,freq,final)
    f=f.join(freq)
    elapsed=f.loc[period].copy()
    include=f.loc[mask].copy()
    out.mkdir(exist_ok=False,parents=True)
    elapsed.to_csv(out/'days.csv',index_label='date',float_format='%.10g')
    elapsed.to_parquet(out/'days.parquet')
    level.to_csv(out/'price_quality.csv',index=False)
    save(out/'interval.json',interval)
    error_slices(include).to_csv(out/'breakdown.csv',index=False)
    feature_drift(d,p,key,fields,mask).to_csv(out/'drift.csv',index=False)
    scientific(d,mask).to_csv(out/'serial.csv',index=False)
    streaks(include).to_csv(out/'streaks.csv',index=False)
    worst=include.loc[~include.correct].sort_values('confidence',ascending=False)
    worst.to_csv(out/'failures.csv',index_label='date',float_format='%.9g')
    frame=p.loc[mask]
    segments=pd.concat(vector_segments(include,frame),ignore_index=True)
    segments.to_parquet(out/'segments.parquet',index=False)
    cal=pd.concat(reliability(d.sign[mask],frame),ignore_index=True)
    cal.to_parquet(out/'calibration.parquet',index=False)
    # Exact duplicates count as attempted configurations but not as independent signals.
    votes=direction(frame.values)
    unique=len(np.unique(np.packbits((votes>0).T,axis=1),axis=0))
    prob_uniques=pd.util.hash_pandas_object(frame.T,index=False).nunique()
    summary=dict(utc=now(),n=int(mask.sum()),calendar=int(period.sum()),chosen=key,models=len(board),
       distinct_directions=unique,distinct_scores=int(prob_uniques),eligible_predictions=int(mask.sum()*len(board)),
       segments=len(segments),calibration_rows=len(cal),measurements={p.name:digest(p) for p in out.iterdir() if p.is_file()})
    save(out/'receipt.json',summary)
    print(summary['n'],summary['models'],unique,prob_uniques,flush=True)
if __name__=='__main__':
    import sys
    lab=Path(sys.argv[1])
    final='--test' in sys.argv
    make(lab,lab/'report'/('test' if final else 'development'),final)

