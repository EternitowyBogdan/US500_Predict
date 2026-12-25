"""Evaluate the fixed forecasts on 2025, 2026 and their union. No training-period leaderboard."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import math
import numpy as np
import pandas as pd
from us500.core import (now, digest, read, save, require, schedule)
from us500.specs import TITLES
from us500.metrics import first_level, hit, direction, bootstrap_counts, block_report
from us500.checks import success, null_max, paired_size
from us500.selective import GOALS
from scripts.fixed_data import BOUNDARY, PROTOCOL, PRIMARY
from scripts.fixed_train import MODES
from scripts.fixed_targets import evaluate_other, evaluate_scale
from scripts.fixed_experiment import (LABELS, HORIZONS, CONTROLS, checks, hashes, period_masks,
                                     realized, full_tape)


def clean(data):
    if isinstance(data,dict):
        return {k:clean(v) for k,v in data.items()}
    if isinstance(data,(list,tuple)):
        return [clean(v) for v in data]
    if isinstance(data,(float,np.floating)) and not np.isfinite(data):
        return None
    return data


def needed(n):
    return int(math.ceil(PROTOCOL['target']*n))


def distinct(p):
    rows=np.packbits(np.asarray(p).T>=.5,axis=1)
    return int(len(np.unique(rows,axis=0)))


def independent_recount(p,y,table):
    """Independent arithmetic path. No dependency on hit(), stats() or rounding of probabilities."""
    require(p.index.equals(y.index) and table.index.equals(p.columns), 'RECOUNT_KEYS')
    v=y.to_numpy(float)
    require(np.isfinite(v).all() and np.isfinite(p.values).all(),'MISSING_OBSERVATION')
    positive=p.to_numpy()>=0.5
    tp=np.count_nonzero(positive[v>0],axis=0)
    fp=np.count_nonzero(positive[v<0],axis=0)
    tn=np.sum(v<0)-fp
    fn=np.sum(v>0)-tp
    win=tp+tn
    error=np.square(1.-p.values[v>0]).sum(0)+np.square(p.values[v<0]).sum(0)
    for name,val in dict(tp=tp,fp=fp,tn=tn,fn=fn,hits=win,n=np.full(len(win),len(v)),
                         acc=win/len(v),brier=error/np.sum(v!=0)).items():
        np.testing.assert_allclose(table[name],val,atol=1.e-12,rtol=0.)
    return int(p.size)


def complete_days(root):
    cal=pd.read_csv(root/'blind/calendar.csv',index_col='date',parse_dates=['date'])
    return cal.observed.eq(cal.expected)&cal.has_pre&cal.eligible


def board(root,p,truth,orders,in_period,complete,chosen):
    eligible=truth.notna().to_numpy()&in_period
    actual=truth.loc[eligible]
    idx=actual.index
    data=p.loc[idx]
    t=orders[eligible]
    y=actual.to_numpy()
    scores=first_level(data,y,t,idx.year.to_numpy(),B=5000)
    checks=independent_recount(data,actual,scores)
    scores['rank']=scores.hits.rank(ascending=False,method='min').astype(int)
    scores['selected']=scores.index==chosen
    scores['scheduled']=int(in_period.sum())
    scores['required']=needed(len(y))
    scores['missing_hits']=(scores.required-scores.hits).clip(lower=0)
    scores['all_sessions']=scores.hits/scores.scheduled
    scores['rate_complete']=np.nan
    full=complete.loc[idx].to_numpy(bool)
    scores['n_complete']=int(full.sum())
    if full.any():
        scores['rate_complete']=hit(y[full],data.values[full]).mean(0)
    scores['best_baseline_gain']=scores.acc-max(scores.at[k,'acc'] for k in CONTROLS)
    scores['all_positive']=scores[['lo_'+k for k in CONTROLS]].min(axis=1)>0
    scores['confirmed']=(scores.p_adjusted<.05)&scores.all_positive
    ranked=scores.reset_index().sort_values(['hits','id'],ascending=[False,True]).set_index('id')
    best=ranked.index[0]
    meta=dict(n=len(y),scheduled=int(in_period.sum()),required=needed(len(y)),positive=int((y>0).sum()),
              negative=int((y<0).sum()),flat=int((y==0).sum()),models=len(ranked),distinct=distinct(data),
              confirmed=int(scores.confirmed.sum()),hits75=int((scores.hits>=needed(len(y))).sum()),
              n_complete=int(full.sum()),verified=checks,chosen=chosen,best=best,
              best_hits=int(ranked.iloc[0].hits),ties=list(ranked.index[ranked['rank']==1]),
              better_up=int((scores.hits>scores.at['UP','hits']).sum()),
              better_a5=int((scores.hits>scores.at['A5','hits']).sum()),
              better_both=int((scores.best_baseline_gain>1.e-12).sum()))
    # Selection is fixed. Descriptive maxima receive the explicit search penalty.
    return scores,meta,idx,t


def selective(p,gates,thresholds,y,orders):
    require(p.index.equals(gates.index) and list(gates)==list(thresholds.sid) and
            p.index.equals(y.index),'ABSTENTION_KEYS')
    z=thresholds.copy()
    keep=gates.to_numpy(bool)
    pos=p.columns.get_indexer(z.id)
    require((pos>=0).all(),'ABSTENTION_IDS')
    wins=hit(y.to_numpy(),p.values[:,pos])&keep
    n=len(p)
    z['n']=n
    z['emitted']=keep.sum(0)
    z['hits']=wins.sum(0)
    z['coverage']=z.emitted/n
    z['total']=z.hits/n
    z['conditional']=z.hits/z.emitted.replace(0,np.nan)
    z['up_selected']=(keep&(y.to_numpy()[:,None]>0)).sum(0)/z.emitted.replace(0,np.nan)
    z['a5_selected']=(keep&hit(y.values,p.A5.values)[:,None]).sum(0)/z.emitted.replace(0,np.nan)
    z['required']=needed(n)
    z['min_hits_cond']=np.ceil(PROTOCOL['target']*z.emitted).astype(int)
    z['eligible_cond']=z.emitted>=60
    # Block intervals use variable denominators for selected-day accuracy.
    grp,w,counts=bootstrap_counts(orders,5,5000)
    u=np.zeros((len(counts),len(z)))
    v=np.zeros_like(u)
    np.add.at(u,grp,wins)
    np.add.at(v,grp,keep)
    h=w.astype(float)@u
    m=w.astype(float)@v
    for tag,den in [('conditional',m),('total',(w@counts)[:,None])]:
        with np.errstate(divide='ignore',invalid='ignore'):
            samples=h/den
        ok=np.isfinite(samples).any(axis=0)
        ci=np.full((2,len(z)),np.nan)
        ci[:,ok]=np.nanquantile(samples[:,ok],[.025,.975],axis=0)
        z[tag+'_lo'],z[tag+'_hi']=ci
    z['blocks']=(v>0).sum(axis=0)
    require((z.hits<=np.sum(hit(y.to_numpy(),p.values[:,pos]),axis=0)).all() and
            (z.total<=z.coverage).all(),'DENOMINATOR')
    return z


def gates_summary(z):
    results={}
    for code,(goal,coverage) in GOALS.items():
        area=z.loc[(z.coverage>=coverage)&z.eligible_cond].copy()
        top=area.sort_values(['conditional','emitted','sid'],ascending=[False,False,True]).head(1)
        results[code]=dict(goal=goal,min_coverage=coverage,admissible=len(area),
                           observed=int((area.conditional>=goal).sum()),
                           best=None if not len(top) else top.iloc[0].to_dict())
    return dict(total=len(z),met_total=int((z.total>=.75).sum()),
                met_selective=int((z.conditional>=.75).sum()),
                met_selective60=int(((z.conditional>=.75)&z.eligible_cond).sum()),
                largest_hit75=int(z.loc[z.conditional>=.75,'emitted'].max()) if
                    (z.conditional>=.75).any() else 0,goals=results)


def roster(root,mode):
    reg=read(root/'training'/mode/'definitions.json')
    group={**reg['base'],**{s['id']:s for s in reg['meta']}}
    for k in ['A7','F501']:
        group[k]=dict(title=TITLES[k],family='A1–A7' if k=='A7' else 'F5',algo='legacy_pool',
                      series='legacy',group=k,window=0,step=1)
    items=[]
    for k,s in group.items():
        row={f:s.get(f) for f in ['title','family','algo','group','window','step','series']}
        row['id']=k
        row['series']=row['series'] or 'pool'
        items.append(row)
    require(len(items)==PROTOCOL['models_per_panel'],'REGISTRY_SIZE')
    return pd.DataFrame(items).set_index('id')


def ordered_registry(reg,p):
    require(p.columns.is_unique and reg.index.is_unique and set(p.columns)==set(reg.index),'ROSTER')
    return reg.loc[p.columns].rename_axis('id')


def score_panel(job):
    root,mode,choice=job
    pred=root/'predictions'
    p=pd.read_parquet(pred/(mode+'.parquet'))
    out=root/'scores'
    independent=pd.read_parquet(root/'independent.parquet')
    y=independent[mode if mode in HORIZONS else 'oc']
    complete=complete_days(root)
    require(p.index.equals(y.index) and p.index.equals(complete.index) and
            len(p.columns)==PROTOCOL['models_per_panel'] and p.columns.is_unique and
            np.isfinite(p.values).all(), 'TEST_ROSTER')
    orders=np.arange(len(y))
    if mode in MODES:
        gates=pd.read_parquet(pred/(mode+'_flags.parquet'))
        thresholds=pd.read_csv(pred/(mode+'_thresholds.csv'))
        reg=roster(root,mode)
        ordered_registry(reg,p).to_parquet(out/('specs_'+mode+'.parquet'))
    reports={}
    tables=[]
    filters=[]
    for period,mask in period_masks(p.index).items():
        scores,meta,ix,t=board(root,p,y,orders,mask,complete,choice)
        scores['period']=period
        tables.append(scores.reset_index())
        a=p.loc[ix]
        true=y.loc[ix]
        if mode in MODES:
            z=selective(a,gates.loc[ix],thresholds,true,t)
            z['period']=period
            filters.append(z)
            meta['filters']=gates_summary(z)
        meta['formal']=success(true.values,a[choice].values,{k:a[k].values for k in CONTROLS},t)
        if mode==PRIMARY:
            meta['max_test']=[null_max(true.values,a,t,choice,k) for k in ['UP','A5']]
            meta['descriptive']=success(true.values,a[meta['best']].values,{k:a[k].values for k in CONTROLS},t)
        reports[period]=meta
        print(now(),mode,period,'N',len(ix),'fixed',choice,int(scores.at[choice,'hits']),
              'max',meta['best'],meta['best_hits'],'UP',int(scores.at['UP','hits']),
              'A5',int(scores.at['A5','hits']),'required',meta['required'],flush=True)
    pd.concat(tables,ignore_index=True).to_parquet(out/(mode+'.parquet'),compression='zstd')
    if filters:
        pd.concat(filters,ignore_index=True).to_parquet(out/(mode+'_filters.parquet'),compression='zstd')
    save(out/(mode+'.json'),clean(reports))
    return mode


def additional(root,out,periods):
    d=realized(root)
    raw=full_tape(root)
    daily=pd.read_parquet(root/'outcomes/daily.parquet')
    other=evaluate_other(root,raw,d,periods)
    other.to_parquet(out/'horizons.parquet',index=False)
    forecast,report=evaluate_scale(root,d,daily,periods)
    forecast.to_parquet(out/'levels.parquet')
    report.to_parquet(out/'level_stats.parquet',index=False)
    results={}
    for period,mask in periods.items():
        w=forecast.loc[mask & forecast[['q05','q95','actual_close']].notna().all(axis=1)]
        ok=w.actual_close.between(w.q05,w.q95)
        results[period]=dict(n=len(w),contained=int(ok.sum()),rate=ok.mean(),width=(w.q95-w.q05).mean(),
                             nominal=.90)
    save(out/'intervals.json',clean(results))
    require(other.groupby('period').size().nunique()==1 and
            other.groupby(['period','horizon']).chosen.sum().eq(1).all(),'TARGET_COVERAGE')
    y=pd.read_parquet(root/'independent.parquet').oc
    chosen=read(root/'frozen.json')['selections'][PRIMARY]
    stats=read(out/'full.json')
    p=pd.read_parquet(root/'predictions/full.parquet')
    ids=list(dict.fromkeys([chosen,*CONTROLS,'A1','A2','A3','A4','A6','A6_GB','A7','F501','F502','F502P',
        'D22','S24','S17','D16','S10','C_16_magnitude_12','PS07','ADP_7_4_1','N_memory_6_1_best_brier',
        *[z['best'] for z in stats.values()]]))
    ids=[k for k in ids if k in p]
    results=[]
    for group,sl in y.groupby(y.index.to_period('M')):
        ix=sl.dropna().index
        wins=hit(y.loc[ix].values,p.loc[ix,ids].values)
        results.extend(dict(month=str(group),id=k,n=len(ix),hits=int(wins[:,i].sum()),acc=wins[:,i].mean(),
                            target=needed(len(ix))) for i,k in enumerate(ids))
    pd.DataFrame(results).to_parquet(out/'months.parquet',index=False)
    b=pd.read_csv(root/'blind/calendar.csv',index_col='date',parse_dates=['date'])
    details=b[['expected','observed','has_pre','early_close','eligible','open_utc','close_utc']].copy()
    details['issue_utc']=d.y.issue.loc[y.index]
    details['cutoff_utc']=d.y.cutoff.loc[y.index]
    details['truth']=y
    details['complete']=complete_days(root)
    for k in ids:
        details[k]=direction(p[k].values)
    details.to_parquet(out/'daily.parquet')


def run(root,jobs):
    lock=checks(root)
    out=root/'scores'
    out.mkdir(exist_ok=False)
    save(out/'plan.json',dict(utc=now(),source=digest(Path(__file__)),trials=LABELS,
        lock=digest(root/'frozen.json'),pred=digest(root/'predictions/receipt.json'),
        guard={k:digest(root/(k+'.json')) for k in ['independent','prefix_test','replay']}))
    with ProcessPoolExecutor(jobs) as pool:
        complete=list(pool.map(score_panel,[(root,m,lock['selections'][m]) for m in LABELS]))
    require(complete==LABELS,'PARTIAL_SCORES')
    y=pd.read_parquet(root/'independent.parquet')
    additional(root,out,period_masks(y.index))
    summary={k:read(out/(k+'.json')) for k in LABELS}
    verify=sum(sum(meta['verified'] for meta in was.values()) for was in summary.values())
    require(all(v['both']['verified']==v['2025']['verified']+v['2026']['verified']
                for v in summary.values()),'UNION')
    save(out/'receipt.json',dict(utc=now(),count=verify//2,panels=LABELS,files=hashes(out)))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('run',type=Path)
    a.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    args=a.parse_args()
    run(args.run,args.jobs)
