"""Repeat the three-model second-hour test on matched 2026 dates.

Keep calendar gaps inside each circular block. No model selection, financial
performance or paper-trading assertion follows from these diagnostic tests.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from scripts import d24_roll, d24_vol
from scripts.d24_uncertainty import weights
from us500.core import digest, now, require, save

KEYS = ['XGB','R2_BASE','OPEN_RATIO']
STAGES = ['fixed24','fixed25','monthly']
TESTS = ['accuracy','balanced','vs_R2_BASE','vs_OPEN_RATIO']


def four(counts):
    """Columns are usable, up, hit on up, hit on down, control 1 hits, control 2 hits."""
    n,up,a,b,r,o = np.asarray(counts,dtype=float).T
    require((n>up).all() and (up>0).all(), 'CLASSES_FOR_PAIRED_TEST')
    return np.stack([(a+b)/n,.5*(a/up+b/(n-up)),(a+b-r)/n,(a+b-o)/n],axis=-1)


def paired(frame,flag='common',reps=20000,blocks=(5,10,20)):
    """Basic one-sided family limits and paired percentile intervals, in percentage points."""
    require(frame.index.is_monotonic_increasing and frame.index.is_unique,'MATCH_ORDER')
    ok = frame[flag].astype(bool)
    require(frame.loc[ok,['actual',*(k+'_ok' for k in KEYS)]].notna().all().all(),'MATCH_SCORE')
    up = ok & frame.actual.eq(1.)
    hit = frame.XGB_ok.eq(1.)
    values = np.column_stack([ok,up,hit&up,hit&ok&~up,ok&frame.R2_BASE_ok.eq(1.),
                              ok&frame.OPEN_RATIO_ok.eq(1.)]).astype(float)
    ref = 100.*four(values.sum(axis=0))
    records = []
    benchmark = [75.,75.,0.,0.]
    for block in blocks:
        boot = weights(len(frame),block,reps,seed=7381201)@values
        sample = 100.*four(boot)
        low,high = np.quantile(sample,[.025,.975],axis=0)
        lower = ref-np.quantile(sample-ref,1.-.05/4,axis=0,method='higher')
        for j,test in enumerate(TESTS):
            records.append(dict(test=test,n=int(ok.sum()),n_calendar=len(frame),block=block,
                reps=reps,score=ref[j],lo95=low[j],hi95=high[j],
                family_lower=lower[j],required=benchmark[j],passes=lower[j]>benchmark[j]))
    return pd.DataFrame(records)


def panel_report(frame,mask,scope):
    t = frame.loc[mask]
    require(t[KEYS+['actual']].notna().all().all() and len(t),'SAME_I60_DATE')
    yes = t.actual==1
    stats,cal = [],[]
    for k in KEYS:
        prob = t[k]
        pred = prob>=.5
        a,b = int((pred&yes).sum()),int((~pred&~yes).sum())
        c,d = int((pred&~yes).sum()),int((~pred&yes).sum())
        den = float((a+c)*(a+d)*(b+c)*(b+d))**.5
        require(int(t[k+'_ok'].sum())==a+b,'RV_COUNT')
        pos = a/(a+d) if a+d else np.nan
        neg = b/(b+c) if b+c else np.nan
        have_prob = k!='OPEN_RATIO'
        brier = float(((prob-t.actual)**2).mean()) if have_prob else np.nan
        auc = float(roc_auc_score(yes,prob)) if have_prob and yes.nunique()==2 else np.nan
        stats.append(dict(id=k,scope=scope,n=len(t),hits=a+b,pct=100.*(a+b)/len(t),
             coverage=100.*len(t)/len(frame),up_pct=100.*yes.mean(),tp=a,tn=b,fp=c,fn=d,
             sensitivity=pos,specificity=neg,balanced_pct=50.*(pos+neg),brier=brier,auc=auc,
             mcc=(a*b-c*d)/den if den else np.nan,f1=2*a/(2*a+c+d) if 2*a+c+d else np.nan))
        if have_prob:
            category = np.minimum(9,np.floor(prob*10).astype(int))
            for j in range(10):
                take = category==j
                cal.append(dict(id=k,scope=scope,bin_low=j/10,bin_high=(j+1)/10,n=int(take.sum()),
                                predicted=prob[take].mean(),observed=t.actual[take].mean()))
    x = t.XGB_ok.eq(1.)
    compare = []
    for k in KEYS[1:]:
        c = t[k+'_ok'].eq(1.)
        w,l = int((x&~c).sum()),int((~x&c).sum())
        compare.append(dict(control=k,scope=scope,n=len(t),xgb_only=w,control_only=l,
            both=int((x&c).sum()),neither=int((~x&~c).sum()),delta_pp=100.*(w-l)/len(t),
            mcnemar_exact_two_sided=binomtest(w,w+l).pvalue if w+l else 1.))
    return list(map(pd.DataFrame,(stats,cal,compare)))


def disjoint(frame):
    """One deterministic greedy set. RV(t-1) and RV(t) cannot recur in adjacent tests."""
    mask = np.zeros(len(frame),bool)
    for i,yes in enumerate(frame.common):
        if yes and (not i or not mask[i-1]):
            mask[i] = True
    return mask


def exercise(daily):
    on = [d.common for d in daily.values()]
    common = pd.concat(on,axis=1).all(axis=1)
    all_records = {k:[] for k in ['scores','calibration','pairs','intervals']}
    for stage,t in daily.items():
        require(t.index.equals(common.index) and (common<=t.common).all(),'PAIR_COVERAGE')
        selections = {'common':t.common,'strict':t.common_strict,
                      'disjoint':disjoint(t),'shared_training_stages':common}
        for name,mask in selections.items():
            results = panel_report(t,mask,name)
            for key,df in zip(['scores','calibration','pairs'],results,strict=True):
                all_records[key].append(df.assign(stage=stage))
        for flag in ['common','common_strict']:
            all_records['intervals'].append(paired(t,flag).assign(stage=stage,scope=flag))
    return {k:pd.concat(rows,ignore_index=True) for k,rows in all_records.items()}


def run(base):
    folder = base/'matched'
    folder.mkdir(exist_ok=True,parents=True)
    daily = {}
    for stage in STAGES:
        t,p,l,ratio = d24_roll.load(base,'I60',stage)
        require(t.index.year.min()==t.index.year.max()==2026 and t.index.is_unique,'YEAR')
        df = d24_vol.control_table(t,p,ratio)
        for k in ['XGB','R2_BASE']:
            df[k+'_variance'] = l[k]
        daily[stage] = df
        df.to_parquet(folder/(stage+'.parquet'))
    out = exercise(daily)
    for k,df in out.items():
        df.to_parquet(folder/(k+'.parquet'),index=False)
    save(folder/'audit.json',dict(utc=now(),code=digest(Path(__file__)),
          inputs={f.relative_to(base).as_posix():digest(f) for d in ['update','fixed24']
                  for f in (base/'variance'/d/'I60').rglob('issued.json')},
          files={f.name:digest(f) for f in folder.glob('*.parquet')}),replace=True)
    print(out['scores'].query('scope=="common"')[['stage','id','n','hits','pct','balanced_pct']].round(3))
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    run(**vars(a.parse_args()))
