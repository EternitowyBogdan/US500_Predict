"""Separate price readouts of *previously issued* D1 and I60 variance scores.

These classifiers are additional hypotheses. A forecast of rising variance never
means the underlying asset is intrinsically more likely to rise.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import d24_core as core, d24_vol as rv, d24_levels as levels, d24_score as score
from us500.core import ROOT, digest, now, read, require, save
from us500.lock import verify_files
from us500.models import ridge_logit, scale


def previous_issues(scores,issued,cut):
    require(scores.index.equals(issued.index) and issued.is_monotonic_increasing and
            issued.is_unique and issued.notna().all(),'VARIANCE_CLOCK')
    idx = np.searchsorted(issued.array.asi8,cut.array.asi8,side='right')-1
    before = idx>=0
    chosen = issued.iloc[idx.clip(min=0)].set_axis(cut.index).where(before)
    require((chosen[before]<=cut[before]).all(),'RISK_LOOKAHEAD')
    z = scores.to_numpy()[idx.clip(min=0)].copy()
    z[~before] = np.nan
    return pd.DataFrame(z,index=cut.index,columns=scores.columns),chosen


def signal(base,d,key):
    root = rv.archive(base)
    cal = pd.read_parquet(root/'study/learn'/key/'clock.parquet')
    histories = [pd.read_parquet(root/f/'learn'/key/'expanding/prob.parquet')
                 for f in ('study','wave2/study')]
    past = pd.concat(histories,axis=1)
    test,p,_ = rv.load(base,key)
    require(past.columns.equals(p.columns) and past.index.min().year==2023 and
            past.index.max().year==2024 and p.index.min().year==2025,'RV_OOF_PERIODS')
    series = pd.concat([past,p])
    full = pd.concat([cal.issue,test.issue]).loc[series.index]
    return previous_issues(series,full,d.y.issue)


def classify(a,b,truth,t,q):
    """Missing current inputs abstain. A raw score is never assigned a price sign by fiat."""
    a,b = np.asarray(a),np.asarray(b)
    require(a.shape==b.shape and a.ndim==2 and len(truth)==len(a),'BRIDGE_FEATURES')
    result = np.full((len(q),a.shape[1]),np.nan)
    matrix = np.stack([a,b,(a-.5)*(b-.5),np.abs(a-b)],axis=-1)
    obs = np.isfinite(a)&np.isfinite(b)
    for j in range(a.shape[1]):
        ok = obs[q,j]
        sel = t[obs[t,j]&np.isin(truth[t],[-1.,1.])]
        if ok.any() and len(sel)>=140:
            train,test = scale(matrix[sel,j],matrix[q[ok],j])
            y = (truth[sel]>0).astype(float)
            result[ok,j] = ridge_logit(train,y,test,penalty=.20)
    return result


def estimate(d,left,right,stage):
    require(left.columns.equals(right.columns) and left.index.equals(d.ix) and
            right.index.equals(d.ix),'BRIDGE_AXES')
    p = np.full(left.shape,np.nan)
    folds = d.folds(0,1,start='2024-01-01') if stage=='history' else core.folds(d,stage,0,1)
    for t,q in folds:
        p[q] = classify(left.values,right.values,d.sign,t,q)
    z = pd.DataFrame(p,index=d.ix,columns=['RV→'+k for k in left.columns])
    return z if stage=='history' else z.loc[core.FIRST:]


def configuration(base):
    return dict(model=digest(Path(__file__)),protocol=digest(base/'contract/RV_CENA_PL.md'),
         source=core.provenance(base,'close','bridge'),rv=rv.CHECK,
         forecasts={k:digest(base/'variance/fixed24'/k/'issued.json') for k in ['D1','I60']},
         code={k:digest(ROOT/'scripts'/k) for k in ['d24_levels.py','d24_score.py','d24_vol.py']})


def load(base,stage):
    dest = base/'bridge'/stage
    info = read(dest/'issued.json')
    require(info['config']==configuration(base),'BRIDGE_CHECK')
    verify_files(dest,info['files'])
    clock = pd.read_parquet(dest/'days.parquet')
    op,cl = [pd.read_parquet(dest/(name+'.parquet')) for name in ('opening','closing')]
    require(op.index.equals(cl.index) and op.index.equals(clock.index) and
            op.columns.equals(cl.columns),'BRIDGE_ARTIFACT')
    return score.Panel(clock,list(op),op.to_numpy(),cl.to_numpy()).validate()


def run(base):
    config = configuration(base)
    root = base/'bridge'
    if (root/'plan.json').exists():
        require(read(root/'plan.json')['config']==config,'BRIDGE_PLAN')
    else:
        save(root/'plan.json',dict(utc=now(),config=config))
    d = core.sample(base,'close')
    left,issue1 = signal(base,d,'D1')
    right,issue2 = signal(base,d,'I60')
    print(now(),'RV → PRICE',left.shape,flush=True)
    history = estimate(d,left,right,'history')
    for stage in levels.MODES:
        dest = root/stage
        dest.mkdir(exist_ok=True,parents=True)
        if (dest/'issued.json').exists():
            load(base,stage)
            continue
        p = history.loc[core.FIRST:] if stage=='monthly' else estimate(d,left,right,stage)
        op,cl,log = levels.predict(d,stage,history,p)
        truth = pd.read_parquet(base/'source/truth.parquet').loc[core.FIRST:].copy()
        t = pd.read_parquet(base/'close/time.parquet').loc[core.FIRST:]
        for name in ('o','c'):
            for field in ('issue','anchor','ref','age_min'):
                truth[field+'_'+name] = t[field]
        truth['issue_d1'],truth['issue_i60'] = issue1,issue2
        require((truth.issue_d1<=truth.issue_o).all() and (truth.issue_i60<=truth.issue_o).all(),
                'BRIDGE_ASOF')
        data = score.Panel(truth,list(p),op,cl).validate()
        for name,val in [('opening',op),('closing',cl),('signals',p.to_numpy())]:
            pd.DataFrame(val,index=p.index,columns=p.columns).to_parquet(dest/(name+'.parquet'),compression='zstd')
        truth.to_parquet(dest/'days.parquet')
        log.to_parquet(dest/'clock.parquet')
        score.summary(data).to_parquet(dest/'scores.parquet',index=False)
        require(configuration(base)==config,'BRIDGE_CHANGED')
        save(dest/'issued.json',dict(utc=now(),config=config,
             files={f.name:digest(f) for f in dest.glob('*.parquet')}))
        print(now(),'FINISHED bridge',stage,flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    run(**vars(a.parse_args()))
