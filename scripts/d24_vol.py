"""Repeat the previous variance experiment on an identical 2026 clock, separate from price."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from scripts import rv2_study, vol_extension as earlier
from scripts.d24_source import minute_history
from scripts.vol_measure import HORIZONS, labels, make_panel
from us500.core import ROOT, code_hashes, now, digest, read, require, save
from us500.lock import verify_files

CHECK = '79f9871dca772872e809fd74ac8095e3b3fe9d9984fffbf5558c3c82adb04379'


def archive(base):
    rv = base/'contract/rv'
    require(digest(rv/'checkpoint.json')==CHECK,'RV_TRAINING_CHECKPOINT')
    verify_files(rv,read(rv/'checkpoint.json'))
    return rv


def settings(base,key):
    return dict(code={p.name:digest(p) for glob in ('vol*.py','rv2*.py','mw_*.py','d24_source.py','d24_vol.py')
                      for p in (ROOT/'scripts').glob(glob)},engine=code_hashes(),training=CHECK,
                      source=digest(base/'source/source.json'),key=key,fit='2020–24')


def score(truth,probs,levels,mask=None):
    """Eligibility, missing forecasts and comparisons on the intersection are distinct."""
    require(truth.index.equals(probs.index) and probs.index.equals(levels.index)
            and probs.columns.is_unique and set(levels)<=set(probs),'RV_AXES')
    use = truth.eligible.to_numpy(bool)
    if mask is not None:
        use = use & np.asarray(mask,dtype=bool)
    y = truth.actual.to_numpy(float)[use]
    p = probs.to_numpy(float)[use]
    level = levels.reindex(columns=probs.columns).to_numpy()[use]
    actual = truth.target.to_numpy()[use,None]
    valid = np.isfinite(p)
    correct = ((p>=.5)==y[:,None]) & valid
    require(len(y)>0 and np.isfinite(y).all() and (actual>0).all() and
            ((p[valid]>=0)&(p[valid]<=1)).all(),'RV_RANGE')
    positive = y==1
    tn = correct[~positive].sum(0)
    tp = correct[positive].sum(0)
    ok = np.abs(actual-level)<=.05*level
    hits = correct.sum(0)
    n = len(y)
    ratio = actual/level
    total_level = np.isfinite(level).sum(0)
    def mean(a,den):
        return np.nansum(a,axis=0)/np.where(den>0,den,np.nan)
    return pd.DataFrame(dict(id=probs.columns,n=n,emitted=valid.sum(0),hits=hits,
        accuracy=hits/n,coverage=valid.mean(0),prevalence=positive.mean(),up_hits=tp,
        down_hits=tn,balanced=.5*(tp/positive.sum()+tn/(~positive).sum()),
        brier=mean((p-y[:,None])**2,valid.sum(0)),n_level=total_level,
        qlike=mean(ratio-np.log(ratio)-1.,total_level),
        log_rv_mae=mean(.5*np.abs(np.log(ratio)),total_level),
        variance_within5=np.where(total_level>0,ok.sum(0),np.nan),
        variance_both5=np.where(total_level>0,(ok & correct).sum(0),np.nan)))


def parts(first,second,index):
    out = {}
    for stat in ['prob','level']:
        f = pd.concat([first[stat],second[stat]],axis=1)
        require(f.columns.is_unique and f.index.equals(index),'RV_COMBINED_AXIS')
        out[stat] = f
    require(out['prob'].shape[1]==213 and out['level'].shape[1]==197,'RV_CATALOGUE')
    return out['prob'],out['level']


def control_table(truth,probs,ratio):
    ref = probs[['XGB','R2_BASE']].assign(OPEN_RATIO=ratio)
    require(ref.index.equals(truth.index),'I60_AXIS')
    daily = truth[['issue','end','previous','target','actual','eligible','complete']].copy()
    for key in ref:
        daily[key] = ref[key]
        active = truth.eligible & ref[key].notna()
        daily[key+'_ok'] = (ref[key].ge(.5)==truth.actual).where(active).astype(float)
    daily['common'] = truth.eligible & ref.notna().all(1)
    daily['common_strict'] = daily.common & daily.complete
    return daily


def run(inputs,base,keys=None):
    rv = archive(base)
    cal = pd.read_parquet(base/'source/calendar.parquet')
    ext = earlier.read_external(inputs)
    raw = minute_history(inputs,base/'source')
    for key in keys or list(HORIZONS):
        dest = base/'variance/fixed24'/key
        dest.mkdir(exist_ok=True,parents=True)
        if (dest/'issued.json').exists():
            load(base,key)
            continue
        config = settings(base,key)
        if (dest/'plan.json').exists():
            require(read(dest/'plan.json')['config']==config,'VOL_PLAN')
        else:
            save(dest/'plan.json',dict(utc=now(),config=config))
        print(now(),'RV',key,'FITTING',flush=True)
        series1 = earlier.rv_predictions(raw,cal,ext,rv/'study',key)
        series2,details = rv2_study.query(raw,cal,ext,rv,rv/'wave2/study',key)
        truth = labels(make_panel(raw,cal),key).loc['2025':]
        p,l = parts(series1,series2,truth.index)
        for k,f in [('clock',truth),('prob',p),('level',l)]:
            f.to_parquet(dest/(k+'.parquet'),compression='zstd')
        if key=='I60':
            controls = control_table(truth,p,series1['control']['OPEN_RATIO'])
            controls.to_parquet(dest/'comparison.parquet')
        require(config==settings(base,key),'RV_CODE_CHANGED')
        save(dest/'issued.json',dict(utc=now(),lock=digest(dest/'plan.json'),
             files={f.name:digest(f) for f in dest.glob('*.parquet')},
             last_training_label=details['fit']['last_outcome']))
        print(now(),'RV',key,'FINISHED',p.loc['2026'].shape,flush=True)


def load(base,key):
    dest = base/'variance/fixed24'/key
    r = read(dest/'issued.json')
    require(read(dest/'plan.json')['config']==settings(base,key) and
            r['lock']==digest(dest/'plan.json'),'RV_INTEGRITY')
    verify_files(dest,r['files'])
    return tuple(pd.read_parquet(dest/(k+'.parquet')) for k in ('clock','prob','level'))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('base',type=Path)
    a.add_argument('keys',nargs='*')
    args = a.parse_args()
    require(set(args.keys)<=set(HORIZONS),'RV_HORIZON')
    run(**vars(args))
