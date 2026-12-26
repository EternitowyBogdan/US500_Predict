"""Quarterly cross-fits and strict daily updates for the original 48 M/W/X recipes."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import d24_core as core, mw_models as mw
from scripts.d24_features import read_wave
from us500.core import ROOT, digest, now, read, require, save


def fitted_fold(data,stats,query):
    """Same stages as mw.build, with the training-state readout instead of future states."""
    n = len(data.index)
    x = data.context
    waves = {k:mw.transform(v,n) for k,v in data.waves.items()}
    active = {k:np.isfinite(v).any(1) for k,v in data.waves.items()}
    trend = mw.segmented(x,n,[0])
    vol = mw.segmented(x,n,[5],q=(.25,.50,.75))
    run = mw.duration_code(mw.discrete(x[:,1],[0.])[None,:])[0]
    regimes = {
        'M09':mw.membership(mw.lag_codes(trend,3),9),
        'M10':mw.membership(mw.lag_codes(vol,4),16),
        'M11':mw.membership(mw.lag_codes(mw.segmented(x,n,[1]),3,2),27),
        'M12':mw.membership(mw.lag_codes(run,6),36)
    }
    matrices = {}
    for key,(cols,size,persistence) in mw.HIDDEN.items():
        regimes[key],matrices[key] = mw.hidden(mw.transform(x[:,cols],n),n,size,persistence)
    # The original evaluator skips position 'cut'. The index there is unused.
    index = np.r_[np.arange(n),n-1,query]
    def gather(parts):
        return {k:v[index] for k,v in parts.items()}
    return mw.Fold(gather(stats),gather(waves),gather(active),gather(regimes),matrices,n,len(index))


def configuration(base,method,stage):
    return dict(method=method,stage=stage,input=core.input_digests(base,method),
         scripts={name:digest(ROOT/'scripts'/name) for name in
                  ['mw_models.py','mw_features.py','d24_features.py','d24_wave.py','d24_core.py']})


def load(base,method,stage):
    folder = base/('waves_'+method)/stage
    plan = read(folder/'plan.json')
    r = read(folder/'issued.json')
    file = folder/'scores.parquet'
    require(r['lock']==digest(folder/'plan.json') and digest(file)==r['sha'] and
            plan['config']==configuration(base,method,stage), 'WAVE_PROVENANCE')
    m = pd.read_parquet(file)
    require(list(m)==mw.IDS and m.index.is_unique, 'WAVE_IDS')
    return m


def evaluate(d,data,stats,stage,prior=None):
    n = len(d.ix)
    require(data.index.equals(d.ix), 'WAVE_CLOCK')
    out = np.full((n,len(mw.IDS)),np.nan)
    start = int(d.ix.searchsorted(core.FIRST))
    if stage=='history':
        parts = [q for _,q in d.folds(0,3)]
        history = out
    else:
        parts = [q for _,q in core.folds(d,stage,0,3)]
        require(prior.index.equals(d.ix) and list(prior)==mw.IDS,'OOF_WAVE')
        history = prior.to_numpy(copy=True)
    records = []
    for i,q in enumerate(parts):
        stop = core.boundary(d,'daily' if stage=='history' else stage,q[0])
        if stage=='fit26':
            fold = fitted_fold(data,stats,q)
            offset = 0
        else:
            require(stop<q[0] and d.end_ts[stop-1]<d.issue[q[0]],'WAVE_LEAK')
            fold = mw.build(data,stats,stop,int(q[-1])+1)
            offset = q[0]-(stop+1)
        p,count = mw.issue(fold,d.sign[:stop].copy(),history[:stop,:32].copy())
        require(len(p)-offset==len(q),'WAVE_SHAPE')
        out[q] = p[offset:]
        if stage=='daily':
            history[q] = out[q]
        records.append(dict(first=str(d.ix[q[0]].date()),last=str(d.ix[q[-1]].date()),
                  cutoff=str(d.ix[stop-1].date()),n=count,readout=stage=='fit26'))
        if i%20==0:
            print(now(),stage,i+1,'/',len(parts),flush=True)
    f = pd.DataFrame(out,index=d.ix,columns=mw.IDS)
    if stage!='history':
        f = f.iloc[start:]
    return f,records


def run(base,method='close',stages=None):
    d = core.sample(base,method)
    data = read_wave(base/method)
    stats = mw.statistics(data)
    for stage in stages or ['history','fixed24','fixed25','fit26','daily']:
        dest = base/('waves_'+method)/stage
        dest.mkdir(exist_ok=True,parents=True)
        if (dest/'issued.json').exists():
            load(base,method,stage)
            continue
        config = configuration(base,method,stage)
        if (dest/'plan.json').exists():
            require(read(dest/'plan.json')['config']==config,'MW_PLAN')
        else:
            save(dest/'plan.json',dict(utc=now(),config=config))
        prior = None if stage=='history' else load(base,method,'history')
        p,details = evaluate(d,data,stats,stage,prior)
        file = dest/'scores.parquet'
        p.to_parquet(file,compression='zstd')
        require(config==configuration(base,method,stage),'MW_CHANGED')
        save(dest/'issued.json',dict(utc=now(),sha=digest(file),lock=digest(dest/'plan.json'),
             folds=details,history=None if prior is None else digest(dest.parent/'history/issued.json')))
        print(now(),'FINISHED',method,stage,p.shape,flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    a.add_argument('method',choices=['pre','close','open'])
    a.add_argument('stages',nargs='*',choices=['history','fixed24','fixed25','daily','fit26'])
    run(**vars(a.parse_args()))
