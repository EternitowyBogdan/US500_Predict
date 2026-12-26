"""Synchronized circular blocks. Selection across strategies is part of the statistic."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

from scripts import d24_score as score
from us500.core import digest, now, require, save

CONTROLS = ['UP','HIST','A5']
SEED = 26001226


def weights(n,block,reps,seed=SEED):
    """Each replicate draws whole adjacent blocks and truncates the final one to n."""
    require(0<block<n and reps>=1,'BLOCK_DIMENSIONS')
    start = np.random.default_rng(seed+block).integers(0,n,(reps,(n+block-1)//block))
    sample = ((start[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    cells = (sample+n*np.arange(reps)[:,None]).ravel()
    counts = np.bincount(cells,minlength=reps*n).reshape(reps,n)
    require((counts.sum(1)==n).all(),'RESAMPLE_SIZE')
    return counts


def inference(success,ids,controls=CONTROLS,block=5,reps=10000,seed=SEED):
    """Paired percentage points. The max statistic includes all readouts and controls."""
    y = np.asarray(success,float)
    n,m = y.shape
    require(len(ids)==m and len(set(ids))==m and np.isin(y,[0.,1.]).all(),'BINARY_SCORE')
    pos = np.array([ids.index(k) for k in controls])
    observed = y.sum(axis=0)
    draws = weights(n,block,reps,seed).astype(np.float32)
    # Counts below 2**24 are exactly represented. All subtractions here are integral.
    require(2*n<2**24,'COUNT_PRECISION')
    extreme = np.zeros(reps)
    peak = np.zeros(reps)
    control = draws@y[:,pos].astype(np.float32)
    centre_c = control-observed[pos]
    blocks = []
    step = 128
    for start in range(0,m,step):
        idx = slice(start,min(m,start+step))
        v = draws@y[:,idx].astype(np.float32)
        focus = v-observed[idx]
        q = np.quantile(v,[.025,.975],axis=0)
        info = dict(id=ids[idx],pct=observed[idx]*100./n,ci_lo=q[0]*100./n,ci_hi=q[1]*100./n)
        # One-sided centered maximum over every (model, reference) comparison per draw.
        extreme = np.maximum(extreme,focus.max(1)-centre_c.min(1))
        peak = np.maximum(peak,np.abs(focus).max(1))
        for j,k in enumerate(controls):
            d = v-control[:,[j]]
            gap = observed[idx]-observed[pos[j]]
            ci = np.quantile(d,[.025,.975],axis=0)
            info[k+'_delta_pp'] = gap*100./n
            info[k+'_lo_pp'] = ci[0]*100./n
            info[k+'_hi_pp'] = ci[1]*100./n
            info[k+'_boot_se_pp'] = np.std(d,axis=0,ddof=1)*100./n
            info[k+'_wins'] = ((y[:,idx]-y[:,[pos[j]]])>0).sum(axis=0)
            info[k+'_losses'] = ((y[:,idx]-y[:,[pos[j]]])<0).sum(axis=0)
        blocks.append(pd.DataFrame(info))
    result = pd.concat(blocks,ignore_index=True)
    threshold = np.quantile(extreme,.95,method='higher')
    padding = np.quantile(peak,.95,method='higher')*100./n
    result['simultaneous_lo'] = (result.pct-padding).clip(lower=0.)
    result['simultaneous_hi'] = (result.pct+padding).clip(upper=100.)
    ordered = np.sort(extreme)
    for j,k in enumerate(controls):
        gap = observed-observed[pos[j]]
        result[k+'_simultaneous_lo_pp'] = (gap-threshold)*100./n
        result[k+'_p_max'] = (1.+reps-np.searchsorted(ordered,gap,side='left'))/(1.+reps)
    result['block'] = block
    result['reps'] = reps
    result['n'] = n
    result['distinct_results'] = len(np.unique(np.packbits(y.astype('uint8'),axis=0),axis=1).T)
    return result


def power(rows,pp=2.):
    """Planning approximation only. It is not a claim about a new market sample."""
    result = rows.copy()
    for k in CONTROLS:
        se = result[k+'_boot_se_pp']
        result[k+'_n80_'+str(int(pp))+'pp'] = np.ceil(result.n*(se*(norm.ppf(.95)+norm.ppf(.8))/pp)**2)
    return result


def run(base,method='close',stage='daily',blocks=(5,10,20),reps=10000):
    require(stage!='fit26','NO_INFERENCE_ON_RESUBSTITUTION')
    data = score.fetch(base,method,stage)
    hits = score.indicators(data)['green']
    ranking = score.validate(base,method,stage)
    require(np.array_equal(hits.sum(0),ranking.green.to_numpy()),'BOOT_INPUT')
    path = base/'inference'/(method+'_'+stage)
    path.mkdir(exist_ok=True,parents=True)
    for block in blocks:
        output = path/('block'+str(block)+'.parquet')
        result = inference(hits,data.ids,block=block,reps=reps)
        power(result).to_parquet(output,index=False,compression='zstd')
        print(now(),method,stage,block,'BOOT',result.shape,flush=True)
    save(path/'issued.json',dict(utc=now(),source=digest(base/'tables'/(method+'_'+stage)/'issued.json'),
          code=digest(Path(__file__)),files={f.name:digest(f) for f in path.glob('*.parquet')}))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    a.add_argument('--method',default='close')
    a.add_argument('--stage',default='daily')
    a.add_argument('--blocks',nargs='+',type=int,default=[5,10,20])
    a.add_argument('--reps',type=int,default=10000)
    run(**vars(a.parse_args()))
