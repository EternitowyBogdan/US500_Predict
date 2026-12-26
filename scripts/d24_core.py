"""Frozen daily price classifiers. Explicitly separate time-ordered fits from resubstitution."""
from __future__ import annotations
import os
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from us500.core import ROOT, code_hashes, digest, now, read, require, save
from us500.lock import verify_files
from us500.models import forecast
from us500.walk import Sample
from scripts.fixed_train import model_sig

FIRST = '2026-01-01'
FIXED = ('fixed24', 'fixed25')
MODES = (*FIXED, 'monthly', 'daily', 'fit26')
HOLD = 1
REG_HASH = '267a48e141369abaf1070e7b6932933d91bda78c88c9dd896ec3e95b5039efa9'


def catalogue(base):
    path = base/'contract/definitions.json'
    require(digest(path)==REG_HASH, 'FROZEN_RECIPE_BOOK')
    reg = read(path)
    require(len(reg['base'])==3354 and len(reg['meta'])==478, 'RECIPE_COUNT')
    return reg


def input_digests(base, method):
    return {f:digest(base/f) for f in ('source/source.json',method+'/ready.json',
                                       'contract/PLAN_PL.md','contract/definitions.json')}


def sample(base, method):
    feat = base/method
    s = read(base/'source/source.json')
    verify_files(base/'source',s['parts'])
    info = read(feat/'ready.json')
    require(info['method']==method and info['data']==digest(base/'source/source.json'), 'FEATURE_SOURCE')
    verify_files(feat, info['files'])
    x = pd.read_parquet(feat/'x.parquet')
    y = pd.read_parquet(base/'source/truth.parquet')
    a = pd.read_parquet(feat/'time.parquet')
    y['issue'] = a.issue
    y['pre'] = a.ref
    y['age_min'] = a.age_min
    y['anchor'] = a.anchor
    z = pd.read_parquet(feat/'terminal.parquet')
    require(z.index.equals(y.index) and a.index.equals(y.index) and
            (a.issue<y.open_ts).all() and (a.anchor.isna() | (a.anchor<=a.issue)).all(), 'INPUT_CLOCK')
    require(x.index[0].year==2020 and x.index[-1].year==2026 and x.shape[1]==1907, 'DAY_AXES')
    return Sample(x,y,z.terminal.to_numpy(float))


def boundary(d, mode, first):
    """Exclusive label index. A day ending exactly at an origin is never in the fit."""
    if mode=='fit26':
        return len(d.ix)
    if mode in FIXED:
        first = int(d.ix.searchsorted('2025-01-01' if mode=='fixed24' else FIRST))
    else:
        require(mode in ('daily','monthly'), 'FIT_MODE')
    stop = min(first-HOLD, int(np.searchsorted(d.end_ts, d.issue[first],side='left')))
    require(stop>30 and stop < first and d.end_ts[stop-1]<d.issue[first], 'LABEL_LEAK')
    return stop


def window(d, stop, win, mode):
    if not win:
        return 0
    day = d.ix[-1]+pd.Timedelta(days=1) if mode=='fit26' else d.ix[stop+HOLD]
    return int(d.ix.searchsorted(day - pd.DateOffset(months=int(win))))


def folds(d, mode, win=0, step=1):
    """For the previous annual cutoff, the evaluation still starts in January 2026."""
    require(mode in MODES and step in (1,3), 'FOLD_PARAMETERS')
    use = np.flatnonzero(d.ix.year==2026)
    if mode=='monthly':
        return [(t,q) for t,q in d.folds(win,step) if d.ix[q[0]].year==2026]
    groups = [use] if mode!='daily' else np.split(use,len(use))
    ok = d.labels & np.isin(d.sign,[-1.,1.])
    parts = []
    for q in groups:
        stop = boundary(d,mode,q[0])
        left = window(d,stop,win,mode)
        t = left+np.flatnonzero(ok[left:stop])
        require(len(t)>30 and (mode=='fit26' or
                (t[-1]+HOLD<q[0] and d.end_ts[t].max()<d.issue[q].min())), 'FOLD_FENCE')
        parts.append((t,q))
    return parts


def setup(folder, method, stage, records):
    global DATA, REG, TASKS
    DATA = sample(folder,method)
    REG = records
    TASKS = {}
    for spec in records:
        w, step = spec['window'],spec['step']
        tag = (w,step if stage=='history' else 1)
        if tag in TASKS:
            continue
        if stage=='history':
            TASKS[tag] = DATA.folds(w,step)
        else:
            TASKS[tag] = folds(DATA,stage,w,1)


def evaluate(task):
    index, stage, from_date, through = task
    spec = REG[index]
    tag = spec['window'],spec['step'] if stage=='history' else 1
    d = DATA
    result = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('once')
        try:
            for t,q in TASKS[tag]:
                if q[-1]<from_date or q[0]>=through:
                    continue
                require(q[0]>=from_date and q[-1]<through, 'PARTIAL_FOLD')
                p = forecast(*d.frame(spec,t,q))
                require(p.shape==(len(q),) and np.isfinite(p).all() and
                        min(p)>=0 and max(p)<=1, 'NON_FINITE_PROBABILITY')
                result.append(p)
            p = np.concatenate(result)
            require(len(p)==through-from_date, 'MISSING_PREDICTIONS')
        except Exception as exc:
            return index,None,[],f'{type(exc).__name__} {str(exc)[:155]}'
        return index,p,sorted({w.category.__name__ for w in caught}),None


def unique_specs(base, stage):
    raw = catalogue(base)['base']
    unique = {}
    names = {}
    key = {}
    for name,spec in raw.items():
        token = model_sig(spec, training=stage=='history')
        if token not in unique:
            unique[token] = spec
            key[token] = len(unique)-1
        names[name] = key[token]
    return list(unique.values()),names


def stages(d,stage):
    if stage=='history':
        return [('history',int(d.ix.searchsorted('2022-01-01')),len(d.ix))]
    if stage=='daily':
        parts = d.ix[d.ix.year==2026].to_period('M')
        start = int(d.ix.searchsorted(FIRST))
        return [(str(month),start+np.flatnonzero(parts==month)[0].item(),
                 start+np.flatnonzero(parts==month)[-1].item()+1) for month in parts.unique()]
    return [(stage,int(d.ix.searchsorted(FIRST)),len(d.ix))]


def provenance(base,method,stage):
    return dict(data=input_digests(base,method), code=code_hashes(), method=method, stage=stage,
                recipe=digest(ROOT/'scripts/fixed_train.py'), core=digest(Path(__file__)),
                features=digest(ROOT/'scripts/d24_features.py'), source=digest(ROOT/'scripts/d24_source.py'))


def run(base,method,stage,jobs=3):
    require(1<=jobs<=6 and stage in ('history','fixed24','fixed25','daily','fit26'), 'DAY_STAGE')
    if stage=='fit26':
        # An in-sample diagnostic reads stored states, it cannot reverse a Markov transition.
        from scripts.d24_resub import run as readout
        return readout(base,method)
    d = sample(base,method)
    spec,mapping = unique_specs(base,stage)
    dest = base/('models_'+method)/stage
    dest.mkdir(exist_ok=True,parents=True)
    prov = provenance(base,method,stage)
    if (dest/'plan.json').exists():
        require(read(dest/'plan.json')['config']==prov, 'DAY_CHANGED_RERUN')
    else:
        save(dest/'plan.json',dict(utc=now(),config=prov, mapping=mapping))
    lock = digest(dest/'plan.json')
    print(now(),method,stage,len(spec),'unique base fits per full sweep',flush=True)
    # Long jobs checkpoint disjoint chunks. Every reused file must match this exact plan.
    logs = {}
    with ProcessPoolExecutor(jobs,initializer=setup,initargs=(base,method,stage,spec)) as pool:
        for period,i,j in stages(d,stage):
            sub = dest/period
            sub.mkdir(exist_ok=True)
            out = np.empty((j-i,len(spec)),dtype=float)
            warnings_seen = {}
            size = 160 if stage in ('history','daily') else 500
            for k in range(0,len(spec),size):
                ids = list(range(k,min(k+size,len(spec))))
                path,proof = sub/f'{k}.npy',sub/f'{k}.json'
                if proof.exists():
                    stored = read(proof)
                    require(stored['lock']==lock and digest(path)==stored['value'], 'ARRAY_HASH')
                    vals = np.load(path,allow_pickle=False)
                    warnings_seen.update(stored['notices'])
                else:
                    jobs_in = [(ix,stage,i,j) for ix in ids]
                    new = {}
                    for ix,p,errs,fail in pool.map(evaluate,jobs_in,chunksize=1):
                        if fail:
                            key = spec[ix]['id']
                            save(sub/('problem_'+key+'_'+str(os.getpid())+'.json'),dict(lock=lock,problem=fail))
                            raise ValueError(key+' '+fail)
                        out[:,ix] = p
                        if errs:
                            new[spec[ix]['id']] = errs
                    vals = out[:,ids]
                    np.save(path,vals,allow_pickle=False)
                    save(proof,dict(value=digest(path),notices=new,lock=lock))
                    warnings_seen.update(new)
                out[:,ids] = vals
                print(now(),period,ids[-1]+1,'/',len(spec),flush=True)
            frame = pd.DataFrame(out,index=d.ix[i:j])
            path = dest/(period+'.parquet')
            if not path.exists():
                frame.to_parquet(path, compression='zstd')
            pd.testing.assert_frame_equal(pd.read_parquet(path),frame,check_exact=True,check_freq=False)
            logs[period] = dict(rows=len(frame),warnings=warnings_seen,sha=digest(path))
    require(provenance(base,method,stage)==prov, 'CHANGED_DURING_RUN')
    if not (dest/'issued.json').exists():
        save(dest/'issued.json',dict(utc=now(),lock=lock,files=logs))
    else:
        require(read(dest/'issued.json')['files']==logs, 'RESTART')
    print(now(),'FINISHED',method,stage,flush=True)


def values(base,method,stage):
    if stage=='fit26':
        from scripts.d24_resub import values as training_values
        return training_values(base,method)
    dest = base/('models_'+method)/stage
    p = read(dest/'plan.json')
    receipt = read(dest/'issued.json')
    require(receipt['lock']==digest(dest/'plan.json') and
            p['config']==provenance(base,method,stage), 'FIT_PROVENANCE')
    rows = []
    for period,meta in receipt['files'].items():
        f = dest/(period+'.parquet')
        require(digest(f)==meta['sha'], 'MODEL_HASH')
        rows.append(pd.read_parquet(f))
    frame = pd.concat(rows)
    indexer = p['mapping']
    require(frame.index.is_unique and frame.index.is_monotonic_increasing, 'CALL_SEQUENCE')
    return pd.DataFrame(frame.to_numpy()[:,list(indexer.values())],index=frame.index,columns=list(indexer))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('method',choices=['pre','close','open'])
    parser.add_argument('stage',choices=['history','fixed24','fixed25','daily','fit26'])
    parser.add_argument('--jobs',type=int,default=3)
    run(**vars(parser.parse_args()))
