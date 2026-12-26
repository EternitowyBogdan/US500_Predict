"""Cross-fitted model pools, a frozen morning comparison and 48 independent readouts."""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from scripts import d24_core as core, d24_resub, d24_wave
from scripts.mw_models import IDS, TITLES, GROUPS
from us500.core import ROOT, digest, now, read, require, save
from us500.board import legacy
from us500.pools import apply_pools
from us500.models import forecast

MORNING_CHECKPOINT = '28917a8355d1e951f283cdcf8ac98bee52af3c1e9b5f7e62504c60d235247560'


def ids(base):
    spec = core.catalogue(base)
    keys = [*spec['base'],'A7','F501',*(s['id'] for s in spec['meta']),*IDS]
    require(len(keys)==len(set(keys))==3882,'ID_COUNT')
    return keys


def catalogue_frame(base):
    spec = core.catalogue(base)
    cards = dict(spec['base'])
    for k in ['A7','F501']:
        cards[k] = dict(family='A1–A7' if k=='A7' else 'F5',algo='legacy_pool',
                        title='A1–A6' if k=='A7' else 'D22 + S24',group=k,window=0,step=1)
    cards.update({s['id']:s for s in spec['meta']})
    for k in IDS:
        cards[k] = dict(family=GROUPS[k[0]],algo=GROUPS[k[0]],title=TITLES[k],group=k,window=0,step=3)
    require(list(cards)==ids(base),'CARD_ORDER')
    return pd.DataFrame([dict(id=k,**{v:s.get(v,'') for v in
                      ['title','family','algo','group','window','step']}) for k,s in cards.items()])


class View:
    """The first section is cross-fitted history. A disjoint readout follows it.

    Only resubstitution appends the same calendar dates twice. Its targets remain in
    the fitted part. No readout copy of a target is consumed by that final fit.
    """
    def __init__(self,d,stage,method):
        self.raw = d
        self.stage = stage
        self.morning = method=='pre'
        self.cut = (len(d.ix) if stage=='fit26' else int(d.ix.searchsorted(
                    '2025-01-01' if stage=='fixed24' else core.FIRST)))
        self.keep = np.arange(self.cut if self.morning else d.ix.searchsorted(core.FIRST),len(d.ix))
        self.rows = np.r_[np.arange(self.cut),self.keep]
        self.ix = d.ix[self.rows]
        self.sign = d.sign[self.rows].copy()
        if stage!='daily':
            self.sign[self.cut:] = np.nan
        self.mat = d.mat[self.rows]
        self.fields = d.fields
        self.cache = {}

    def folds(self,win,step):
        key = win,step
        if key in self.cache:
            return self.cache[key]
        d = self.raw
        inner = d.folds(win,step,limit=d.ix[self.cut-1])
        outer = core.folds(d,self.stage,win,step)
        if self.morning:
            require(self.stage=='fixed24','MORNING_REFERENCE')
            stop = self.cut-1
            keep = d.labels & np.isin(d.sign,[-1,1]) & (np.arange(len(d.ix))<stop)
            if win:
                keep &= d.ix >= pd.Timestamp('2025-01-01')-pd.DateOffset(months=win)
            outer = [(np.flatnonzero(keep),self.keep)]
        combined = list(inner)
        for t,q in outer:
            pos = np.searchsorted(self.keep,q)+self.cut
            require(np.array_equal(self.rows[pos],q) and np.array_equal(self.rows[t],t) and
                    (self.stage=='fit26' or (d.end_ts[t].max()<d.issue[q].min() and t[-1]+1<q[0])),
                    'POOL_CLOCK')
            combined.append((t,pos))
        self.cache[key] = combined
        return combined


def morning(base,d,view):
    """Reuse only 2022–24 OOF inputs, fit the frozen estimators again, replay all post-cut features."""
    checkpoint = base/'contract/morning_training.parquet'
    require(digest(checkpoint)==MORNING_CHECKPOINT, 'MORNING_OOF_HASH')
    oof = pd.read_parquet(checkpoint)
    require(oof.index.equals(d.ix[:view.cut]) and oof.index.max().year==2024,'MORNING_OOF_TIME')
    unique,names = core.unique_specs(base,'fixed24')
    preds = []
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter('once')
        for i,s in enumerate(unique):
            train,idx = view.folds(s['window'],s['step'])[-1]
            require(np.array_equal(view.rows[idx],view.keep),'PREDICTOR_ORDER')
            p = forecast(*d.frame(s,train,view.keep))
            require(np.isfinite(p).all() and (p>=0).all() and (p<=1).all(), 'MORNING_VALUE')
            preds.append(p)
            if i%500==0:
                print(now(),'pre',i,'/',len(unique),flush=True)
    outer = pd.DataFrame(np.stack(preds,axis=1)[:,list(names.values())],
                         index=d.ix[view.keep],columns=list(names))
    return pd.concat([oof[list(names)],outer]),oof,sorted({w.category.__name__ for w in alerts})


def configuration(base,method,stage):
    loc = base/('models_'+method)
    sources = {}
    if method=='pre':
        sources['past'] = digest(base/'contract/morning_training.parquet')
    else:
        sources['past'] = digest(loc/'history/issued.json')
        if stage!='history':
            sources['evaluation'] = digest(loc/('resub' if stage=='fit26' else stage)/'issued.json')
    waves = base/('waves_'+method)
    return dict(models=sources,method=method,stage=stage,input=core.input_digests(base,method),
          classifiers=core.provenance(base,method,stage),script=digest(Path(__file__)),
          mw=digest(waves/stage/'issued.json'),mh=digest(waves/'history/issued.json'),
          modules={k:digest(ROOT/'scripts'/k) for k in ['d24_resub.py','d24_wave.py','mw_models.py']})


def load(base,method,stage):
    folder = base/('pools_'+method)/stage
    plan = read(folder/'plan.json')
    r = read(folder/'issued.json')
    f = folder/'scores.parquet'
    require(r['lock']==digest(folder/'plan.json') and digest(f)==r['sha'] and
            plan['config']==configuration(base,method,stage),'POOL_PROVENANCE')
    m = pd.read_parquet(f)
    require(list(m)==ids(base) and m.index.is_unique and m.index.is_monotonic_increasing,
            'POOL_IDS')
    return m


def run(base,method,stage):
    require((method!='pre' or stage=='fixed24') and stage in
           ('history','fixed24','fixed25','fit26','daily'),'POOL_REGIME')
    d = core.sample(base,method)
    spec = core.catalogue(base)
    dest = base/('pools_'+method)/stage
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'issued.json').exists():
        load(base,method,stage)
        return
    config = configuration(base,method,stage)
    if (dest/'plan.json').exists():
        require(read(dest/'plan.json')['config']==config,'POOL_PLAN')
    else:
        save(dest/'plan.json',dict(utc=now(),config=config))
    print(now(),'POOLS',method,stage,flush=True)
    history = None
    alerts = []
    if method=='pre':
        view = View(d,stage,method)
        inp,history,alerts = morning(base,d,view)
    else:
        series = core.values(base,method,'history').reindex(d.ix)
        if stage=='history':
            view,inp = d,series
        else:
            view = View(d,stage,method)
            outer = (d24_resub.values(base,method) if stage=='fit26'
                     else core.values(base,method,stage))
            inp = pd.concat([series.iloc[:view.cut],outer])
    require(inp.index.equals(view.ix) and list(inp)==list(spec['base']),'POOL_INPUT')
    inp,reg = legacy(view,inp.copy(),dict(spec['base']))
    probs,_,log = apply_pools(view,inp,reg,spec['meta'],log=True)
    if history is not None:
        np.testing.assert_allclose(probs[history.columns].iloc[:view.cut],history,
                                   rtol=0,atol=1.e-10,equal_nan=True)
    waves = d24_wave.load(base,method,stage)
    if stage=='history':
        p = pd.concat([probs,waves],axis=1)
    elif method=='pre':
        # January 2025 to December 2025 are query observations only, never training outcomes.
        prior = d24_wave.load(base,method,'history').iloc[:view.cut]
        p = pd.concat([pd.concat([probs.iloc[:view.cut],prior],axis=1),
                       pd.concat([probs.loc[core.FIRST:],waves],axis=1)]).reindex(d.ix)
    else:
        p = pd.concat([probs.iloc[view.cut:],waves],axis=1)
    require(list(p)==ids(base) and p.index.is_unique and p.loc[core.FIRST:].index.equals(
            d.ix[d.ix.year==2026]),'POOL_SHAPE')
    valid = p.loc[core.FIRST:].to_numpy()
    require(np.isfinite(valid[:,:3834]).all() and np.nanmin(valid)>=-1.e-10 and
            np.nanmax(valid)<=1.+1.e-10,'SCORE_RANGE')
    file = dest/'scores.parquet'
    p.to_parquet(file,compression='zstd')
    log.to_csv(dest/'selection.csv',index=False)
    require(config==configuration(base,method,stage),'POOL_CHANGED')
    save(dest/'issued.json',dict(utc=now(),sha=digest(file),lock=digest(dest/'plan.json'),
         selectors=digest(dest/'selection.csv'),alerts=alerts))
    print(now(),'FINISHED',method,stage,p.shape,flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    a.add_argument('method',choices=['pre','close','open'])
    a.add_argument('stages',nargs='+',choices=['history','fixed24','fixed25','daily','fit26'])
    args = a.parse_args()
    for stage in args.stages:
        run(args.base,args.method,stage)
