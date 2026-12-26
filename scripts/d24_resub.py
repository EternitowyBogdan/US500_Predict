"""Training-set diagnostic, intentionally isolated from every forward evaluation.

Read the forward-filtered states at the fitted rows. A transition from December
backwards into January is undefined. No inverse transition is allowed here.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.special import softmax

from scripts import d24_core as core
from us500.core import SEED, digest, now, read, require, save
from us500.models import scale, ridge_logit, forecast


def hidden_states(g, times, states, seed):
    from hmmlearn.hmm import GaussianHMM
    logging.getLogger('hmmlearn.base').setLevel(logging.ERROR)
    z = GaussianHMM(n_components=states,covariance_type='diag',min_covar=.05,n_iter=20,random_state=seed)
    z.fit(g)
    transition = z.transmat_ + .001
    transition /= transition.sum(axis=1,keepdims=True)
    var = np.maximum(z._covars_,.04)
    state = z.startprob_
    rows = []
    for j,x in enumerate(g):
        if j:
            lag = int(times[j] - times[j-1])
            require(lag>0, 'NON_INCREASING_TRAIN_TIME')
            state = state @ np.linalg.matrix_power(transition,lag)
        loglike = -.5*np.sum(np.log(var)+(x-z.means_)**2/var,axis=1)
        state = softmax(loglike+np.log(np.maximum(state,1e-10)))
        rows.append(state)
    return np.stack(rows)


def echo_states(a, times):
    rng = np.random.default_rng(SEED+22)
    n = 20
    weights = rng.normal(size=(n,n))
    weights *= .85 / max(abs(np.linalg.eigvals(weights)))
    feed = rng.normal(size=(a.shape[1],n))/np.sqrt(a.shape[1])
    memory = np.zeros(n)
    rows = np.empty((len(a),n))
    for j,u in enumerate(a):
        if j:
            lag = int(times[j]-times[j-1])
            require(lag>0, 'NON_INCREASING_TRAIN_TIME')
            memory *= .5**(lag-1)
        memory = .35*memory+.65*np.tanh(u@feed+memory@weights)
        rows[j] = memory
    return rows


def fitted(spec,a,y,b,fields,ti,qi,terminal=None,ret=None,context=None):
    if spec['algo'] not in ('esn','hidden'):
        return forecast(spec,a,y,b,fields,ti,qi,terminal,ret,context)
    loc = np.searchsorted(ti,qi)
    require((loc<len(ti)).all() and np.array_equal(ti[loc],qi) and
            np.array_equal(a[loc],b,equal_nan=True),'FIT_INDEX')
    x,q = scale(a,b)
    if spec['algo']=='esn':
        states = echo_states(x,ti)
        train,test = scale(states,states[loc])
        return ridge_logit(np.c_[x,.55*train],y,np.c_[q,.55*test],spec['params']['reg'])
    g,_ = scale(*context)
    u = hidden_states(g,ti,spec['params'].get('states',3),int(spec['seed']))
    base = ridge_logit(x,y,q,.20)
    pool = []
    for w in u.T:
        if w.sum()<50 or min(w@y,w@(1-y))<12:
            pool.append(base)
        else:
            local = ridge_logit(x,y,q,.16,wt=w)
            pool.append(.75*local+.25*base)
    return (np.vstack(pool).T*u[loc]).sum(axis=1)


def provenance(base,method):
    return dict(code=core.provenance(base,method,'fit26'),readout=digest(Path(__file__)),
                purpose='RESUBSTITUTION_ONLY')


def run(base,method='close'):
    d = core.sample(base,method)
    specs,mapping = core.unique_specs(base,'fit26')
    dest = base/('models_'+method)/'resub'
    dest.mkdir(exist_ok=True,parents=True)
    prov = provenance(base,method)
    if (dest/'plan.json').exists():
        require(read(dest/'plan.json')['config']==prov,'READOUT_CHANGED')
    else:
        save(dest/'plan.json',dict(utc=now(),config=prov,mapping=mapping))
    if (dest/'issued.json').exists():
        values(base,method)
        return
    cuts = {w:core.folds(d,'fit26',w)[0] for w in {s['window'] for s in specs}}
    out = []
    categories = {}
    for i,s in enumerate(specs):
        t,q = cuts[s['window']]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('once')
            p = fitted(*d.frame(s,t,q))
        if caught:
            categories[s['id']] = sorted({w.category.__name__ for w in caught})
        require(p.shape==(len(q),) and np.isfinite(p).all() and
                (p>=0).all() and (p<=1).all(), 'INVALID_FIT_READOUT '+s['id'])
        out.append(p)
        if i%300==0:
            print(now(),'resub',i,'/',len(specs),flush=True)
    file = dest/'fit.parquet'
    pd.DataFrame(np.stack(out,axis=1),index=d.ix[q]).to_parquet(file,compression='zstd')
    require(provenance(base,method)==prov,'FIT_CHANGED')
    save(dest/'issued.json',dict(utc=now(),lock=digest(dest/'plan.json'),sha=digest(file),warnings=categories))
    print(now(),'FINISHED',method,'resub',flush=True)


def values(base,method):
    dest = base/('models_'+method)/'resub'
    p = read(dest/'plan.json')
    r = read(dest/'issued.json')
    f = dest/'fit.parquet'
    require(r['lock']==digest(dest/'plan.json') and r['sha']==digest(f) and
            p['config']==provenance(base,method), 'RESUB_INTEGRITY')
    m = p['mapping']
    a = pd.read_parquet(f)
    return pd.DataFrame(a.to_numpy()[:,list(m.values())],index=a.index,columns=list(m))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    run(**vars(parser.parse_args()))
