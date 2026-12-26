"""Training-only price readout for historical sign models. No observed test open as an input."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import d24_core as core, d24_pool
from us500.core import digest, now, read, require, save
from us500.models import scale
from us500.scale import SCALE_GROUP, predict_positive

SHRINK = 128.
MIN_MAG = .01
MODES = ('fixed24','fixed25','monthly','daily','fit26')
EXTRA = ['cal_dow_sin','cal_dow_cos','cal_since_break','cal_tom',
         'pa_oc','pre_gap','pre_spread_bp','mom_r60','vol_squeeze']


def robust_location(a,y,b,penalty=.35):
    """IRLS with a robust scale estimated on the current training partition."""
    ok = np.isfinite(y)
    require(ok.sum()>=60,'GAP_HISTORY')
    u,v = scale(a[ok],b)
    x,q = np.c_[np.ones(len(u)),u],np.c_[np.ones(len(v)),v]
    y = y[ok]
    centre = np.median(y)
    bound = max(.01,1.5*np.median(np.abs(y-centre)))
    penalty_matrix = np.eye(x.shape[1])*len(y)*penalty
    penalty_matrix[0,0] = 0.
    coef = np.zeros(x.shape[1])
    coef[0] = centre
    for _ in range(5):
        h = np.minimum(1.,bound/(1.e-10+np.abs(y-x@coef)))
        coef = np.linalg.solve(x.T@(h[:,None]*x)+penalty_matrix,x.T@(h*y))
    return q@coef


class Head:
    def __init__(self,d):
        self.d = d
        self.h = d.y.pre.to_numpy(float)
        self.gap = 1.e4*np.log(d.y.o.to_numpy(float)/self.h)
        self.mag = np.abs(d.ret)
        age = d.y.age_min.to_numpy(float)
        horizon = (d.y.open_ts-d.y.issue).dt.total_seconds().to_numpy()/3600.
        self.x = d.mat[:,d.fields(SCALE_GROUP)[0]]
        self.u = np.c_[self.x,d.x[EXTRA].to_numpy(),np.log1p(age),age>0,horizon]

    def base(self,t,q):
        g = robust_location(self.u[t],self.gap[t],self.u[q])
        m = predict_positive(self.x[t],self.mag[t],self.x[q])[0]
        require(np.isfinite(g).all() and np.isfinite(m).all(),'LEVEL_INPUT')
        return g,m

    def residuals(self):
        """Price readout residuals come from forward-only monthly fits starting in 2022."""
        n = len(self.h)
        errors = np.full((n,2),np.nan)
        for t,q in self.d.folds(0,1):
            g,m = self.base(t,q)
            errors[q,0] = (self.gap[q]-g).clip(-100.,100.)
            errors[q,1] = (np.log1p(self.mag[q])-np.log1p(m)).clip(-np.log(3),np.log(3))
        return errors


class Correction:
    """Sign-specific shrunk residual offsets. Each row is added only after maturity."""
    def __init__(self,n):
        self.sums = np.zeros((2,3,n))
        self.stop = 0

    def update(self,stop,scores,err,ok):
        require(stop>=self.stop,'CALIBRATION_TIME')
        indices = np.flatnonzero(ok[self.stop:stop])+self.stop
        if len(indices):
            x = scores[indices]
            y = np.c_[np.ones(len(indices)),err[indices]]
            require(np.isfinite(y).all(),'NON_FINITE_RESIDUAL')
            for j,mask in enumerate([x<.5,x>=.5]):
                self.sums[j] += y.T@mask.astype(float)
        self.stop = stop

    def terms(self):
        all_rows = self.sums.sum(axis=0)
        centre = all_rows[1:]/np.maximum(1.,all_rows[0])
        return (self.sums[:,1:]-self.sums[:,0:1]*centre)/(self.sums[:,0:1]+SHRINK)


def pair(anchor,gap,magnitude,score,adjust):
    up = score>=.5
    require(score.ndim==2 and adjust.shape==(2,2,score.shape[1]),'READOUT_SHAPE')
    g = gap[:,None]+np.where(up,adjust[1,0],adjust[0,0])
    m = np.expm1(np.log1p(magnitude)[:,None]+np.where(up,adjust[1,1],adjust[0,1]))
    opening = anchor[:,None]*np.exp(g/1.e4)
    closing = opening*np.exp(np.where(up,1.,-1.)*np.maximum(m,MIN_MAG)/1.e4)
    keep = np.isfinite(score)
    require((opening[keep]>0).all() and np.isfinite(closing[keep]).all() and
            np.array_equal((closing>opening)[keep],up[keep]),'DIRECTION_MISMATCH')
    return np.where(keep,opening,np.nan),np.where(keep,closing,np.nan)


def predict(d,stage,prior,signals):
    require(stage in MODES and prior.index.equals(d.ix) and
            signals.index.equals(d.ix[d.ix.year==2026]) and signals.columns.equals(prior.columns),
            'READOUT_AXES')
    env = Head(d)
    oof = prior.to_numpy(copy=True)
    scores = signals.to_numpy()
    start = int(d.ix.searchsorted(core.FIRST))
    if stage=='daily':
        oof[start:] = scores
    err = env.residuals()
    ok = d.labels & np.isin(d.sign,[-1.,1.]) & np.isfinite(err).all(1)
    correction = Correction(len(signals.columns))
    op = np.full_like(scores,np.nan)
    cl = op.copy()
    covered = []
    audit = []
    for t,q in core.folds(d,stage,0,1):
        stop = core.boundary(d,stage,q[0])
        require(t[-1]<stop and (stage=='fit26' or d.end_ts[stop-1]<d.issue[q[0]]),
                'CALIBRATION_CUTOFF')
        g,m = env.base(t,q)
        correction.update(stop,oof,err,ok)
        out = q-start
        op[out],cl[out] = pair(env.h[q],g,m,scores[out],correction.terms())
        covered.extend(out)
        for i,j in enumerate(q):
            audit.append(dict(date=d.ix[j],last_label=d.ix[t[-1]],mature=d.y.end_ts.iloc[t[-1]],
                      issued=d.y.issue.iloc[j],n=len(t),offset_pb=g[i],mag_pb=m[i],readout=stage=='fit26'))
    require(covered==list(range(len(scores))) and np.array_equal(np.isnan(op),np.isnan(scores)),
            'FORECAST_COVERAGE')
    return op,cl,pd.DataFrame(audit).set_index('date')


def settings(base,method,stage):
    source = base/('pools_'+method)
    use = [stage] if method=='pre' else list(dict.fromkeys(
           ['history','history' if stage=='monthly' else stage]))
    return dict(method=method,stage=stage,input=core.input_digests(base,method),
         pools={key:digest(source/key/'issued.json') for key in use},
         head=digest(Path(__file__)),protocol={s:digest(base/'contract'/s) for s in
           ['DWA_ZEGARY_PL.md','POZIOMY_PL.md']},classifiers=core.provenance(base,method,stage))


def values(base,method,stage):
    dest = base/('levels_'+method)/stage
    plan = read(dest/'plan.json')
    r = read(dest/'issued.json')
    require(r['lock']==digest(dest/'plan.json') and
            plan['config']==settings(base,method,stage) and
            all(digest(dest/k)==v for k,v in r['files'].items()),'LEVEL_PROVENANCE')
    m = pd.read_parquet(dest/'clock.parquet')
    parts = [np.load(dest/(key+'.npy'),allow_pickle=False) for key in ('scores','opening','closing')]
    require(all(v.shape==(len(m),len(d24_pool.ids(base))) for v in parts),'LEVEL_DIM')
    return m,*parts


def run(base,method,stages):
    d = core.sample(base,method)
    code = 'fixed24' if method=='pre' else 'history'
    history = d24_pool.load(base,method,code)
    for stage in stages:
        require(method!='pre' or stage=='fixed24','PRE_REFERENCE')
        dest = base/('levels_'+method)/stage
        dest.mkdir(exist_ok=True,parents=True)
        if (dest/'issued.json').exists():
            values(base,method,stage)
            continue
        config = settings(base,method,stage)
        if (dest/'plan.json').exists():
            require(read(dest/'plan.json')['config']==config,'READOUT_PLAN')
        else:
            save(dest/'plan.json',dict(utc=now(),config=config))
        signals = (history.loc[core.FIRST:] if method=='pre' or stage=='monthly'
                   else d24_pool.load(base,method,stage))
        op,cl,clock = predict(d,stage,history,signals)
        for key,x in [('scores',signals.to_numpy()),('opening',op),('closing',cl)]:
            np.save(dest/(key+'.npy'),x,allow_pickle=False)
        clock.to_parquet(dest/'clock.parquet')
        records = {p.name:digest(p) for p in dest.iterdir() if p.name!='plan.json'}
        require(config==settings(base,method,stage),'READOUT_CHANGED')
        save(dest/'issued.json',dict(utc=now(),lock=digest(dest/'plan.json'),files=records))
        print(now(),'LEVELS',method,stage,op.shape,flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    a.add_argument('method',choices=['pre','close','open'])
    a.add_argument('stages',nargs='+',choices=MODES)
    run(**vars(a.parse_args()))
