"""Post-outcome feasibility checks. No fitting, model selection or trade signals.

Knowing the answer for every day, can one choose a recorded movement?
Could a convex combination work? Could correcting only the sign work?
The result bounds a restricted set of predictions on the same recorded days.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import move24 as mov, link24, sigma24
from us500.core import digest, now, read, require, save
from us500.lock import verify_files


def forecast_band(value):
    """Solve |value - f| <= 0.05 |f| for f, allowing negative changes and zero."""
    a,b = np.asarray(value,float)/1.05,np.asarray(value,float)/.95
    return np.minimum(a,b),np.maximum(a,b)


def intersection(a,b,c,d):
    return (a<=d) & (b>=c)


def span(x):
    valid = np.isfinite(x)
    available = valid.any(axis=1)
    lo = np.where(valid,x,np.inf).min(axis=1)
    hi = np.where(valid,x,-np.inf).max(axis=1)
    return np.where(available,lo,np.nan),np.where(available,hi,np.nan)


def bounds(days,opening,closing):
    actual = days.c.to_numpy()-days.o.to_numpy()
    a,b = np.asarray(opening,float),np.asarray(closing,float)
    require(a.ndim==2 and a.shape==b.shape and len(a)==len(days) and a.shape[1]>0 and
            days.index.is_unique,'BOUND_SHAPE')
    d = actual[:,None]
    f = b-a
    z = mov.score_change(d,f)
    n = z['valid'].sum(1)
    hits = z['ok'].sum(1)
    direction = z['direction'].sum(1)
    size = z['magnitude'].sum(1)
    lo,hi = span(f)
    o0,o1 = span(a)
    c0,c1 = span(b)
    x,y = c0-o1,c1-o0
    p,q = forecast_band(actual)
    paired = np.isfinite(actual) & (n>0)
    # Check intersection again in outcome space to avoid fragile boundary rounding.
    def cover(s,t):
        include = (actual>=s-0.05*np.abs(s)) & (actual<=t+0.05*np.abs(t))
        other = intersection(s,t,p,q)
        edge = np.isclose(s,q,rtol=1.e-13,atol=1.e-14) | np.isclose(t,p,rtol=1.e-13,atol=1.e-14)
        require((edge | (include==other)).all(),'INTERSECTION')
        return include
    same = cover(lo,hi)
    separate = cover(x,y)
    require(((hits==0) | (same & (size>0) & (direction>0))).all() and
            (~same | separate).all(),'BOUND_ORDER')
    minimum,_ = span(z['abs_error'])
    best_pct,_ = span(z['rel_error'])
    total = np.isfinite(actual)
    return pd.DataFrame(dict(observed=total,paired=paired,n_pairs=n,actual=actual,
        direction=direction,size=size,hits=hits,any_direction=direction>0,
        any_size=size>0,any_hit=hits>0,convex=same,convex_by_level=separate,
        min_error=minimum,min_error_pct=best_pct,pass_lo=p,pass_hi=q,
        min_f=lo,max_f=hi,min_o=o0,max_o=o1,min_c=c0,max_c=c1,
        min_cross=x,max_cross=y),index=days.index)


def aggregate(by_day,mask):
    q = by_day.loc[mask & by_day.observed]
    d = dict(n=len(q),forecast_days=int(q.paired.sum()),total=int(q.hits.sum()))
    for name in ['any_direction','any_size','any_hit','convex','convex_by_level']:
        d[name] = int(q[name].sum())
    return d


def run(base):
    out = base/'feasible24'
    out.mkdir(exist_ok=True,parents=True)
    spec = dict(script=digest(Path(__file__)),mov=digest(base/'move24/issued.json'),
                validation=digest(base/'verification24/verified.json'),
                nature='POST_HOC_LIMITS_WITH_KNOWN_OUTCOMES')
    proof = out/'issued.json'
    if proof.exists():
        r = read(proof)
        require(r['config']==spec,'BOUND_CONFIG')
        verify_files(out,r['files'])
        return r
    rows = []
    paired = pd.read_parquet(base/'move24/sigma_dates.parquet').paired
    validation = read(base/'verification24/verified.json')
    for family,stages,load in [('price',mov.PHASES,mov.price),('sigma',sigma24.STAGES,mov.sigma),
                               ('link',mov.PHASES,link24.load)]:
        for stage in stages:
            key = family+'_'+stage
            p = load(base,stage)
            r = bounds(p.days,p.opening,p.closing)
            require(paired.index.equals(r.index),'BOUND_AXES')
            require(r.hits.sum()==validation['sql'][key]['successful'],'BOUND_SQL')
            if family=='price':
                votes = pd.read_parquet(base/'move24'/('votes_'+stage+'.parquet'))
                np.testing.assert_array_equal(votes.ok,r.hits)
                np.testing.assert_array_equal(votes.agree_direction,r.direction)
            r.to_parquet(out/(key+'.parquet'),compression='zstd')
            for label,mask in [('observed',r.observed),('paired',r.paired),('common',paired)]:
                rows.append(dict(family=family,stage=stage,sample=label,**aggregate(r,mask)))
    frame = pd.DataFrame(rows)
    frame.to_parquet(out/'totals.parquet',index=False,compression='zstd')
    report = dict(utc=now(),config=spec,files={p.name:digest(p) for p in out.glob('*.parquet')})
    save(proof,report)
    print(now(),'FEASIBILITY',len(frame),flush=True)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    run(**vars(parser.parse_args()))
