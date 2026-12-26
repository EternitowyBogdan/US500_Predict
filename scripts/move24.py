"""Absolute changes between two independently issued point forecasts.

The admissible error is 5% of the *predicted change*. Preserve unavailable
observations, abstentions, neutral forecasts and incompatible sign-only tasks.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scripts import (d24_score as study, d24_reference as reference,
                     d24_uncertainty as boot, sigma24)
from us500.core import digest, now, read, require, save
from us500.lock import verify_files

PHASES = ('fit26','daily','fixed25','fixed24','monthly')
NAMES = ('min','max','avg','median','std')
BASIC = ['A1','A2','A3','A4','A5','A6','A6_GB','A7','F501','F502','F502P','PD19','E11','S17']


def ratio(num,den):
    a,b = np.broadcast_arrays(np.asarray(num,float),np.asarray(den,float))
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=np.isfinite(b)&(b!=0))


def score_change(real,forecast):
    """Signed inputs of either sign. Closed boundaries, exact zero handled separately."""
    d,f = np.broadcast_arrays(np.asarray(real,float),np.asarray(forecast,float))
    observed = np.isfinite(d)
    issued = np.isfinite(f)
    valid = observed & issued
    direction = valid & (np.sign(d)==np.sign(f))
    hit = direction & study.inside(d,f)
    magnitude = valid & study.inside(abs(d),abs(f))
    error = np.where(valid,f-d,np.nan)
    require(np.array_equal(hit,direction & magnitude),'INCONSISTENT_TOLERANCE')
    return dict(observed=observed,issued=issued,valid=valid,direction=direction,ok=hit,
          magnitude=magnitude,delta=np.where(observed,d,np.nan),forecast=np.where(issued,f,np.nan),
          limit=np.where(issued,.05*abs(f),np.nan),error=error,abs_error=abs(error),
          rel_error=ratio(100.*abs(error),abs(f)),signed_pct=ratio(100.*error,abs(f)))


def status(data):
    return np.select([~data['observed'],~data['issued'],data['ok'],data['direction']],
                     ['UNAVAILABLE','ABSTAIN','OK','DIRECTION_ONLY'],default='MISS')


def moments(out,prefix,x,date):
    """Population summary over finite errors. A forecast of zero has no percent error."""
    a = np.asarray(x,float)
    require(a.ndim==2 and len(a)==len(date) and not np.isinf(a).any(),'ERROR_AXES')
    seen = np.isfinite(a)
    out[prefix+'_n'] = count = seen.sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for label,metric in zip(NAMES,[np.nanmin,np.nanmax,np.nanmean,np.nanmedian,np.nanstd],strict=True):
            out[prefix+'_'+label] = metric(a,axis=0)
        out[prefix+'_std_sample'] = np.nanstd(a,axis=0,ddof=1)
    if prefix in ('abs','relative','open_abs','close_abs'):
        for name,fill,op in [('min',np.inf,np.argmin),('max',-np.inf,np.argmax)]:
            indices = op(np.where(seen,a,fill),axis=0)
            out[prefix+'_'+name+'_date'] = date.take(indices).where(count!=0)


def summary(ids,day,z):
    n,m = z['ok'].shape
    require(len(ids)==m and len(day)==n and len(set(ids))==m and day.is_unique,'AXES')
    total = z['observed'].sum(0)
    ok,valid,direction = (z[k].sum(0) for k in ('ok','valid','direction'))
    plus,minus,zero = [z['observed'] & (np.sign(z['delta'])==v) for v in (1,-1,0)]
    positive = (z['direction'] & plus).sum(0)
    negative = (z['direction'] & minus).sum(0)
    up = (z['forecast']>0)&z['valid']
    dn = (z['forecast']<0)&z['valid']
    tp,tn = positive.astype(float),negative.astype(float)
    fp,fn = (up & minus).sum(0),(dn & plus).sum(0)
    out = dict(id=ids,n_calendar=n,n=total,paired=valid,unavailable=n-total,abstain=total-valid,
               coverage_pct=ratio(100.*valid,total),n_up=plus.sum(0),n_down=minus.sum(0),n_zero=zero.sum(0),
               calls_up=up.sum(0),calls_down=dn.sum(0),calls_zero=valid-up.sum(0)-dn.sum(0),
               up_hits=positive,down_hits=negative,direction=direction,direction_pct=ratio(100.*direction,total),
               direction_paired_pct=ratio(100.*direction,valid),
               balanced_pct=50.*(ratio(tp,plus.sum(0))+ratio(tn,minus.sum(0))),
               mcc=ratio(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
               magnitude=z['magnitude'].sum(0),magnitude_pct=ratio(100.*z['magnitude'].sum(0),total),
               ok=ok,ok_pct=ratio(100.*ok,total),ok_paired_pct=ratio(100.*ok,valid),
               ok_calendar_pct=100.*ok/n,direction_only=direction-ok,wrong_direction=valid-direction,
               pass_if_direction_pct=ratio(100.*ok,direction),
               rmse=np.sqrt(ratio(np.nansum(z['error']**2,axis=0),valid)))
    for k,j in [('abs','abs_error'),('relative','rel_error'),('signed','error'),('signed_pct','signed_pct')]:
        moments(out,k,z[j],day)
    for k in ('open','close'):
        if k+'_error' in z:
            moments(out,k+'_abs',abs(z[k+'_error']),day)
            moments(out,k+'_pct',z[k+'_pct'],day)
            moments(out,k+'_signed',z[k+'_error'],day)
    if 'level_ok' in z:
        out.update(both_levels=z['level_ok'].sum(0),direction_levels=(z['level_ok']&z['direction']).sum(0))
    require(np.array_equal(ok+out['wrong_direction']+out['direction_only']+out['abstain']+out['unavailable'],
                           np.full(m,n)), 'STATUS_SUM')
    return pd.DataFrame(out)


@dataclass
class Panel:
    days: pd.DataFrame
    ids: list
    opening: np.ndarray
    closing: np.ndarray

    def values(self):
        day = self.days
        a,b = self.opening,self.closing
        require(a.shape==b.shape==(len(day),len(self.ids)) and day.index.is_monotonic_increasing and
                day.index.is_unique and (day.index.year==2026).all(), 'TEST_FRAME')
        for c,h in [('o','open_ts'),('c','end_ts')]:
            require((day[h]-day['issue_'+c]==pd.Timedelta(hours=24)).all(), 'ENDPOINT_24H')
        o,c = day.o.to_numpy()[:,None],day.c.to_numpy()[:,None]
        z = score_change(c-o,b-a)
        z['level_ok'] = z['valid'] & study.inside(o,a) & study.inside(c,b)
        z['return_ok'] = z['direction'] & study.inside(100.*(c-o)/o,100.*(b-a)/a)
        for key,f,r in [('open',a,o),('close',b,c)]:
            z[key+'_error'] = f-r
            z[key+'_pct'] = ratio(100.*abs(f-r),abs(f))
        return z

    def series(self,key):
        j = self.ids.index(key)
        p = Panel(self.days,[key],self.opening[:,j:j+1],self.closing[:,j:j+1])
        fields = p.values()
        out = self.days.copy()
        out['id'] = key
        out['o_hat'],out['c_hat'] = self.opening[:,j],self.closing[:,j]
        for k,v in fields.items():
            out[k] = v[:,0]
        out['status'] = status(fields).ravel()
        out['cum_hits'] = out.ok.cumsum()
        out['cum_pct'] = ratio(100.*out.cum_hits,out.observed.cumsum())
        return out


def price(base,stage):
    data = study.fetch(base,'dual',stage)
    return Panel(data.days,data.ids,data.opening,data.closing)


def sigma(base,stage):
    t,p,o = sigma24.load(base,'open',stage)
    u,q,c = sigma24.load(base,'close',stage)
    require(t.index.equals(u.index) and p.columns.equals(q.columns) and o.columns.equals(c.columns),
            'SIGMA_CLOCKS')
    day = pd.DataFrame(dict(open_ts=t.end,end_ts=u.end,issue_o=t.issue,issue_c=u.issue,
        o=np.sqrt(t.target),c=np.sqrt(u.target),previous_o=np.sqrt(t.previous),previous_c=np.sqrt(u.previous),
        complete=t.minutes_ok & u.minutes_ok,can_o=t.can_issue,can_c=u.can_issue))
    return Panel(day,o.columns.to_list(),np.sqrt(o.to_numpy()),np.sqrt(c.to_numpy()))


def common(out,mask,z,prefix):
    use = np.asarray(mask,dtype=bool)
    require(use.ndim==1 and len(use)==len(z['ok']) and use.any(),'COMMON_DATES')
    out[prefix+'_n'] = int(use.sum())
    for k in ('direction','ok','valid','magnitude'):
        out[prefix+'_'+k] = z[k][use].sum(0)
    out[prefix+'_mae'] = np.nanmean(z['abs_error'][use],axis=0)
    return out


def votes(p,z,ranking):
    """Contemporaneous agreement is separate from knowing the realized answer."""
    s = np.sign(z['forecast'])
    n = len(s)
    full = z['issued'].sum(1)
    ids = p.ids
    chosen = ranking.id[ranking.ok==ranking.ok.max()].to_list()
    out = dict(day=p.days.index,o=p.days.o,c=p.days.c,up=(s>0).sum(1),down=(s<0).sum(1),
               flat=(s==0).sum(1),issued=full,n=len(ids),agree_direction=z['direction'].sum(1),
               direction_pct=100.*z['direction'].mean(1),ok=z['ok'].sum(1),ok_pct=100.*z['ok'].mean(1))
    a = s[:,[ids.index(k) for k in BASIC]]
    cover = np.isin(a,[-1.,1.]).all(1)
    up = (a>0).sum(1)
    out.update(up14=np.where(cover,up,np.nan),down14=np.where(cover,14-up,np.nan),
               dissent14=np.where(cover,200.*np.minimum(up,14-up)/14,np.nan))
    for k in dict.fromkeys(chosen+['M09','GPX_3_0955','A5','UP']):
        j = ids.index(k)
        agree = (s==s[:,[j]]).sum(1)
        out[k+'_agreement_pct'] = np.where(z['issued'][:,j],ratio(100.*agree,full),np.nan)
        out[k+'_ok'] = z['ok'][:,j]
        out[k+'_running_pct'] = 100.*z['ok'][:,j].cumsum()/np.arange(1,n+1)
    return pd.DataFrame(out).reset_index(drop=True)


def controls(p):
    """Only observations available at the corresponding issue enter the naive references."""
    a,b = (p.days[c].to_numpy() for c in ['ref_o','ref_c'])
    # Reference one holds the last observation at each respective issue.
    # Reference two preserves the first forecast at both issues, for a zero change.
    return Panel(p.days,['LAST_PER_ISSUE','FLAT_MOVE'],np.column_stack([a,a]),np.column_stack([b,a]))


def comparison(p,z,old,ref,paired):
    out = summary(p.ids,p.days.index,z)
    require(p.days.index.equals(ref.index) and old.id.tolist()==p.ids and
            np.array_equal(old.move_green,out.ok) and np.array_equal(old.direction,out.direction)
            and np.array_equal(old.green,out.direction_levels),'PRICE_CHECK')
    for k in NAMES:
        np.testing.assert_allclose(out['abs_'+k],old['move_pts_'+k],rtol=1.e-12,atol=1.e-10)
    out['return_ok'] = z['return_ok'].sum(0)
    fresh = p.days.age_min_o.eq(0)&p.days.age_min_c.eq(0)
    common(out,fresh,z,'fresh')
    common(out,~fresh,z,'older')
    if paired is not None:
        require(paired.index.equals(p.days.index),'SIGMA_PRICE_DATE')
        common(out,paired,z,'sigma')
    spx = score_change((ref.spx_c-ref.spx_o).to_numpy()[:,None],z['forecast'])
    for prefix,mask in [('spx',ref.spx_available),('clean',ref.clean)]:
        common(out,mask,spx,prefix)
        common(out,mask,z,'cfd_'+prefix)
    return out


def quantity(z):
    raw = z['forecast'].T
    # Compare complete trajectories, not the nominal size of the registry.
    code = np.where(np.isnan(raw),2,np.sign(raw)).astype(np.int8)
    return dict(models=len(raw),unique_sign_paths=len(np.unique(code,axis=0)),
                unique_ok_paths=len(np.unique(np.packbits(z['ok'].T,axis=1),axis=0)),
                unique_point_paths=len(np.unique(np.nan_to_num(raw,nan=-np.inf),axis=0)))


def prices(base,dest,stage,ref,paired):
    p = price(base,stage)
    z = p.values()
    old = study.validate(base,'dual',stage)
    out = comparison(p,z,old,ref,paired)
    day = p.days
    control = controls(p)
    ctl = summary(control.ids,day.index,control.values())
    vote = votes(p,z,out)
    tables = {'price':out,'votes':vote,'naive':ctl}
    if stage=='fit26':
        tables['dates'] = day[['open_ts','end_ts','o','c','issue_o','issue_c','anchor_o','anchor_c',
            'ref_o','ref_c','age_min_o','age_min_c']].join(ref[['spx_o','spx_c','spx_available','clean']])
    if stage=='daily':
        for length in (5,10,20):
            rows = boot.inference(z['ok'],p.ids,block=length,reps=10000)
            np.testing.assert_allclose(rows.pct,out.ok_pct,rtol=0.,atol=1.e-10)
            tables['paired_block'+str(length)] = boot.power(rows)
    for k,data in tables.items():
        data.to_parquet(dest/(k+'_'+stage+'.parquet'),index=k=='dates',compression='zstd')
    result = dict(**quantity(z),max_ok=int(out.ok.max()),ties=out.loc[out.ok==out.ok.max(),'id'].tolist(),
                  best_direction=int(out.direction.max()),best_mae=float(out.abs_avg.min()))
    print(now(),'PRICE',stage,result,flush=True)
    return result


def sigma_scores(base,dest,stage):
    p = sigma(base,stage)
    z = p.values()
    out = summary(p.ids,p.days.index,z)
    paired = p.days.can_o & p.days.can_c & p.days.o.notna() & p.days.c.notna()
    require((z['valid']==paired.to_numpy()[:,None]).all(),'SIGMA_COMMON_SUPPORT')
    out = common(out,paired & p.days.complete,z,'complete')
    for k in ('open','close'):
        t,prob,level = sigma24.load(base,k,stage)
        side = refit_direction(t,prob,level)
        side.to_parquet(dest/('sigma_'+k+'_'+stage+'.parquet'),index=False,compression='zstd')
    model = Panel(p.days,['LAST_HOURS'],p.days.previous_o.to_numpy()[:,None],
                  p.days.previous_c.to_numpy()[:,None])
    basecase = summary(model.ids,p.days.index,model.values())
    require(basecase.paired.iat[0]==paired.sum(),'SIGMA_PERSIST_SUPPORT')
    basecase.to_parquet(dest/('sigma_naive_'+stage+'.parquet'),index=False)
    out.to_parquet(dest/('sigma_'+stage+'.parquet'),index=False,compression='zstd')
    if stage=='fit26':
        p.days.assign(paired=paired).to_parquet(dest/'sigma_dates.parquet',compression='zstd')
    result = dict(**quantity(z),n=int(out.n.iat[0]),paired=int(paired.sum()),max_ok=int(out.ok.max()),
          ties=out.loc[out.ok==out.ok.max(),'id'].tolist(),best_direction=int(out.direction.max()))
    print(now(),'SIGMA',stage,result,flush=True)
    return paired,result


def refit_direction(t,prob,level):
    """Class-only rows are comparable at each clock against its own last measured value."""
    ok = t.eligible
    active = prob.loc[ok]
    decision = active.ge(.5).to_numpy()
    observed = t.actual.loc[ok].to_numpy(bool)[:,None]
    require(active.notna().all().all() and (t.previous_end[ok]<=t.issue[ok]).all(),
            'SIGMA_SIGN_ORIGIN')
    good = decision==observed
    return pd.DataFrame(dict(id=prob.columns,n=len(active),hits=good.sum(0),accuracy=good.mean(0),
                 has_level=prob.columns.isin(level.columns),prevalence=observed.mean(),
                 balanced=(good[observed.ravel()].mean(0)+good[~observed.ravel()].mean(0))/2.,
                 brier=((active.to_numpy()-observed)**2).mean(0)))


def settings(base):
    return dict(code=digest(Path(__file__)),bootstrap=digest(Path(boot.__file__)),
        other=digest(Path(reference.__file__)),source=digest(base/'source/source.json'),
        price={s:digest(base/'tables'/('dual_'+s)/'issued.json') for s in PHASES},
        sigma={p.relative_to(base).as_posix():digest(p) for p in (base/'sigma24').glob('*/*/issued.json')},
        spx=digest(base/'contract/spx.zip'),metric='SIGN_AND_ABSOLUTE_ERROR_LE_5PCT_PREDICTED_CHANGE')


def verify(base):
    dest = base/'move24'
    proof = read(dest/'issued.json')
    require(read(dest/'plan.json')['config']==settings(base) and
            proof['lock']==digest(dest/'plan.json'),'MOVE24_INTEGRITY')
    verify_files(dest,proof['files'])
    return proof


def run(base):
    dest = base/'move24'
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'issued.json').exists():
        return verify(base)
    plan = dest/'plan.json'
    spec = settings(base)
    if plan.exists():
        require(read(plan)['config']==spec,'MOVE24_CONFIG')
    else:
        save(plan,dict(utc=now(),config=spec))
    logs = {}
    paired = None
    for stage in sigma24.STAGES:
        current,info = sigma_scores(base,dest,stage)
        require(paired is None or paired.equals(current),'UNEQUAL_SIGMA_SUPPORT')
        paired = current
        logs['sigma_'+stage] = info
    ref = reference.endpoint_table(base)
    for stage in PHASES:
        logs['price_'+stage] = prices(base,dest,stage,ref,paired)
    require(spec==settings(base),'MOVE24_CHANGED')
    save(dest/'issued.json',dict(utc=now(),lock=digest(plan),analysis=logs,
            files={p.name:digest(p) for p in dest.glob('*.parquet')}))
    return verify(base)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    run(**vars(parser.parse_args()))
