"""Two separate one-hour realized-volatility readouts at the exact 24 h price clocks.

This is an adaptation of the I60 recipes, not the native intraday task. Forecasts
use percent-squared units internally. Comparisons of changes use the unannualized
square root, in percentage points. An unobservable prior is never substituted.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from scripts import d24_roll as roll, d24_vol as ref, fit_rv as full, rv2_bank as bank, vol_pool as pool
from scripts.d24_source import minute_history
from scripts.vol_features import design
from scripts.vol_measure import aligned, measure, make_panel, Panel
from scripts.vol_sources import RATES, validate_external
from us500.core import ONE, digest, now, read, require, save
from us500.lock import verify_files

CLOCKS = ('open','close')
STAGES = ('fit26','fixed24','fixed25','monthly')


def window(tape, times):
    """The last observation at T comes from the actual [T-1 min, T) quote."""
    ns = pd.DatetimeIndex(times).as_unit('ns').asi8
    keys = ns[:,None] - np.arange(61,0,-1)[None,:]*ONE.value
    px, width = aligned(tape, keys)('close')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        stats, bars = measure(px, width)
    stats.index = times.index
    return stats, bars, width[:,5::5]


def external_at_issue(external, issue):
    # The input file is already dated as of pre-open. Use the *previous*
    # session's pre-open snapshot, even at the close issue, without revisions.
    data = external.shift()
    stale = (data.index.to_series()-data.asof_rates)>pd.Timedelta(days=5)
    data.loc[stale,'asof_rates'] = pd.NaT
    data.loc[stale,['Y'+k for k in RATES]] = np.nan
    today = issue.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()
    for c in [k for k in data if k.startswith('asof_')]:
        require((data[c].isna() | (data[c]<today)).all(), 'AFTER_ISSUE_'+c)
    validate_external(data, issue.index)
    return data


def prepare(tape, base_panel, external, clock):
    require(clock in CLOCKS, 'ENDPOINT_NAME')
    cal = base_panel.calendar
    end = cal[clock]
    issue = end-pd.Timedelta(hours=24)
    meter, bars, width = window(tape,end)
    current, _, _ = window(tape,issue)
    previous = meter.rv.shift()
    can = previous.gt(0) & end.shift().le(issue)
    good = can & meter.rv.gt(0)
    y = pd.DataFrame(dict(issue=issue,end=end,previous_end=end.shift(),previous=previous.where(can),
            target=meter.rv,observed=meter.rv,eligible=good,can_issue=can,
            actual=meter.rv.gt(previous).astype(float).where(good),
            complete=good & meter.m1_ok & meter.m1_ok.shift(fill_value=False),
            source_ok=meter.endpoint_ok,minutes_ok=meter.m1_ok,origin_rv=current.rv), index=cal.index)
    require(((cal.open.shift()-5*ONE<=issue) | cal.open.shift().isna()).all()
            and ((cal.close.shift(2)<=issue) | cal.close.shift(2).isna()).all(), 'PREVIOUS_FEATURES')
    # spectra() consumes only offsets 12:24 for I60, always lagged one row.
    path = np.full((len(cal),24),np.nan)
    path[:,12:24] = bars
    panel = Panel(cal,base_panel.daily.shift(),meter,current,base_panel.pre.shift(),path,width)
    ext = external_at_issue(external,issue)
    return panel, ext, y


def train_indices(y, start, retrospective):
    require(0 < start < len(y), 'SIGMA_PERIOD')
    idx = np.arange(len(y))
    valid = (idx>=22) & y.eligible.to_numpy()
    if not retrospective:
        valid &= (idx < start-1) & y.end.lt(y.issue.iloc[start]).to_numpy()
    t = np.flatnonzero(valid)
    require(len(t)>100 and (retrospective or (t[-1]+1<start and
            y.end.iloc[t].max()<y.issue.iloc[start])), 'SIGMA_TARGET_TIMES')
    return t


def inputs(panel, ext):
    return design(panel,ext,'I60'),bank.make_input(panel,ext,'I60')


def raw_fit(panel, first, second, y, i, j, name):
    retro = name=='fit26'
    t = train_indices(y,i,retro)
    q = np.arange(i,j)
    if retro:
        require(j==len(y) and t[-1]>=i, 'FULL_SIGMA_WINDOW')
    with warnings.catch_warnings(record=True) as diagnostic:
        warnings.simplefilter('always')
        if retro:
            a,b = full.first_family(panel,first,y,t,q,1)
            c = full.second_family(second,y,t,q,1)
        else:
            # Only materialized training rows are visible to the fitting layer.
            older = y.iloc[:i].copy()
            skip = ~np.isin(np.arange(i),t)
            older.loc[skip,['actual','target','observed']] = np.nan
            older.loc[skip,['eligible','complete']] = False
            a,b = roll.first_family(panel,first,older,t,q,1)
            c = roll.second_family(second,older,t,q,1)
    require(not any(issubclass(w.category,ConvergenceWarning) for w in diagnostic),'SIGMA_CONVERGENCE')
    mask = y.can_issue.iloc[q]
    raw = [f.where(mask,np.nan,axis=0) for f in (a,b,c)]
    require(all(f.notna().all(axis=1).equals(mask) and f[~mask].isna().all().all() for f in raw),
            'SIGMA_REFERENCE')
    log = dict(start=str(y.index[i].date()), last=str(y.index[j-1].date()), retrospective=retro,
               n=len(t), count_2026=(y.index[t].year==2026).sum(), first_label=y.end.iloc[t].min(),
               last_label=y.end.iloc[t].max(), issue=y.issue.iloc[i], available=int(mask.sum()),
               warnings=sorted({w.category.__name__ for w in diagnostic}))
    return raw,log


def forecast(raw, y, hist, name):
    if name=='fit26':
        return full.combine(raw,y,hist)
    l,s,m = raw
    past = hist[0].index
    issue = y.issue.loc[l.index[0]]
    start = y.index.get_loc(l.index[0])
    limit = y.index[train_indices(y,start,False)]
    train = y.loc[past.intersection(limit)]
    require(all(a.index.equals(past) for a in hist) and len(train)>100 and
            past.max()<l.index.min() and train.end.max()<issue, 'SIGMA_CALIBRATION')
    a,b,c = (x.loc[train.index] for x in hist)
    ok = l.PERSIST.notna()
    require(ok.any() and all(np.isfinite(f).all().all() for f in (a,b,c)), 'SIGMA_HISTORY')
    prior,level,_ = pool.level_pool(a,l[ok],train.target.to_numpy())
    prob = roll.distribution(prior,train.target,level,level.PERSIST)
    direct = pool.probability_pool(b,s[ok],train.actual.to_numpy(int),a,l[ok])
    one = dict(level=level.reindex(l.index),
            prob=pd.concat([prob,direct],axis=1)[pool.SIGN].reindex(l.index))
    two = dict(level=m,prob=roll.distribution(c,train.target,m,l.PERSIST))
    p,z = ref.parts(one,two,l.index)
    return p,z,len(train)


def recipe(base):
    return dict(code={p.name:digest(p) for p in (Path(__file__),Path(full.__file__),Path(roll.__file__))},
                rv=ref.settings(base,'I60'),hours=24,window=60,step=5,protocol='TRAILING_SIGMA')


def periods(y):
    test = int(y.index.searchsorted('2026-01-01'))
    result = []
    for year in range(2022,2026):
        result.append((str(year),int(y.index.searchsorted(str(year))),int(y.index.searchsorted(str(year+1)))))
    result += [('fixed24',test,len(y)),('fixed25',test,len(y))]
    months = y.index.to_period('M')
    for month in months[test:].unique():
        k = np.flatnonzero(months==month)
        result.append((str(month),int(k[0]),int(k[-1])+1))
    return result+[('fit26',test,len(y))]


def run_endpoint(tape,base_panel,ext,base,clock):
    panel,x,y = prepare(tape,base_panel,ext,clock)
    first,second = inputs(panel,x)
    folder = base/'sigma24'/clock
    folder.mkdir(exist_ok=True,parents=True)
    spec = recipe(base)
    if (folder/'plan.json').exists():
        require(read(folder/'plan.json')['config']==spec,'SIGMA_RECIPE')
        pd.testing.assert_frame_equal(pd.read_parquet(folder/'truth.parquet'),y,check_exact=True,check_freq=False)
    else:
        y.to_parquet(folder/'truth.parquet',compression='zstd')
        save(folder/'plan.json',dict(utc=now(),config=spec,clock=clock,truth=digest(folder/'truth.parquet')))
    lock = digest(folder/'plan.json')
    history = []
    for name,i,j in periods(y):
        dest = folder/name
        dest.mkdir(exist_ok=True,parents=True)
        proof = dest/'issued.json'
        if proof.exists():
            r = read(proof)
            require(r['lock']==lock, 'SIGMA_RUN')
            verify_files(dest,r['files'])
            raw = [pd.read_parquet(dest/(k+'.parquet')) for k in 'abc']
        else:
            print(now(),'SIGMA',clock,name,'START',flush=True)
            # Fixed 2024 uses the withheld 2025 block for issuance only. This gives
            # the same filtered 2026 state without fitting on any 2025 outcome.
            origin = int(y.index.searchsorted('2025-01-01')) if name=='fixed24' else i
            raw,log = raw_fit(panel,first,second,y,origin,j,name)
            if name in STAGES or name.startswith('2026-'):
                old = [pd.concat(col) for col in zip(*history,strict=True)]
                if name=='fixed24':
                    old = [frame.loc[:'2024'] for frame in old]
                p,z,rows = forecast(raw,y,old,name)
                log['calibration_n'] = rows
                if name=='fixed24':
                    p,z = p.loc['2026'],z.loc['2026']
                    raw = [f.loc['2026'] for f in raw]
                require(p.index.equals(y.index[i:j]) and z.index.equals(y.index[i:j])
                        and (z.dropna()>0).all().all() and
                        p.notna().all(1).equals(y.can_issue.iloc[i:j]),'SIGMA_TEST')
                p.to_parquet(dest/'prob.parquet',compression='zstd')
                z.to_parquet(dest/'level.parquet',compression='zstd')
            for k,frame in zip('abc',raw,strict=True):
                frame.to_parquet(dest/(k+'.parquet'),compression='zstd')
            require(recipe(base)==spec,'SIGMA_CHANGED')
            save(proof,dict(utc=now(),fit=log,lock=lock,
                files={f.name:digest(f) for f in dest.glob('*.parquet')}))
            print(now(),'SIGMA',clock,name,'DONE',log['n'],log['available'],flush=True)
        if name not in STAGES:
            history.append(raw)


def load(base,clock,stage):
    require(stage in STAGES and clock in CLOCKS,'SIGMA_REQUEST')
    folder = base/'sigma24'/clock
    plan = read(folder/'plan.json')
    require(plan['config']==recipe(base) and plan['clock']==clock and
            plan['truth']==digest(folder/'truth.parquet'),'SIGMA_INPUTS')
    t = pd.read_parquet(folder/'truth.parquet').loc['2026']
    names = [f'2026-{m:02d}' for m in range(1,13)] if stage=='monthly' else [stage]
    valid = []
    for name in names:
        dest = folder/name
        r = read(dest/'issued.json')
        require(r['lock']==digest(folder/'plan.json') and
                (r['fit']['retrospective']==(name=='fit26')) and
                (name=='fit26' or pd.Timestamp(r['fit']['last_label']) < pd.Timestamp(r['fit']['issue'])),
                'SIGMA_FIT')
        verify_files(dest,r['files'])
        valid.append([pd.read_parquet(dest/(k+'.parquet')) for k in ('prob','level')])
    p,l = (pd.concat(col) for col in zip(*valid,strict=True))
    require(t.index.equals(p.index) and p.index.equals(l.index) and p.shape[1]==213 and l.shape[1]==197
            and p.notna().all(1).equals(t.can_issue) and l.notna().all(1).equals(t.can_issue)
            and (t.end-t.issue==pd.Timedelta(hours=24)).all(), 'SIGMA_AXES')
    return t,p,l


def run(inputs,base,clocks=None):
    raw = minute_history(inputs,base/'source')
    cal = pd.read_parquet(base/'source/calendar.parquet')
    panel = make_panel(raw,cal)
    ext = ref.earlier.read_external(inputs)
    for clock in clocks or CLOCKS:
        run_endpoint(raw,panel,ext,base,clock)
        for stage in STAGES:
            load(base,clock,stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('base',type=Path)
    parser.add_argument('clocks',nargs='*')
    args = parser.parse_args()
    require(set(args.clocks)<=set(CLOCKS),'ENDPOINT')
    run(**vars(args))
