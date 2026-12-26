"""Independent verification of the signed-change score and trailing endpoint clock."""
from __future__ import annotations

import argparse
from pathlib import Path
import math
import duckdb
import numpy as np
import pandas as pd
from scripts import d24_source, fit_rv, move24, link24, sigma24, compare_rv
from us500.core import digest, now, require, save, read, ONE
from us500.lock import verify_files

# Deliberately compute the condition from the size of the miss, rather than a pair of bounds.
CHANGES = """
  with observations as (
     select id, day, c-o as actual, b-a as predicted, a-o as eo, b-c as ec, a, b
     from pairs
  ), errors as (
     select *, predicted-actual as error, actual is not null as observed,
       actual is not null and predicted is not null as valid
     from observations
  )
  select *, valid and sign(predicted)=sign(actual) as correct,
      valid and sign(predicted)=sign(actual) and abs(error)<=abs(predicted)*0.05 as success,
      valid and abs(abs(predicted)-abs(actual))<=abs(predicted)*0.05 as size_ok,
      100*error/nullif(abs(predicted),0) as rel
  from errors
"""

MEASURES = dict(abs='abs(error)',relative='abs(rel)',signed='error',signed_pct='rel',
                open_abs='abs(eo)',close_abs='abs(ec)',open_signed='eo',close_signed='ec',
                open_pct='100*abs(eo)/a',close_pct='100*abs(ec)/b')
AGG = dict(min='min',max='max',avg='avg',median='median',std='stddev_pop',
           std_sample='stddev_samp',n='count')


def query():
    fields = ['count(*) as n_calendar','count(distinct day) as dates',
        'count(actual) as n','count(error) as paired','count(*)-count(actual) as unavailable',
        'count(actual)-count(error) as abstain','sum(success::int) as ok',
        'sum(correct::int) as direction','sum(size_ok::int) as magnitude',
        '100*sum(success::int)/count(actual) as ok_pct',
        '100*sum(correct::int)/count(actual) as direction_pct',
        '100*sum(success::int)/count(error) as ok_paired_pct',
        '100*sum(success::int)/count(*) as ok_calendar_pct',
        'sqrt(avg(error*error)) as rmse']
    fields += [f'{fun}({formula}) as {measure}_{suffix}' for measure,formula in MEASURES.items()
               for suffix,fun in AGG.items()]
    return 'select id,'+', '.join(fields)+' from outcomes group by id order by id'


def independent(panel,summary):
    n,m = panel.opening.shape
    d = panel.days
    frame = pd.DataFrame(dict(day=np.tile(d.index.values,m),id=np.repeat(panel.ids,n),
                      a=panel.opening.T.ravel(),b=panel.closing.T.ravel(),
                      o=np.tile(d.o,m),c=np.tile(d.c,m)))
    with duckdb.connect(':memory:',config={'threads':1}) as engine:
        engine.register('pairs',frame)
        engine.execute('create view outcomes as '+CHANGES)
        check = engine.sql(query()).df().set_index('id')
        raw = engine.sql('select success from outcomes').df()
    expected = summary.set_index('id').sort_index()
    require(check.index.equals(expected.index) and (check.dates==n).all(),'SQL_AXES')
    check = check.drop(columns='dates')
    for key in check:
        np.testing.assert_allclose(check[key],expected[key],atol=2.e-9,rtol=2.e-11,
                                   equal_nan=True,err_msg=key)
    # A single-thread, non-aggregating projection of the registered frame preserves input order.
    np.testing.assert_array_equal(raw.success.to_numpy(),panel.values()['ok'].T.ravel())
    return dict(models=m,rows=n*m,measures=len(check.columns),successful=int(check.ok.sum()))


def actual_sigma(tape,calendar,clock,truth):
    """Second extraction from the original minute close fields, using log ratios."""
    moments = calendar[clock]
    prior = np.nan
    last = None
    results = []
    for idx,stamp in moments.items():
        end = stamp-ONE
        times = pd.date_range(end-60*ONE,end,freq='5min')
        f = tape.reindex(times)
        x = ((f.a_close+f.b_close)/2.).to_numpy()
        seen = int(np.isfinite(x).sum())
        a = np.nan
        if seen==13:
            require((x>0).all() and (f.a_close>=f.b_close).all(),'INVALID_SIGMA_TICKS')
            values = [100.*math.log(y/z) for y,z in zip(x[1:],x[:-1],strict=True)]
            var = math.fsum(u*u for u in values)
            if var>0.:
                a = var
        row = truth.loc[idx]
        issuance = stamp-pd.Timedelta(hours=24)
        can = bool(np.isfinite(prior) and last<=issuance)
        require(row.end==stamp and row.issue==issuance and row.can_issue==can and
                row.eligible==(can and math.isfinite(a)),'SIGMA_CALENDAR')
        np.testing.assert_allclose([a,prior if can else np.nan],[row.target,row.previous],
                                   equal_nan=True,atol=2.e-10,rtol=0.)
        results.append(dict(session=idx,endpoint=clock,observations=seen,issue=issuance,end=stamp,
                            can_issue=can,observed_rv=a))
        prior,last = a,stamp
    return pd.DataFrame(results)


def check_native(base):
    scores = pd.read_parquet(base/'native24/scores.parquet')
    daily = []
    for key in fit_rv.HORIZONS:
        for stage in compare_rv.PHASES:
            t,p,l,_ = fit_rv.load(base,key,stage)
            board = scores[(scores.key==key)&(scores.scope=='2026')&(scores.stage==stage)].set_index('id')
            mask = t.eligible
            f = l.loc[mask].to_numpy()**.5
            y = t.target.loc[mask].to_numpy()[:,None]**.5
            past = t.previous.loc[mask].to_numpy()[:,None]**.5
            passed = (np.sign(f-past)==np.sign(y-past)) & (abs(y-f)<=.05*abs(f-past))
            np.testing.assert_array_equal(board.loc[l.columns,'sigma_ok'],passed.sum(0))
            correct = p.loc[mask].ge(.5).to_numpy()==t.actual.loc[mask].to_numpy(bool)[:,None]
            np.testing.assert_array_equal(board.loc[p.columns,'hits'],correct.sum(0))
            require(board.loc[~board.level,'sigma_ok'].isna().all(),'DIRECTION_HAS_NO_LEVEL')
            daily.append(dict(key=key,stage=stage,n=int(mask.sum()),models=len(p.columns),
                              levels=len(l.columns),eligible_rows=int(mask.sum())*len(p.columns)))
    return daily


def run(inputs,base):
    move24.verify(base)
    compare_rv.verify(base)
    path = base/'verification24'
    path.mkdir(exist_ok=True,parents=True)
    spec = dict(script=digest(Path(__file__)),move=digest(base/'move24/issued.json'),
                native=digest(base/'native24/issued.json'),
                link={k:digest(base/'link24'/k/'issued.json') for k in move24.PHASES})
    file = path/'verified.json'
    if file.exists():
        r = read(file)
        require(r['config']==spec,'VERIFY_ORIGIN')
        verify_files(path,r['files'])
        return r
    raw = d24_source.minute_history(inputs,base/'source')
    cal = pd.read_parquet(base/'source/calendar.parquet')
    trace = []
    for k in sigma24.CLOCKS:
        truth = pd.read_parquet(base/'sigma24'/k/'truth.parquet')
        trace.append(actual_sigma(raw,cal,k,truth))
    del raw
    pd.concat(trace).to_parquet(path/'hours.parquet',index=False,compression='zstd')
    info = {}
    for family,stages,load in [('price',move24.PHASES,move24.price),('sigma',sigma24.STAGES,move24.sigma),
                               ('link',move24.PHASES,link24.load)]:
        for stage in stages:
            name = family+'_'+stage
            src = base/'link24'/stage/'scores.parquet' if family=='link' else base/'move24'/(name+'.parquet')
            info[name] = independent(load(base,stage),pd.read_parquet(src))
            print(now(),name,info[name],flush=True)
    r = dict(utc=now(),config=spec,sql=info,native=check_native(base),
             files={'hours.parquet':digest(path/'hours.parquet')})
    save(file,r)
    return r


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('base',type=Path)
    run(**vars(a.parse_args()))
