"""Recompute the session tests independently in DuckDB and preserve the paired observations.

The SQL does not call any of the vectorized scoring functions. Inputs are explicit
forecasts, archived BID/ASK endpoints and session dates. No market data is downloaded.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scripts import d24_bridge, d24_score, d24_source, d24_core
from us500.core import ONE, digest, now, read, require, save, schedule
from us500.lock import verify_files

# Relative deviations are measured from the forecast. This also handles negative moves.
DETAIL = """
    with raw as (
        select *,
            c-o as delta, c_hat-o_hat as pred_delta,
            abs(o_hat-o) as eo, abs(c_hat-c) as ec,
            o_hat is not null and c_hat is not null as valid
        from input_forecasts
    ), tests as (
        select *, valid and sign(pred_delta)=sign(delta) as direction,
            coalesce(eo <= 0.05*o_hat,false) as open5,
            coalesce(ec <= 0.05*c_hat,false) as close5,
            eo*100/o_hat as open_pct, ec*100/c_hat as close_pct,
            abs(pred_delta-delta) as move_pts,
            abs(100*pred_delta/o_hat-100*delta/o) as return_pp
        from raw
    ), flags as (
        select *, valid and open5 and close5 as both5,
            case when valid then greatest(open_pct,close_pct) end as pair_pct,
            case when valid then greatest(eo,ec) end as pair_pts,
            direction and move_pts<=0.05*abs(pred_delta) as move_green,
            direction and return_pp<=5*abs(pred_delta/o_hat) as return_green,
            direction and eo<=5 and ec<=5 as five_points
        from tests
    )
    select *, direction and both5 as green, direction and close5 as close_green,
        case when not valid then 'ABSTAIN' when direction and both5 then 'OK'
             when direction then 'DIRECTION_ONLY' when both5 then 'LEVELS_ONLY'
             else 'MISS' end as status
    from flags
"""
COUNTS = dict(issued='valid', abstain='not valid', green='green', direction='direction',
              both5='both5', open5='open5', close5='close5', five_points='five_points',
              close_green='close_green', move_green='move_green', return_green='return_green',
              dir_only='valid and direction and not both5',
              levels_only='valid and not direction and both5',
              neither='valid and not direction and not both5', calls_up='pred_delta>0',
              calls_down='pred_delta<0', up_hits='direction and delta>0',
              down_hits='direction and delta<0', fresh_green='fresh and green',
              old_green='not fresh and green', fresh_n='fresh', old_n='not fresh',
              up_days='delta>0', down_days='delta<0', flat_days='delta=0')
MEASURES = dict(open_pts='eo',close_pts='ec',open_pct='open_pct',close_pct='close_pct',
                pair_pts='pair_pts',pair_pct='pair_pct',move_pts='move_pts',
                return_pp='return_pp',mean_pair_pct='(open_pct+close_pct)/2',
                open_signed='o_hat-o',close_signed='c_hat-c',move_signed='pred_delta-delta',
                return_signed='100*pred_delta/o_hat-100*delta/o')
METRICS = dict(avg='avg',min='min',max='max',median='median',std='stddev_pop',std_sample='stddev_samp')
EXPORTED = """select id, session, o, c, o_hat, c_hat, direction, open5, close5, green, status,
                     eo as open_pts, ec as close_pts, open_pct, close_pct, pair_pct, move_pts,
                     move_green, return_green, fresh from detail order by id, session"""


def query():
    expressions = ['count(*) as n','count(distinct session) as dates',
                   '100*avg(green::int) as green_pct','100*avg(valid::int) as coverage_pct',
                   '100*avg(direction::int) as direction_pct','100*avg(both5::int) as levels_pct',
                   '100*avg(move_green::int) as move_green_pct',
                   '100*avg(return_green::int) as return_green_pct',
                   'sqrt(avg(ec*ec)) as close_rmse','sqrt(avg(eo*eo)) as open_rmse',
                   'count(eo) as open_score_n','count(ec) as close_score_n',
                   'avg(100*eo/o) as open_mape_actual','avg(100*ec/c) as close_mape_actual']
    expressions.extend(f'count(*) filter(where {expr}) as {k}' for k,expr in COUNTS.items())
    expressions.extend(f'{fun}({formula}) as {name}_{suffix}'
                       for name,formula in MEASURES.items() for suffix,fun in METRICS.items())
    return 'select id, '+', '.join(expressions)+' from detail group by id order by id'


def raw_prices(inputs,base):
    """Second extraction from the tape with an independent exchange calendar lookup."""
    source = base/'source'
    full = pd.read_parquet(source/'truth.parquet')
    cal = schedule(pd.Timestamp('2026-01-01',tz='UTC'),pd.Timestamp(read(source/'request.json')['end'],tz='UTC'))
    raw = d24_source.minute_history(inputs,source)
    test = full.loc['2026']
    require(test.index.equals(cal.index) and cal.open.equals(test.open_ts) and
            cal.close.equals(test.end_ts),'RAW_CALENDAR')
    for edge,t,bar in [('o',cal.open,'open'),('c',cal.close-ONE,'close')]:
        bid = raw.loc[t,'b_'+bar].to_numpy()
        ask = raw.loc[t,'a_'+bar].to_numpy()
        require(np.all((ask>=bid)&(bid>0)), 'CROSSED_ENDPOINT')
        np.testing.assert_array_equal(bid,test['b'+edge])
        np.testing.assert_array_equal(ask,test['a'+edge])
        np.testing.assert_array_equal((bid+ask)/2.,test[edge])
    require(test.index.is_unique and test.eligible.all() and
            np.array_equal(np.sign(test.c-test.o),test.y),'RAW_OUTCOME')
    audits = {}
    for method in ('close','open','pre'):
        tab = pd.read_parquet(base/method/'time.parquet').loc['2026']
        end = cal.close if method=='close' else cal.open
        delta = pd.Timedelta(milliseconds=1) if method=='pre' else pd.Timedelta(days=1)
        require(tab.index.equals(cal.index) and (end-tab.issue==delta).all(),'CLOCK_DELTA')
        pos = raw.index.searchsorted(tab.issue-ONE, side='right')-1
        exact = raw.index[pos]+ONE
        price = raw.iloc[pos][['b_close','a_close']].sum(axis=1).to_numpy()/2.
        require((tab.anchor==exact).all() and (tab.anchor<=tab.issue).all() and
                ((tab.issue.dt.floor('min')-exact)/ONE==tab.age_min).all(),'STALE_MARK')
        np.testing.assert_array_equal(tab.ref,price)
        audits[method] = dict(exact=int((tab.issue==exact).sum()),age_max=float(tab.age_min.max()))
    return dict(n=len(test),up=int((test.y>0).sum()),clock=audits)


def rows(panel):
    day = panel.days
    n,m = panel.opening.shape
    valid = (day.o>0)&(day.c>0)&np.isfinite(day.o)&np.isfinite(day.c)
    require(valid.all() and day.index.is_unique and len(day)==n and
            len(panel.ids)==len(set(panel.ids))==m,'UNUSABLE_OBSERVATIONS')
    return pd.DataFrame(dict(id=pd.Categorical.from_codes(np.repeat(np.arange(m),n),panel.ids),
        session=np.tile(day.index.to_numpy(),m),o=np.tile(day.o.to_numpy(),m),
        c=np.tile(day.c.to_numpy(),m),o_hat=panel.opening.T.ravel(),c_hat=panel.closing.T.ravel(),
        fresh=np.tile(((day.age_min_o==0)&(day.age_min_c==0)).to_numpy(),m)))


def reconcile(panel,ranking,export=None):
    """Check all summaries including population and sample standard deviations."""
    require(ranking.id.tolist()==panel.ids,'AUDIT_IDS')
    with duckdb.connect(':memory:',config={'threads':1,'memory_limit':'1GB'}) as conn:
        conn.register('input_forecasts',rows(panel))
        conn.execute('create view detail as '+DETAIL)
        observed = conn.sql(query()).df().set_index('id')
        observed.index = observed.index.astype(str)
        expected = ranking.set_index('id').loc[observed.index]
        require(len(expected)==len(ranking) and (observed.dates==len(panel.days)).all(),
                'AUDIT_DATES')
        fields = observed.columns.drop('dates')
        for col in fields:
            a = observed[col].to_numpy(float)
            b = expected[col].to_numpy(float)
            if col in COUNTS:
                np.testing.assert_array_equal(a,b,err_msg='AUDIT '+col)
            else:
                np.testing.assert_allclose(a,b,atol=2.e-9,rtol=0.,equal_nan=True,err_msg='AUDIT '+col)
        if export:
            output = str(Path(export).resolve()).replace("'","''")
            conn.execute(f"copy ({EXPORTED}) to '{output}' (format parquet,compression zstd,row_group_size 65536)")
            conn.execute("create view stored as select * from read_parquet('"+output+"')")
            n,bad = conn.sql("""select count(*), count(*) filter(where (status='OK')<>green or
                (status='ABSTAIN')<>(o_hat is null or c_hat is null)) from stored""").fetchone()
            require(n==panel.opening.size and bad==0,'EXPORT_STATUS')
    return dict(models=len(observed),metrics=len(fields),days=len(panel.days),
                decisions=panel.opening.size,green=int(observed.green.sum()),
                missing=int(observed.abstain.sum()),passed=True)


def comparison(base,method,stage):
    if method=='bridge':
        folder = base/'bridge'/stage
        panel = d24_bridge.load(base,stage)
        result = pd.read_parquet(folder/'scores.parquet')
        timing = pd.read_parquet(folder/'clock.parquet')
        require((panel.days.issue_o==panel.days.issue_c).all() and
                (panel.days.issue_o==timing.issued).all() and
                (stage=='fit26' or (timing.mature<timing.issued).all()), 'BRIDGE_ORIGIN')
    else:
        folder = base/'tables'/(method+'_'+stage)
        panel = d24_score.fetch(base,method,stage)
        result = d24_score.validate(base,method,stage)
    return panel,result,digest(folder/'issued.json')


def run(inputs,base,partial=False):
    audit = base/'audit'
    audit.mkdir(exist_ok=True,parents=True)
    check = raw_prices(inputs,base)
    save(audit/'raw.json',check,replace=True)
    stages = [*d24_score.EXPERIMENTS,*(('bridge',k) for k in d24_core.MODES)]
    status = {}
    for method,stage in stages:
        token = method+'_'+stage
        if partial and not ((base/'bridge'/stage if method=='bridge'
                             else base/'tables'/token)/'issued.json').exists():
            continue
        path = audit/(token+'.parquet')
        journal = audit/(token+'.json')
        panel,rank,source = comparison(base,method,stage)
        config = dict(input=source,program=digest(Path(__file__)))
        if journal.exists():
            file = read(journal)
            require(file['config']==config,'AUDIT_PROGRAM')
            verify_files(audit,file['files'])
            info = file['checks']
        else:
            info = reconcile(panel,rank,path)
            save(journal,dict(utc=now(),config=config,checks=info,files={path.name:digest(path)}))
        status[token] = info
        print(now(),token,info['decisions'],info['metrics'],'OK',flush=True)
    if not partial:
        require(len(status)==21,'AUDIT_MISSING')
        save(audit/'final.json',dict(utc=now(),raw=check,tests=status,
             receipts={k:digest(audit/(k+'.json')) for k in status}),replace=True)
    return status


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('base',type=Path)
    a.add_argument('--partial',action='store_true')
    run(**vars(a.parse_args()))
