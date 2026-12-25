"""Portable DuckDB evaluation database. Reconcile all years, directions and daily totals in SQL."""
import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from us500.core import (now, digest, read, save, require)
from us500.lock import verify_files
from scripts.fixed_experiment import (LABELS, HORIZONS, MODES, BOUNDARY, END, PERIODS, checks)

# The database is a self-contained snapshot. No file-linked views.
def insert(db,table,frame,new):
    db.register('current_chunk',frame)
    prefix='create table '+table+' as ' if new else 'insert into '+table+' by name '
    db.execute(prefix+'select * from current_chunk')
    db.unregister('current_chunk')


def recount(db):
    db.execute("""create view daily as
        select p.panel, p.id, p.session_date, p.score,
            case when p.score>=0.5 then 1 else -1 end as forecast,
            a.actual, a.complete,
            case when a.actual is null then null
            when (p.score>=0.5 and a.actual=1) or (p.score<0.5 and a.actual=-1) then 1 else 0 end as correct
        from predictions p join outcomes a using (panel,session_date)""")
    db.execute("""create view counted as
        select panel, id, coalesce(cast(year(session_date) as varchar),'both') as period,
          count(*) as scheduled, count(actual) as n, sum(correct) as hits,
          avg(correct) as acc, avg(correct) filter(where complete) as rate_complete
        from daily group by grouping sets ((panel,id),(panel,id,year(session_date)))""")
    ans=db.execute("""select count(*) as keys, countif(c.n is null or s.n is null or c.hits<>s.hits or
          c.n<>s.n or c.scheduled<>s.scheduled or abs(c.acc-s.acc)>0.00000000001
          or abs(c.rate_complete-s.rate_complete)>0.00000000001) as errors
          from counted c full outer join ranking s using(panel,id,period)""").fetchone()
    require(ans[1]==0,'SQL_RECOUNT')
    return int(ans[0])


def write(root,dbpath):
    require(not dbpath.exists(),'NEW_DATABASE_REQUIRED')
    meta=checks(root)
    scores=root/'scores'
    books=root/'accounts'
    for k in (scores,books):
        verify_files(k,read(k/'receipt.json')['files'])
    actual=pd.read_parquet(root/'independent.parquet')
    calendar=pd.read_parquet(scores/'daily.parquet')
    require(actual.index.equals(calendar.index) and actual.index.min()>=BOUNDARY and
            actual.index.max()<=END,'DATES')
    data=calendar[['open_utc','close_utc','cutoff_utc','issue_utc','expected','observed',
                   'early_close','complete','eligible']].copy()
    dbpath.parent.mkdir(exist_ok=True,parents=True)
    with duckdb.connect(str(dbpath),config={'threads':2,'memory_limit':'2GB'}) as db:
        db.execute("set TimeZone='UTC'")
        insert(db,'sessions',data.rename_axis('session_date').reset_index(),True)
        total=0
        for j,k in enumerate(LABELS):
            print(now(),'database',k,flush=True)
            task=k if k in HORIZONS else 'oc'
            vals=pd.DataFrame(dict(panel=k,session_date=actual.index,actual=actual[task].to_numpy(),
                                   complete=calendar.complete.to_numpy()))
            insert(db,'outcomes',vals,j==0)
            rows=pd.read_parquet(scores/(k+'.parquet'))
            rows['panel']=k
            insert(db,'ranking',rows,j==0)
            p=pd.read_parquet(root/'predictions'/(k+'.parquet'))
            require(p.index.equals(actual.index) and p.columns.is_unique and np.isfinite(p.values).all(),'FRAME')
            inserts=pd.DataFrame(dict(panel=k,id=np.repeat(p.columns.to_numpy(),len(p)),
                                  session_date=np.tile(p.index.values,len(p.columns)),score=p.to_numpy().T.ravel()))
            insert(db,'predictions',inserts,j==0)
            total+=p.size
            del inserts
            specs=pd.read_parquet(scores/('specs_'+(k if k in MODES else 'full')+'.parquet')).reset_index()
            specs['panel']=k
            specs['preselected']=specs.id==meta['selections'][k]
            insert(db,'catalogue',specs,j==0)
            if k in MODES:
                filters=pd.read_parquet(scores/(k+'_filters.parquet'))
                filters['panel']=k
                insert(db,'day_filters',filters,j==0)
        for table,path in [('accounts',books/'all.parquet'),('weeks',books/'weekly.parquet'),
            ('benchmarks',books/'benchmarks.parquet'),('random_comparison',books/'random.parquet'),
            ('chosen_ledger',books/'chosen_base.parquet'),('stress_ledger',books/'chosen_stress.parquet'),
            ('level_forecasts',scores/'levels.parquet'),('level_metrics',scores/'level_stats.parquet'),
            ('other_horizons',scores/'horizons.parquet'),('monthly',scores/'months.parquet')]:
            frame=pd.read_parquet(path)
            if isinstance(frame.index,pd.DatetimeIndex):
                frame=frame.rename_axis('session_date').reset_index()
            insert(db,table,frame,True)
        verified=recount(db)
        require(verified==len(LABELS)*len(PERIODS)*meta['protocol']['models_per_panel'],'RESULT_COUNT')
        n:int=db.execute("select count(*) from daily").fetchone()[0]
        require(n==total,'SQL_COVERAGE')
        db.execute("""create view primary_test as
            select r.period,r.id,r.selected,r.rank,r.hits,r.n,r.acc,r.delta_up,r.delta_a5,
              r.lo,r.hi,r.p_adjusted,a.ret,a.maxdd,a.reference,a.costs,a.trades,a.halted
            from ranking r join accounts a using(id,period)
            where r.panel='full' and a."case"='base'""")
        db.execute('checkpoint')
    with duckdb.connect(str(dbpath),read_only=True) as db:
        count=db.execute('select count(*) from primary_test where selected').fetchone()[0]
        require(count==3,'PRIMARY_PERIODS')
    save(dbpath.with_suffix('.json'),dict(utc=now(),source=digest(Path(__file__)),rows=int(total),
        summaries=verified,differences=0,lock=digest(root/'frozen.json'),sha256=digest(dbpath)))
    print('SQL_MATCH',total,verified,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('run',type=Path)
    a.add_argument('db',type=Path)
    args=a.parse_args()
    write(args.run,args.db)
