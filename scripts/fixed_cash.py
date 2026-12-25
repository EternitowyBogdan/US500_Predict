"""Independent hypothetical accounts. The training algorithm never sees this module's results."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from us500.core import (schedule, require, read, save, digest, now, ONE, SEED)
from us500.reference import marks, passive
from us500.guardian import POLICY
from us500.economics import (CAPITAL, CASES, matrix, paths, simulate, audit,
                              weekly, equity_stats, ratio, longest)
from us500.metrics import direction, block_report
from scripts.fixed_data import PRIMARY, BOUNDARY, END
from scripts.fixed_experiment import (PANEL_MARKET, full_tape, hashes, checks, period_masks)
from scripts.fixed_metrics import clean


def canonical_signals(frame):
    """Deduplicate identical paths only if every scheduled signal is identical, including missing targets."""
    require(frame.columns.is_unique and np.isfinite(frame.values).all(),'EXPECTED_SIGNALS')
    codes=direction(frame.values).astype('int8')
    unique={}
    references={}
    for k,row in zip(frame.columns,codes.T,strict=True):
        references[k]=unique.setdefault(row.tobytes(),k)
    return references,pd.DataFrame(codes,index=frame.index,columns=frame.columns)[list(unique.values())]


def slice_stats(eq,idx):
    values=eq.reindex(idx)
    require(values.notna().all() and (values>0).all() and len(idx)>1,'UNAVAILABLE')
    rebased=CAPITAL*values.iloc[1:]/values.iloc[0]
    z=equity_stats(rebased,idx[0])
    z.update(opening=values.iloc[0],balance=values.iloc[-1],pnl=values.iloc[-1]-values.iloc[0])
    return z


def intervals(dates,base):
    rolling=pd.DatetimeIndex([base]).append(dates)
    result={}
    for period,mask in period_masks(dates).items():
        loc=np.flatnonzero(mask)
        require(len(loc)>0 and loc[-1]-loc[0]+1==len(loc),'YEAR')
        result[period]=rolling[loc[0]:loc[-1]+2]
    return result


def compare_exposure(eq,benchmark,risk):
    # The first 21 observations have no full history. Exclude them symmetrically.
    a=eq.pct_change(fill_method=None).reindex(risk.index)
    b=benchmark.pct_change(fill_method=None).reindex(risk.index)
    w=risk.rolling(21,min_periods=21).mean().shift(1)
    matched=w*b
    return pd.DataFrame({'strategy':a,'passive':b,'weight':w,'matched':matched})


def summarize(book,benchmark,terms,length):
    eq=pd.concat([pd.Series([CAPITAL],index=benchmark.index[:1]),book.equity])
    active=book.notional/book.opening*(book.minutes/length)
    compare=compare_exposure(eq,benchmark,active)
    out=[]
    for period,ix in terms.items():
        z=slice_stats(eq,ix)
        b=book.loc[ix[1:]]
        fill=b.loc[b.qty>0]
        net=fill.net
        adv=compare.loc[b.index].dropna()
        wins=net[net>0]
        losses=net[net<0]
        actual=(1.+adv.strategy).prod()-1.
        matched=(1.+adv.matched).prod()-1.
        ret=benchmark.loc[ix[-1]]/benchmark.loc[ix[0]]-1.
        costs=(b.gross_pln-b.net).sum()
        require(abs(net.sum()-z['pnl'])<1.e-6,'PNL_SUM')
        first=b.index[b.halted]
        gate=book.index[book.halted]
        out.append(dict(period=period,**z,reference=ret,edge=z['ret']-ret,
             active_period_n=len(adv),on_matched=actual,matched=matched,edge_matched=actual-matched,
             exposure=active.loc[b.index].mean(),exposure_peak=(b.notional/b.opening).max(),
             costs=costs,gross=b.gross_pln.sum(),commission=b.fee_pln.sum(),fx_cost=b.fx_pln.sum(),
             spread=b.spread_pln.sum(),slippage=b.slip_pln.sum(),trades=len(fill),halted=bool(len(first)),
             halt=str(gate[0].date()) if len(first) else None,blocked=int((b.status=='BLOCKED').sum()),
             stops=int(b.status.str.startswith('STOP').sum()),quote_breaks=int((b.status=='GAP').sum()),
             no_data=int((b.status=='NO_DATA').sum()),skips=int((b.qty==0).sum()),
             max_risk=(b.planned/b.opening).max(),excess=int(b.overshoot.sum()),
             win_rate=ratio(len(wins),len(fill)),expectancy=net.mean(),pf=ratio(wins.sum(),-losses.sum()),
             max_losses=longest(net<0),avg_win=wins.mean(),avg_loss=losses.mean(),
             net_ex_best3=net.sum()-wins.nlargest(3).sum(),
             worst_month=b.net.groupby(b.index.to_period('M')).sum().min()))
    return out


def worker_setup(dates,clock,all_scenarios,health,benchmark,terms,length):
    global CONTEXT
    CONTEXT=(dates,clock,all_scenarios,health,benchmark,terms,length)


def batch(job):
    path,case,bundle=job
    dates,clock,all_scenarios,health,benchmark,terms,length=CONTEXT
    rows=[]
    ledgers=[]
    for key,signal in bundle:
        book=simulate(dates,clock,signal,all_scenarios[case],CASES[case],key+'-'+case,healthy=health)
        require(book.index.equals(dates) and book.net.notna().all(),'UNRESOLVED_SIMULATION')
        records=summarize(book,benchmark,terms,length)
        rows.extend(dict(canonical=key,case=case,**row) for row in records)
        ledgers.append(book.assign(canonical=key))
    ledger=pd.concat(ledgers)
    ledger.to_parquet(path,compression='zstd')
    return rows


def path_for(lookup,key,case):
    return lookup[(case,key)]


def weekly_full(eq,benchmark):
    df=weekly(eq,benchmark)
    indexed=df.set_index('end')
    for n in (4,13,52):
        a=eq.reindex(indexed.index).to_numpy()
        b=benchmark.reindex(indexed.index).to_numpy()
        delta=np.full(len(df),np.nan)
        delta[n-1:]=100.*(a[n-1:]/eq.reindex(df.start).values[:len(df)-n+1]
                           -b[n-1:]/benchmark.reindex(df.start).values[:len(df)-n+1])
        df['edge_'+str(n)+'w']=delta
    return df


def calendar_roll(eq,benchmark):
    dates=eq.index
    past=dates-pd.Timedelta(days=7)
    a=eq.values/eq.reindex(past).values-1.
    b=benchmark.values/benchmark.reindex(past).values-1.
    return pd.DataFrame(dict(begin=past,end=dates,portfolio=a,reference=b,edge_pp=100.*(a-b)))


def audit_portfolio(name,ledger,dates,benchmark,base,out):
    d=ledger.copy()
    d['open_utc']=dates.open
    d['entry_utc']=d.open_utc+pd.to_timedelta(d.entry_min,unit='min')
    d['exit_bar_utc']=d.open_utc+pd.to_timedelta(d.exit_min,unit='min')
    filled=d.qty.gt(0)
    require((d.loc[filled,'exit_bar_utc']<dates.close.loc[filled]).all(),'OVERNIGHT')
    audit(d)
    d.to_parquet(out/('chosen_'+name+'.parquet'))
    if name!='base':
        return
    eq=pd.concat([pd.Series([CAPITAL],index=[base]),d.equity])
    blocks=weekly_full(eq,benchmark)
    blocks.to_parquet(out/'weekly.parquet',index=False)
    calendar_roll(eq,benchmark).iloc[1:].to_parquet(out/'rolling7.parquet',index=False)
    active=d.notional/d.opening*d.minutes/((dates.close-dates.open)//ONE)
    comp=compare_exposure(eq,benchmark,active)
    comp.to_parquet(out/'exposure.parquet')
    f=d.loc[filled]
    perf={}
    for period,ix in intervals(d.index,base).items():
        trade_ix=ix[1:]
        keep=f.index.intersection(trade_ix)
        if len(keep)>5:
            gain=f.loc[keep,'net'].values
            rep=block_report(gain,d.index.get_indexer(keep),B=10000)
            ret=dict(trades=len(keep),mean=gain.mean(),lo=rep['lo'][0],hi=rep['hi'][0])
        else:
            ret=dict(trades=len(keep))
        q=comp.loc[trade_ix].dropna()
        for key in ['passive','matched']:
            change=(q.strategy-q[key]).to_numpy()
            ci=block_report(change,d.index.get_indexer(q.index),B=10000)
            ret['against_'+key]=dict(n=len(q),daily=change.mean(),lo=ci['lo'][0],hi=ci['hi'][0])
        perf[period]=ret
    save(out/'evidence.json',clean(perf))


def run(inputs,root,jobs):
    lock=checks(root)
    out=root/'accounts'
    out.mkdir(exist_ok=False)
    for name in ['fx.csv','spy.csv','fx.json','spy.json']:
        require(digest(inputs/name)==lock['data'][name],'BENCH_HASH')
    require(read(inputs/'fx.json')['sha']==digest(inputs/'fx.csv') and
            read(inputs/'spy.json')['hash']==digest(inputs/'spy.csv'),'BENCH_PROVENANCE')
    m=lock['selections'][PRIMARY]
    s=schedule(BOUNDARY,END)
    base=schedule(BOUNDARY-pd.Timedelta(days=12),BOUNDARY-pd.Timedelta(days=1)).index[-1]
    dates=s.index
    ix=pd.DatetimeIndex([base]).append(dates)
    inputs_fx=inputs/'fx.csv'
    inputs_spy=inputs/'spy.csv'
    benchmark=passive(ix,inputs_fx,inputs_spy,CAPITAL)
    fix=marks(ix,inputs_fx)
    # Check individual gross returns against raw daily NAV and distributions.
    table=pd.read_csv(inputs_spy,index_col='date',parse_dates=['date']).loc[ix]
    reconstructed=(table.nav_usd+table.distribution_usd)/table.nav_usd.shift()*fix.fx/fix.fx.shift()
    np.testing.assert_allclose(benchmark.pct_change(fill_method=None).values[1:]+1.,reconstructed.values[1:],
                               atol=1e-10,rtol=0.)
    require((fix.loc[dates,'pre_fixing']<dates).all(),'PRE_FX')
    clock=fix.loc[dates,['fx','pre_fx']].values
    p=pd.read_parquet(root/'predictions'/('full.parquet'))
    require(p.index.equals(dates) and lock['economy']['capital_pln']==CAPITAL,'CALENDAR')
    chosen,signals=canonical_signals(p)
    raw=full_tape(root)
    market=matrix(raw,s)
    health=pd.read_csv(root/'blind/calendar.csv',index_col='date',parse_dates=['date']).loc[dates,'has_pre'].values
    length=(s.close-s.open)//ONE
    scenarios={case:{side:paths(market,s,side,CASES[case]) for side in (-1,1)}
               for case in PANEL_MARKET['cases']}
    terms=intervals(dates,base)
    save(out/'design.json',dict(utc=now(),source=digest(Path(__file__)),lock=digest(root/'frozen.json'),
            predictions=digest(root/'predictions/receipt.json'),case=lock['economy'],risk=dict(POLICY),
            calendar=len(dates),models=len(p.columns),unique=len(signals.columns),choice=m))
    fix.to_parquet(out/'fix.parquet')
    rebench={'SPY_NAV_TR':benchmark,'CASH':pd.Series(CAPITAL,index=ix)}
    pd.DataFrame(rebench).to_parquet(out/'reference.parquet')
    benchmarks=pd.DataFrame([dict(id=name,period=period,**slice_stats(eq,idx))
                             for name,eq in rebench.items() for period,idx in terms.items()])
    benchmarks.to_parquet(out/'benchmarks.parquet',index=False)
    jobspec=[]
    lookup={}
    span=32
    for case in scenarios:
        side=out/case
        side.mkdir()
        for i in range(0,len(signals.columns),span):
            path=side/('accounts_%04d.parquet'%(i//span))
            bundle=[(k,signals[k].values) for k in signals.columns[i:i+span]]
            jobspec.append((path,case,bundle))
            for k,signal in bundle:
                lookup[(case,k)]=path
    group=pd.DataFrame([dict(id=k,canonical=v,file=path_for(lookup,v,'base').name) for k,v in chosen.items()])
    group.to_parquet(out/'map.parquet',index=False)
    rows=[]
    with ProcessPoolExecutor(jobs,initializer=worker_setup,initargs=(dates,clock,scenarios,health,
                                                             benchmark,terms,length)) as pool:
        for i,chunk in enumerate(pool.map(batch,jobspec)):
            rows.extend(chunk)
            if i%20==0:
                print(now(),'account batches',i+1,len(jobspec),flush=True)
    performance=pd.DataFrame(rows)
    require(len(performance)==len(signals.columns)*len(terms)*len(scenarios),'PERFORMANCE_COUNT')
    performance.to_parquet(out/'performance.parquet',index=False)
    perf=performance.merge(group,on='canonical',how='inner')
    require(len(perf)==len(p.columns)*len(terms)*len(scenarios),'MODEL_COUNT')
    perf.to_parquet(out/'all.parquet',index=False)
    for case in scenarios:
        df=pd.read_parquet(path_for(lookup,chosen[m],case))
        ledger=df.loc[df.canonical==chosen[m]].copy()
        audit_portfolio(case,ledger,s,benchmark,base,out)
    controls=[]
    for i in range(PANEL_MARKET['nrandom']):
        seed=SEED+50+i
        side=np.random.default_rng(seed).choice([-1,1],size=len(dates))
        book=simulate(dates,clock,side,scenarios['base'],CASES['base'],'control'+str(i),healthy=health)
        controls.extend(dict(seed=seed,**r) for r in summarize(book,benchmark,terms,length))
    pd.DataFrame(controls).to_parquet(out/'random.parquet',index=False)
    save(out/'receipt.json',dict(utc=now(),scenarios=list(scenarios),files=hashes(out)))
    print('Accounts',len(signals.columns),'signal paths',len(group),'ids',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('run',type=Path)
    a.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    args=a.parse_args()
    run(args.inputs,args.run,args.jobs)
