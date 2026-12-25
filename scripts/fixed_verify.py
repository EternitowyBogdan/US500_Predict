"""Independent revaluation of saved hypothetical fills, passive fund units and closing balances."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from us500.core import (now, digest, read, save, require, read_bars, schedule, ROOT)
from us500.lock import verify_files
from scripts.fixed_data import BOUNDARY, END


def spy_units(dates,initial,nav,fx):
    """Reinvest each distribution by directly increasing the number of fund units."""
    units=initial/fx.asof(dates[0])/nav.at[dates[0],'nav_usd']
    values=[]
    for i,day in enumerate(dates):
        price=nav.at[day,'nav_usd']
        if i:
            units+=units*nav.at[day,'distribution_usd']/price
        values.append(units*price*fx.asof(day))
    return np.asarray(values)


def verify_costs(frame,bars,sessions,marks,rules,mult):
    require(frame.index.equals(sessions.index.take(np.tile(np.arange(len(sessions)),frame.canonical.nunique()))),
            'ACCOUNT_ORDER')
    n=len(sessions)
    equity=frame.equity.to_numpy().reshape(-1,n)
    start=frame.opening.to_numpy().reshape(-1,n)
    names=frame.canonical.to_numpy().reshape(-1,n)
    require((names==names[:,:1]).all() and len(set(names[:,0]))==len(names),'ACCOUNT_BLOCK')
    require(np.all(start[:,0]==rules['capital_pln']) and (start[:,1:]==equity[:,:-1]).all(),'RESET')
    f=frame.loc[frame.qty>0.]
    require(not f.trade.duplicated().any() and np.isin(f.signal,[-1,1]).all(),'DUPLICATE_FILL')
    require(not frame.loc[frame.qty.eq(0),'net'].ne(0.).any(),'PHANTOM_FILL')
    at=sessions.open.reindex(f.index)
    stamps=at+pd.to_timedelta(f.entry_min,unit='min')
    times=at+pd.to_timedelta(f.exit_min,unit='min')
    require((times>=stamps).all() and (times<sessions.close.reindex(f.index)).all(),'TIME')
    require(stamps.isin(bars.index).all() and times.isin(bars.index).all(),'MISSING_QUOTE')
    a=bars.reindex(stamps)
    b=bars.reindex(times)
    side=f.signal.to_numpy()
    slip=rules['slippage_points_per_side']*mult
    extra_in=(a.a_open-a.b_open).to_numpy()*.5*(mult-1.)
    extra_out=(b.a_open-b.b_open).to_numpy()*.5*(mult-1.)
    entry=np.where(side>0,a.a_open,a.b_open)+side*(extra_in+slip)
    leave=np.where(side>0,b.b_open,b.a_open)-side*extra_out
    stop=(a.a_open+a.b_open).to_numpy()*.5*(1.-side*rules['stop_fraction'])
    exit_price=np.where(f.status.eq('STOP'),stop,leave)-side*slip
    np.testing.assert_allclose(f.entry,entry,atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(f.exit,exit_price,atol=1.e-7,rtol=0.)
    require((f.planned<=f.opening*rules['single_loss']+1.e-7).all(),'EXCESS_RISK')
    usd=(exit_price-entry)*side*rules['usd_per_point']-2*rules['commission_per_unit_per_side']
    net=usd*f.qty.values*marks.asof(f.index).values
    net-=abs(net)*rules['fx_cost_fraction']
    np.testing.assert_allclose(f.net,net,atol=1.e-6,rtol=0.)
    pnl=np.zeros(len(frame))
    pnl[frame.qty.gt(0).to_numpy()]=net
    trace=rules['capital_pln']+np.cumsum(pnl.reshape(-1,n),axis=1)
    np.testing.assert_allclose(trace,equity,atol=1.e-5,rtol=0.)
    return dict(accounts=len(names),rows=len(frame),positions=len(f),
                max_pln=float(np.max(abs(trace-equity))))


def run(inputs,root,out):
    base=root/'accounts'
    verify_files(base,read(base/'receipt.json')['files'])
    policy=read(ROOT/'profiles/risk.json')
    frozen=read(root/'frozen.json')
    for key in ['fx.csv','spy.csv']:
        require(digest(inputs/key)==frozen['data'][key],'BENCH_HASH')
    require(digest(root/'blind/M1.parquet')==read(root/'intake.json')['hashes']['blind/M1.parquet'],
            'SOURCE_HASH')
    require(policy==read(base/'design.json')['risk'],'POLICY_HASH')
    spy=pd.read_csv(inputs/'spy.csv',index_col='date',parse_dates=['date'])
    fx=pd.read_csv(inputs/'fx.csv',index_col='date',parse_dates=['date']).USDPLN
    bench=pd.read_parquet(base/'reference.parquet')
    s=schedule(BOUNDARY,END)
    require(s.index.equals(bench.index[1:]),'EXCHANGE_TIME')
    reference=spy_units(bench.index,policy['capital_pln'],spy,fx)
    np.testing.assert_allclose(bench.SPY_NAV_TR,reference,atol=1.e-6,rtol=0.)
    true=read_bars(root/'blind/M1.parquet')
    info={}
    for mode,mult in [('base',1.),('stress',2.)]:
        stats=[]
        for path in sorted((base/mode).glob('accounts_*.parquet')):
            stats.append(verify_costs(pd.read_parquet(path),true,s,fx,policy,mult))
        result=pd.DataFrame(stats)
        require(len(result) and result.accounts.sum()==read(base/'design.json')['unique'],'LEDGER_COUNT')
        info[mode]=dict(accounts=int(result.accounts.sum()),positions=int(result.positions.sum()),
                        rows=int(result.rows.sum()),max_pln=float(result.max_pln.max()))
        print(mode,info[mode],flush=True)
    save(out,dict(utc=now(),source=digest(Path(__file__)),ledger=digest(base/'receipt.json'),
                  checks=info,reference_rows=len(bench),max_reference_error_pln=float(
                  np.max(abs(bench.SPY_NAV_TR.values-reference))),status='MATCH'))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('run',type=Path)
    a.add_argument('receipt',type=Path)
    args=a.parse_args()
    run(args.inputs,args.run,args.receipt)
