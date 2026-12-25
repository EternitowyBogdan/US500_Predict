"""Post-selection execution audit. Rebuild first touch from ordered ticks, with sizes fixed.

No signal generation, model choice, risk overrides, or broker connections. A stop
order would not in general be filled at its level. Report the first observed
liquidation quote after the threshold breach as a price sensitivity, including
the assumed slippage. A quote is not proof of available size or a fill.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from us500.core import ROOT,read,save,require,schedule,digest,now
from us500.lock import verify

def first_touch(ms,bid,ask,start_ms,duration,side,delay,buffer,stop_fraction):
    """Return entry, idealized exit, first observable exit, reason and minutes."""
    require(side in (-1,1) and 0<=delay<duration-buffer,'TIMING_OR_SIDE')
    require(len(ms)==len(bid)==len(ask),'INCONSISTENT_TICKS')
    m=(ms-start_ms)//60000
    left=np.searchsorted(m,delay)
    right=np.searchsorted(m,duration)
    require(left<right and m[left]==delay,'MISSING_EXPECTED_FILL')
    m=m[left:right]
    entry=(ask if side>0 else bid)[left]
    mid=(bid[left]+ask[left])/2.
    stop=mid*(1-side*stop_fraction)
    exit_quote=(bid if side>0 else ask)[left:right]
    due=duration-buffer
    first=np.flatnonzero(np.diff(m)>1)
    if len(first) and m[first[0]]<due:
        k=int(first[0]+1)
        reason='GAP'
    else:
        k=int(np.searchsorted(m,due))
        reason='TIME'
    # Test every tick while the position was open, before a gap or scheduled exit.
    crossed=np.flatnonzero((exit_quote[:k]-stop)*side<=0.)
    if len(crossed):
        k=int(crossed[0])
        reason='STOP_GAP' if k==0 or m[k]!=m[k-1] else 'STOP'
    require(k<len(m),'NO_EXIT_AVAILABLE')
    ideal=stop if reason=='STOP' else exit_quote[k]
    return entry,ideal,exit_quote[k],reason,int(m[k]),float(stop)

def pnl(entry,exit_quote,side,qty,fx,c):
    point=c['usd_per_point']
    movement=side*(exit_quote-entry)-2*c['slippage_points_per_side']
    net=(point*movement-2*c['commission_per_unit_per_side'])*qty*fx
    return net-abs(net)*c['fx_cost_fraction']

def check(lab,source,dest):
    plan=verify(lab)
    key=plan['champions']['primary']
    config=read(ROOT/'profiles/risk.json')
    docs=read(lab/'data/audit.json')['inputs']
    require(not dest.exists(),'OUTPUT_EXISTS')
    trades=[]
    for phase,path in [('development',lab/'risk'),('test',lab/'test/risk')]:
        require(read(path/'receipt.json')['hashes']['trades_base.parquet']==digest(path/'trades_base.parquet'),'LEDGER_MODIFIED')
        a=pd.read_parquet(path/'trades_base.parquet')
        trades.append(a.loc[a.qty.gt(0)].assign(phase=phase))
    table=pd.concat(trades)
    groups=table.groupby(table.index.strftime('%Y-%m'))
    records=[]
    for month,book in groups:
        files=[]
        for name,h in sorted(docs[month]['inputs'].items()):
            f=source/name
            require(f.parent==source and digest(f)==h,'SOURCE')
            x=pd.read_parquet(f,columns=['timestamp','bid_price','ask_price'])
            files.append(x)
        x=pd.concat(files,ignore_index=True)
        ts=pd.DatetimeIndex(pd.to_datetime(x.timestamp,utc=True)).as_unit('ns')
        require(ts.is_monotonic_increasing,'ORDER')
        ms=ts.asi8//1000000
        bids,asks=x.bid_price.to_numpy(),x.ask_price.to_numpy()
        s=schedule(book.index.min(),book.index.max())
        for (day,direction),block in book.groupby([book.index,'signal']):
            duration=int((s.loc[day,'close']-s.loc[day,'open']).total_seconds()//60)
            t=s.loc[day,'open'].value//1000000
            lo,hi=np.searchsorted(ms,[t,t+duration*60000])
            buffer=config['normal_exit_buffer_minutes' if duration==390 else 'short_exit_buffer_minutes']
            delay=read(lab/'risk/design.json')['scenarios']['base']['delay']
            values=first_touch(ms[lo:hi],bids[lo:hi],asks[lo:hi],t,duration,direction,delay,buffer,config['stop_fraction'])
            entry,ideal,quote,status,minute,stop=values
            require(block.entry_min.eq(delay).all() and block.exit_min.eq(minute).all(),'EXIT_CLOCK')
            require(block.status.eq(status).all(),'EXIT_KIND')
            side=direction
            k=block.qty.to_numpy()
            rate=block.fx.to_numpy()
            xnet=pnl(entry,ideal,side,k,rate,config)
            tnet=pnl(entry,quote,side,k,rate,config)
            slip=config['slippage_points_per_side']
            for field,value in [('net',xnet),('entry',entry+side*slip),('exit',ideal-side*slip),('stop',stop)]:
                np.testing.assert_allclose(block[field],value,rtol=0,atol=2.e-8)
            require((tnet<=xnet+1.e-8).all(),'BETTER_THAN_STOP')
            records.append(pd.DataFrame(dict(phase=block.phase,model=block.model,status=status,
                slippage_at_breach=(ideal-quote)*side,baseline=xnet,quoted=tnet,delta=tnet-xnet),index=block.index))
    detail=pd.concat(records).sort_index()
    require(len(detail)==len(table),'LESS_THAN_ALL_FILLS')
    detail['worse']=detail.delta< -1.e-8
    summary=detail.groupby(['phase','model']).agg(fills=('delta','size'),changed=('worse','sum'),
        baseline=('baseline','sum'),first_quote=('quoted','sum'),delta=('delta','sum'),
        worst_delta=('delta','min'),max_gap_points=('slippage_at_breach','max')).reset_index()
    dest.mkdir(parents=True,exist_ok=False)
    detail.to_parquet(dest/'sensitivity.parquet')
    summary.to_csv(dest/'sensitivity.csv',index=False)
    save(dest/'receipt.json',dict(utc=now(),script=digest(Path(__file__)),rows=len(detail),purpose='fixed-size sensitivity',
        mismatches=0,source=digest(lab/'data/audit.json'),hashes={f.name:digest(f) for f in dest.iterdir()}))
    print(len(detail),'matched fills')
    print(summary[summary.model==key].round(4).to_string(index=False))

if __name__=='__main__':check(*map(Path,sys.argv[1:4]))
