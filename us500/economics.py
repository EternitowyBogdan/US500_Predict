"""Indicative fills on bid/ask M1 OHLC. Economic sensitivity, never broker orders."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from .core import ONE,SEED,ROOT,now,read,save,digest,require,devbars,schedule
from .guardian import Guardian,POLICY as C
from .reference import marks,passive
from .metrics import direction
from .walk import Sample

CAPITAL=C['capital_pln']
CASES={
  'quotes':dict(mult=1.,delay=1,slip=0.,fee=0.),
  'base':dict(mult=1.,delay=1,slip=C['slippage_points_per_side'],fee=C['commission_per_unit_per_side']),
  'stress':dict(mult=2.,delay=1,slip=2.*C['slippage_points_per_side'],fee=C['commission_per_unit_per_side']),
  'late':dict(mult=1.,delay=5,slip=C['slippage_points_per_side'],fee=C['commission_per_unit_per_side']),
  'instant':dict(mult=1.,delay=0,slip=C['slippage_points_per_side'],fee=C['commission_per_unit_per_side'])}
STANDARD=['UP','DOWN','MOM','MR','RANDOM','A1','A2','A3','A4','A5','A6','A6_GB','A7','F501','F502','F502P',
    'PD19','E11','S17','MEM_01_3_2','GPX_2_0001','C_16_magnitude_12','C_09_magnitude_0','N_first_0_3_top7']

def matrix(raw,s):
    # The last minute is the last fully scheduled interval. Extended hours never enter a price.
    dt=np.arange(390).astype('timedelta64[m]').astype('timedelta64[ns]').view('int64')
    grid=s.open.array.as_unit('ns').asi8[:,None]+dt[None,:]
    j=raw.index.get_indexer(pd.DatetimeIndex(grid.ravel(),tz='UTC')).reshape(grid.shape)
    j[grid>=s.close.array.as_unit('ns').asi8[:,None]]=-1
    return {f:np.where(j>=0,raw[f].to_numpy()[j],np.nan) for f in ('b_open','a_open','b_low','a_high')}

def paths(grid,s,side,case):
    mult=case['mult'];delay=case['delay']
    mid=(grid['b_open']+grid['a_open'])*.5
    width=grid['a_open']-grid['b_open']
    width_x=width*mult
    px_exit=mid-side*width_x*.5
    shock=(grid['b_low'] if side>0 else grid['a_high'])-side*(mult-1.)*width*.5
    count=((s.close-s.open)//ONE).to_numpy(int)
    leave=count-np.where(count<390,C['short_exit_buffer_minutes'],C['normal_exit_buffer_minutes'])
    stop=mid[:,delay]*(1.-side*C['stop_fraction'])
    # Stop level is a percentage of the displayed midpoint. Test individual liquidation side extremes.
    t=np.arange(390)[None,:]
    active=(t>=delay)&(t<leave[:,None])
    gap=active&~np.isfinite(mid)
    hit=active&((shock-stop[:,None])*side<=0.)
    event=(gap|hit|(t==leave[:,None])).argmax(axis=1)
    result=[]
    for i,exitidx in enumerate(event):
        entry=mid[i,delay]
        if not np.isfinite(entry):
            result.append(None);continue
        reason='TIME'
        if not np.isfinite(mid[i,exitidx]):
            # Loss of quotes forces liquidation on the next observed executable open. No guarantee about the gap.
            valid=np.flatnonzero(np.isfinite(mid[i,exitidx:]))
            if not len(valid):
                result.append(dict(state='UNRESOLVED',entry=entry,width=width_x[i,delay]))
                continue
            exitidx+=int(valid[0]);reason='GAP'
        exit_quote=px_exit[i,exitidx]
        if hit[i,exitidx] and reason!='GAP':
            # If price gaps through the stop, the displayed opening quote is worse.
            if side*(exit_quote-stop[i])<=0.:reason='STOP_GAP'
            else:reason='STOP';exit_quote=stop[i]
        entry_quote=entry+side*width_x[i,delay]*.5
        exit_mid=exit_quote+side*width_x[i,exitidx]*.5
        # The spread at an intra-minute trigger is a decomposition proxy. Total P&L uses the stop quote itself.
        paid=entry_quote+side*case['slip']
        received=exit_quote-side*case['slip']
        gross=side*(exit_mid-entry)
        cost_spread=(width_x[i,delay]+width_x[i,exitidx])*.5
        netpts=side*(received-paid)
        require(abs(netpts-(gross-cost_spread-2.*case['slip']))<1e-8,'COST_IDENTITY')
        move=side*(shock[i,delay:exitidx]-paid)
        adverse=max(-netpts,float(-np.nanmin(move)) if np.isfinite(move).any() else 0.,0.)
        result.append(dict(state=reason,entry=entry,width=width_x[i,delay],gross=gross,spread=cost_spread,
            netpts=netpts,side=side,paid=paid,received=received,stop=stop[i],entry_min=delay,
            exit_min=int(exitidx),adverse=adverse))
    return result

def simulate(dates,clock,signals,sc,case,book='main',log=True,healthy=None):
    g=Guardian()
    require(len(dates)==len(signals)==len(clock),'SCHEDULE_LENGTH')
    c=case
    rows=[]
    for i,date in enumerate(dates):
        g.begin(date)
        mark,known=clock[i]
        side=int(signals[i])
        before=g.equity
        r=dict(date=date,signal=side,equity=before,opening=before,status='ABSTAIN',qty=0.,
            planned=0.,notional=0.,net=0.,gross_pln=0.,spread_pln=0.,slip_pln=0.,fee_pln=0.,fx_pln=0.,
            pre_fx=known,fx=mark,minutes=0,overshoot=False,halted=g.locked,turnover_usd=0.)
        trade=f'{book}-{date.date()}'
        z=sc[side][i] if side else None
        if g.locked:r['status']='BLOCKED'
        elif not side:r['status']='ABSTAIN'
        elif z is None or (healthy is not None and not healthy[i]):r['status']='NO_DATA'
        else:
            size=g.size(z['entry'],z['width'],known,c['slip'],c['fee'])
            r['status']=size.state
            if size.state=='READY':
                g.opened(trade,size)
                r.update(trade=trade,qty=size.qty,planned=size.planned,notional=size.notional,status=z['state'])
                if z['state']=='UNRESOLVED':
                    g.settle(trade,np.nan,confirmed=False)
                    r.update(equity=np.nan,net=np.nan,halted=True)
                    rows.append(r);break
                unit=size.qty*C['usd_per_point']*mark
                fee=size.qty*2.*c['fee']*mark
                cash=unit*z['netpts']-fee
                conversion=abs(cash)*C['fx_cost_fraction']
                pnl=cash-conversion
                worst=unit*z['adverse']+fee
                g.adverse(worst)
                require(g.settle(trade,pnl),'SETTLEMENT')
                r.update(equity=g.equity,net=pnl,gross_pln=z['gross']*unit,spread_pln=z['spread']*unit,
                    slip_pln=2*c['slip']*unit,fee_pln=fee,fx_pln=conversion,halted=g.locked,
                    minutes=z['exit_min']-z['entry_min'],entry=z['paid'],exit=z['received'],
                    entry_min=z['entry_min'],exit_min=z['exit_min'],stop=z['stop'],adverse_pln=worst,
                    overshoot=-pnl>size.planned+1e-8,turnover_usd=(z['paid']+z['received'])*size.qty*C['usd_per_point'])
        rows.append(r)
    ledger=pd.DataFrame(rows).set_index('date')
    ledger['dd']=ledger.equity/ledger.equity.cummax().clip(lower=CAPITAL)-1.
    ledger['return']=ledger.net/ledger.opening
    if log and not ledger.net.isna().any():audit(ledger)
    return ledger

def audit(book):
    # Reconstruct each realized result independently from the two fills and costs.
    require(book.index.is_unique and book.index.is_monotonic_increasing,'DUPLICATE_DAY')
    filled=book[book.qty>0]
    if len(filled):
        require(filled.trade.is_unique and (filled.exit_min>=filled.entry_min).all(),'TRADE_KEYS')
        usd=(filled.exit-filled.entry)*filled.signal*filled.qty*C['usd_per_point']
        np.testing.assert_allclose(usd*filled.fx-filled.fee_pln-filled.fx_pln,filled.net,atol=1e-7)
        require((filled.notional<=filled.opening*C['notional_cap']+1e-7).all(),'LEVERAGE')
        require((filled.planned<=filled.opening*C['single_loss']+1e-7).all(),'SIZE')
    tot=book.gross_pln-book.spread_pln-book.fee_pln-book.slip_pln-book.fx_pln
    np.testing.assert_allclose(CAPITAL+tot.cumsum(),book.equity,atol=1.e-6,rtol=0.)
    require(not (book.halted.shift(fill_value=False)&(book.qty>0)).any(),'VETO')

def longest(mask):
    run=peak=0
    for v in mask:
        run=run+1 if v else 0
        peak=max(run,peak)
    return peak

def ratio(x,y):
    return float(x)/y if np.isfinite(y) and abs(y)>1.e-12 else np.nan

def equity_stats(equity,base):
    if equity.isna().any():return dict(status='UNAVAILABLE')
    curve=np.r_[CAPITAL,equity.to_numpy(float)]
    years=max(1,(equity.index[-1]-base).days)/365.2425
    rr=curve[1:]/curve[:-1]-1
    dd=curve/np.maximum.accumulate(curve)-1.
    mdd=-dd.min()
    peak=int(np.argmax(curve[:np.argmin(dd)+1]))
    recovered=np.flatnonzero(curve[np.argmin(dd):]>=curve[peak])
    wait=int(np.argmin(dd)+recovered[0]-peak) if len(recovered) else np.nan
    gross=curve[-1]/curve[0]-1.
    cagr=(1.+gross)**(1/years)-1.
    tail=np.mean(np.sort(rr)[:max(1,int(np.ceil(.05*len(rr))))])
    return dict(status='SCENARIO',start=str(base.date()),end=str(equity.index[-1].date()),sessions=len(rr),
        balance=curve[-1],ret=gross,cagr=cagr,maxdd=mdd,calmar=ratio(cagr,mdd),
        vol=np.std(rr,ddof=1)*np.sqrt(252.),sharpe=ratio(rr.mean(),rr.std(ddof=1))*np.sqrt(252.),
        sortino=ratio(rr.mean(),np.sqrt(np.mean(np.minimum(rr,0.)**2)))*np.sqrt(252.),
        es05=tail,worst=rr.min(),underwater=longest(dd<0),recovery_days=wait)

def describe(book,base,length):
    z=equity_stats(book.equity,base)
    if z['status']=='UNAVAILABLE':
        return dict(**z,unresolved=True)
    fills=book.loc[book.qty>0]
    net=fills.net;wins=net[net>0];loss=net[net<0]
    exposure=(book.notional/book.opening*(book.minutes/length)).mean()
    return dict(**z,trades=len(fills),pnl=book.net.sum(),gross=fills.gross_pln.sum(),
        gross_ret=fills.gross_pln.sum()/CAPITAL,costs=(book.gross_pln-book.net).sum(),spread=fills.spread_pln.sum(),
        slippage=fills.slip_pln.sum(),commission=fills.fee_pln.sum(),fx_cost=fills.fx_pln.sum(),
        pf=ratio(wins.sum(),-loss.sum()),expectancy=net.mean(),avg_win=wins.mean(),avg_loss=loss.mean(),
        win_rate=ratio(len(wins),len(net)),max_losses=longest(net<0),exposure=exposure,
        ret_per_exposure=ratio(z['ret'],exposure),max_plan=(book.planned/book.opening).max(),
        exposure_peak=(book.notional/book.opening).max(),turnover=(fills.turnover_usd*fills.fx).sum()/CAPITAL,
        no_data=int((book.status=='NO_DATA').sum()),unresolved=False,stops=int(book.status.str.startswith('STOP').sum()),
        quote_breaks=int((book.status=='GAP').sum()),excess=int(book.overshoot.sum()),halted=bool(book.halted.any()),
        days_blocked=int((book.status=='BLOCKED').sum()),max_plan_pln=book.planned.max())

def diagnostic(d,frame,mask):
    # Ex-post direction vs economic exposure on exactly the eligible target days, one USD/point.
    a=d.y.loc[mask]
    signed=direction(frame.loc[mask].to_numpy())
    gross=signed*(a.c-a.o).to_numpy()[:,None]
    spread=((a.ao-a.bo+a.ac-a.bc)/2).to_numpy()[:,None]
    rows=[]
    for mode,(factor,slip,fee) in {'side':(1.,0.,0.),'cost':(1.,.15,.10),'double':(2.,.30,.10)}.items():
        pnl=gross-factor*spread-2*(slip+fee)
        rows.append(pd.DataFrame(dict(id=frame.columns,case=mode,n=len(a),gross_pts=gross.sum(0),net_pts=pnl.sum(0),
            mean_pts=pnl.mean(0),positive=(pnl>0).mean(0),total_cost_pts=(gross-pnl).sum(0))))
    return pd.concat(rows,ignore_index=True)

def weekly(eq,spy):
    require(eq.index.equals(spy.index) and eq.index.is_unique,'COMPATIBLE_BENCH')
    s=schedule(eq.index[0]-pd.Timedelta(days=10),eq.index[-1]+pd.Timedelta(days=8))
    close=s.groupby(s.index.to_period('W-FRI')).tail(1)
    ends=close.loc[eq.index.min():eq.index.max()]
    rows=[]
    for start,end in zip(ends.index[:-1],ends.index[1:]):
        p=eq.get(end,np.nan)/eq.get(start,np.nan)-1
        b=spy.get(end,np.nan)/spy.get(start,np.nan)-1
        diff=100.*(p-b)
        rows.append(dict(start=start,end=end,start_utc=ends.at[start,'close'],end_utc=ends.at[end,'close'],
            portfolio=p,reference=b,edge_pp=diff,gap_pp=5.-diff,status=('TARGET_MET' if diff>=5.-1.e-10 else
            'TARGET_MISSED') if np.isfinite(diff) else 'UNAVAILABLE'))
    return pd.DataFrame(rows)

def run(raw,d,p,keys,fx,spy,out,final=False,nrandom=100):
    out.mkdir(exist_ok=False,parents=True)
    save(out/'design.json',dict(utc=now(),profile=digest(ROOT/'profiles/risk.json'),source=digest(Path(__file__)),
        fx=digest(fx),spy=digest(spy),models=keys,final=final,scenarios=CASES,nrandom=nrandom))
    mask=(d.ix>='2026') if final else ((d.ix>='2023')&(d.ix<'2026'))
    dates=d.ix[mask]
    a=d.ix[np.flatnonzero(mask)[0]-1]
    ix=pd.DatetimeIndex([a]).append(dates)
    require(a<dates[0] and p.index.equals(d.ix),'PORTFOLIO_START')
    s=schedule(dates[0],dates[-1])
    require(s.index.equals(dates) and len(dates)>5,'PORTFOLIO_CALENDAR')
    fx_marks=marks(ix,fx)
    fx_marks.to_csv(out/'fixings.csv')
    clock=fx_marks.loc[dates,['fx','pre_fx']].values
    bench=passive(ix,fx,spy,CAPITAL)
    spot=d.y.c.reindex(ix)*fx_marks.fx
    proxy=spot/spot.iloc[0]*CAPITAL
    curves={'SPY_NAV_TR':bench,'CASH':pd.Series(CAPITAL,index=ix),'US500_MID_GROSS':proxy}
    stats=[]
    for label,series in curves.items():
        stats.append(dict(id=label,case='passive',**equity_stats(series.iloc[1:],a)))
    diagnostic(d,p,mask&d.labels).to_parquet(out/'raw_direction.parquet',index=False)
    grid=matrix(raw,s)
    lengths=d.y.session_len.loc[dates]
    health=d.y.pre.loc[dates].notna().to_numpy()
    keys=list(dict.fromkeys(keys))
    for mode,params in CASES.items():
        itinerary={side:paths(grid,s,side,params) for side in (-1,1)}
        logs=[]
        for key in keys:
            signals=direction(p.loc[dates,key].values)
            book=simulate(dates,clock,signals,itinerary,params,key+'-'+mode,healthy=health)
            stats.append(dict(id=key,case=mode,**describe(book,a,lengths)))
            logs.append(book.assign(model=key,case=mode))
            if mode=='base':
                curve=pd.concat([pd.Series([CAPITAL],index=[a]),book.equity]).reindex(ix)
                curves[key]=curve
        ledger=pd.concat(logs)
        ledger['open_utc']=s.open.reindex(ledger.index).array
        ledger['entry_utc']=ledger.open_utc+pd.to_timedelta(ledger.entry_min,unit='min')
        ledger['exit_bar_utc']=ledger.open_utc+pd.to_timedelta(ledger.exit_min,unit='min')
        ledger.to_parquet(out/('trades_'+mode+'.parquet'))
        if mode=='base':
            random=[]
            for j in range(nrandom):
                rng=np.random.default_rng(SEED+50+j)
                r=simulate(dates,clock,rng.choice([-1,1],size=len(dates)),itinerary,params,'random'+str(j),healthy=health)
                random.append(dict(seed=SEED+50+j,**describe(r,a,lengths)))
            pd.DataFrame(random).to_csv(out/'random.csv',index=False)
    df=pd.DataFrame(stats)
    df.to_csv(out/'performance.csv',index=False)
    pd.DataFrame(curves,index=ix).to_csv(out/'equity.csv',index_label='date')
    ledger=pd.read_parquet(out/'trades_base.parquet')
    allweeks=pd.concat([weekly(curves[key],bench).assign(model=key) for key in keys])
    allweeks.to_csv(out/'weeks.csv',index=False)
    save(out/'receipt.json',dict(utc=now(),hashes={f.name:digest(f) for f in out.iterdir() if f.is_file()}))
    return df

if __name__=='__main__':
    import sys
    root,folder,alt,fx,spy,out=map(Path,sys.argv[1:7])
    d=Sample.development(folder)
    p=pd.read_parquet(alt/'OOF.parquet')
    board=pd.read_csv(alt/'leaderboard.csv',index_col=0)
    keys=list(dict.fromkeys([board.index[0]]+STANDARD+board.index[:8].tolist()))
    if (folder.parent/'transfer.json').exists():keys=read(folder.parent/'transfer.json')['risk']
    df=run(devbars(root),d,p,keys,fx,spy,out)
    print(df[df['case'].isin(['base','passive'])][['id','status','balance','ret','trades','maxdd','costs','halted','quote_breaks']].round(4).to_string(index=False))

