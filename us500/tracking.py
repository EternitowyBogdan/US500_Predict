"""Secondary coverage disclosures. No ranking or training decisions are made from these tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import PLAN,ONE,now,digest,require,save,read,schedule
from .metrics import hit,direction,stats
from .summary import phase
from .portable import roots
from .walk import Sample

def seven_days(eq,key):
    """Return on exactly 168h. When the start is not a recorded regular close, return NA."""
    eq=eq.copy()
    eq.index=pd.DatetimeIndex(pd.to_datetime(eq.index))
    require(eq.index.is_unique and eq.index.is_monotonic_increasing,'EQUITY_INDEX')
    s=schedule(eq.index[0],eq.index[-1])
    require(eq.index.isin(s.index).all(),'EQUITY_CLOCK')
    cols=[key,'SPY_NAV_TR']
    x=eq[cols].set_axis(pd.DatetimeIndex(s.close.loc[eq.index],name='end_utc'))
    old=x.reindex(x.index-pd.Timedelta(hours=168)).set_axis(x.index)
    ret=(x/old-1).where((old>0)&(x>0))
    val=ret.rename(columns={key:'portfolio','SPY_NAV_TR':'reference'}).reset_index()
    val['start_utc']=val.end_utc-pd.Timedelta(hours=168)
    val['date']=eq.index
    val['edge_pp']=100*(val.portfolio-val.reference)
    val['status']=np.where(np.isfinite(val.edge_pp),'OK','UNAVAILABLE')
    return val

def series_for_history(d,p,reg,key):
    """Replay the chosen direction during warm-up where 35 prior labels exist.
    Abstentions count as misses, including the cold start. In-sample dates remain labelled.
    """
    base,cal=roots(reg,key)
    require(not cal or cal['algo']=='magnitude','SIGN_CHANGING_CALIBRATOR')
    z=d.y[['ord','eligible','issue','end_ts','y']].copy()
    phases=np.select([d.ix<'2023',d.ix<'2026'],['warmup','development'],default='test')
    z['phase']=phases
    fields={key:base,'UP':'UP','HIST':'HIST','A5':'A5'}
    for label,method in fields.items():
        pr=d.simulate(reg[method],start=PLAN['first_day'])
        if method=='UP':pr=np.ones(len(pr))
        official=p[label].values
        usable=np.isfinite(official)
        np.testing.assert_equal(direction(official[usable]),direction(pr[usable]))
        z[label]=direction(pr)
        z[label+'_hit']=hit(d.sign,pr)
    return z

def overview(z,key):
    rows=[]
    for group,mask in [(str(year),z.index.year==year) for year in sorted(z.index.year.unique())]+[
         ('ALL_AVAILABLE',np.ones(len(z),bool)),('2023_PLUS',z.index>='2023'),
         ('DEV',z.phase=='development'),('TEST',z.phase=='test')]:
        u=z.loc[mask]
        if u.empty:continue
        start=PLAN['first_day'] if group=='ALL_AVAILABLE' else f'{u.index[0].year}-01-01'
        dates=schedule(start,min(PLAN['last_day'],f'{u.index[-1].year}-12-31'))
        valid=u.loc[u.eligible]
        for name in [key,'UP','HIST','A5']:
            correct=int(valid[name+'_hit'].sum());issued=int(valid[name].ne(0).sum())
            rows.append(dict(period=group,id=name,first=u.index[0],last=u.index[-1],scheduled=len(dates),
                in_source=len(u),eligible=len(valid),issued=issued,hits=correct,
                total=correct/len(valid) if len(valid) else None,
                full_calendar=correct/len(u),if_all_missing_wrong=correct/len(dates),
                conditional=correct/issued if issued else None))
    return pd.DataFrame(rows)

def join_control(z,other,key):
    alt=other.loc[other.eligible].copy()
    df=z.loc[z.eligible].join(alt[['y',key]].add_suffix('_other'),how='inner')
    rows=[]
    for k,g in df.groupby('phase'):
        label=g.y==g.y_other
        a=g[key];b=g[key+'_other']
        rows.append(dict(phase=k,common=len(g),same_label=label.mean(),same_direction=(a==b).mean(),
            anchor_correct=((a==g.y)&a.ne(0)).sum(),control_correct=((b==g.y_other)&b.ne(0)).sum(),
            anchor_on_control=((a==g.y_other)&a.ne(0)).sum(),control_on_anchor=((b==g.y)&b.ne(0)).sum()))
    return pd.DataFrame(rows)

def make(lab,final):
    d,p,board,_=phase(lab,final)
    reg=read(lab/'research/development/specs.json')
    key=read(lab/'locked/choices.json')['primary']
    out=lab/'report'/('history' if final else 'history_development')
    out.mkdir(exist_ok=False,parents=True)
    z=series_for_history(d,p,reg,key)
    z.to_parquet(out/'historical.parquet')
    overview(z,key).to_csv(out/'calendar.csv',index=False)
    for name in ['development']+(['test'] if final else []):
        path=lab/'risk' if name=='development' else lab/'test/risk'
        eq=pd.read_csv(path/'equity.csv',index_col='date')
        seven_days(eq,key).to_csv(out/('rolling_'+name+'.csv'),index=False)
    ext=lab/'replication'
    if final and (ext/'receipt.json').exists():
        obj=Sample(pd.read_parquet(ext/'features.parquet'),pd.read_parquet(ext/'labels.parquet'),
            pd.read_parquet(ext/'terminal.parquet').terminal.to_numpy(float))
        p2=pd.read_parquet(ext/'forecasts.parquet')
        reg2={**reg,**read(ext/'design.json')['adapted']}
        y=series_for_history(obj,p2,reg2,key)
        y.to_parquet(out/'external.parquet')
        overview(y,key).to_csv(out/'external_calendar.csv',index=False)
        join_control(z,y,key).to_csv(out/'same_dates.csv',index=False)
    save(out/'receipt.json',dict(utc=now(),key=key,
       description='Exploratory whole-history direction including warm-up. No joining of price series.',
       hashes={f.name:digest(f) for f in out.iterdir() if f.is_file()}))
if __name__=='__main__':
    import sys
    make(Path(sys.argv[1]),'--test' in sys.argv)
