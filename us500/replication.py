"""Standalone directional replication on one OHLC series. No synthetic spread or economic test."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .core import START,STOP,SEAL,PLAN,OHLC,ONE,now,digest,require,save,read,schedule,grid,code_hashes
from .legacy import rth_readouts,night_readouts,catalogue
from .walk import Sample
from .feature import snapshots,safe
from .metrics import hit,stats,first_level
from .checks import success,all_recount
from .specs import columns,FIX,CORE
from .board import legacy
from .pools import calibrate
from .portable import replay
from .evaluate import init,worker

def series(files,seconds=60):
    x=pd.concat([pd.read_parquet(f,columns=['time',*OHLC]) for f in files],ignore_index=True)
    x.index=pd.DatetimeIndex(pd.to_datetime(x.pop('time'),unit='s',utc=True),name='ts').as_unit('ns')
    x=x.loc[(x.index>=START)&(x.index<STOP)]
    require(x.index.is_unique and x.index.is_monotonic_increasing and
            x.index.equals(x.index.floor(f'{seconds}s')),'ALTERNATIVE_TIME')
    require(np.isfinite(x.values).all() and (x.low>0).all() and x.open.between(x.low,x.high).all()
        and x.close.between(x.low,x.high).all(),'ALTERNATIVE_OHLC')
    return x

def complete_extra(m,z,date):
    """Only exactly twelve 5s intervals. Price overlap must match on the same contract."""
    require(z.index.is_unique and z.index.equals(z.index.floor('5s')),'BAD_5S')
    grouped=z.groupby(z.index.floor('min'))
    q=grouped.agg(dict(open='first',high='max',low='min',close='last'))
    common=m.index.intersection(q.index)
    require(len(common)>=250,'MINUTE_OVERLAP')
    np.testing.assert_allclose(q.loc[common].values,m.loc[common,list(OHLC)].values,rtol=0.,atol=1.e-7)
    a=q.loc[(grouped.size()==12)&(q.index.strftime('%Y-%m-%d')==date)]
    extra=a.loc[~a.index.isin(m.index)]
    result=pd.concat([m,extra]).sort_index()
    return result,dict(date=date,common=len(common),added=len(extra),complete_only=True,
                      source='5S, same instrument and provider',unmatched_ohlc=0)

def intake(folder,metadata,aux,dest):
    files=sorted(folder.glob('OANDA_SPX500USD_US-SPX-500_1_*.parquet'))
    require(len(files)==84 and aux.name.endswith('OANDA_SPX500USD_US-SPX-500_5S_2026-11-30_to_2026-12-06.parquet'),'SOURCE')
    expected={Path(x['path']).name:x['lfs']['oid'] for x in read(metadata) if x['path'].endswith('.parquet')}
    hashes={p.name:digest(p) for p in files}
    require(all(expected[k]==v for k,v in hashes.items()),'OANDA_INTEGRITY')
    dest.mkdir(exist_ok=False,parents=True)
    d=series(files)
    d,a=complete_extra(d,series([aux],5),'2026-11-30')
    hashes[aux.name]=digest(aux)
    parts={}
    for key,start,end in [('dev',START,SEAL),('test',SEAL,STOP)]:
        data=d.loc[(d.index>=start)&(d.index<end)]
        file=dest/(key+'.parquet')
        data.to_parquet(file)
        cal=schedule(start,end-ONE)
        ix=grid(cal)
        eligible=cal.open.isin(data.index)&(cal.close-ONE).isin(data.index)
        parts[key]=dict(hash=digest(file),first=data.index[0],last=data.index[-1],n=len(data),sessions=len(cal),
            eligible=int(eligible.sum()),missing_rth=len(ix.difference(data.index)),
            missing_endpoints=cal.index[~eligible].strftime('%Y-%m-%d').tolist())
    save(dest/'source.json',dict(utc=now(),source='OANDA SPX500USD US SPX 500 CFD · single OHLC series, side unspecified',
        url='https://huggingface.co/datasets/bunqi/OANDA_SPX500USD_US-SPX-500/tree/858ce41bd2a2111d44cccc12f6cb0763bc2d80a4',
        inputs=hashes,additional=a,parts=parts))
    print(parts,a)

def five_prices(prices,s):
    ix=grid(s)
    f=prices.reindex(ix)
    groups=ix[4::5]+ONE
    group=f.groupby(groups.repeat(5),sort=True)
    m=group.agg(dict(open='first',high='max',low='min',close='last'))
    m.loc[group.close.count()!=5,:]=np.nan
    m['day']=s.close.searchsorted(m.index)
    m['last']=m.index.isin(s.close)
    m['slot']=m.groupby('day').cumcount()+1
    m['left']=m.groupby('day').cumcount(ascending=False)
    return m

def targets(d,s):
    z=s.copy()
    z.columns=['open_ts','end_ts']
    z['ord']=np.arange(len(s))
    z['issue']=s.open-pd.Timedelta(milliseconds=1)
    z['cutoff']=s.open-ONE
    z['o']=d.open.reindex(s.open).values
    z['c']=d.close.reindex(s.close-ONE).values
    z['y']=np.sign((z.c-z.o).round(6))
    z['bps']=1e4*np.log(z.c/z.o)
    z['eligible']=z.y.notna()
    return z

def context(d,s,y):
    # The eight actual US500 price-only features needed by F502/P.
    f=d.reindex(grid(s))
    by=s.index.repeat(((s.close-s.open)//ONE).values)
    r=1e4*np.log(f.close/f.close.shift())
    first=f.index.isin(s.open)
    r.loc[first]=1e4*np.log(f.close[first]/f.open[first])
    rv=(r.pow(2).groupby(by).sum(min_count=1)**.5).shift(1)
    snap=snapshots(d,s.open-ONE,61,['open','close'])
    cc=snap['close'];ref=cc[:,-1]
    hr=np.diff(np.log(cc),axis=1)*1e4
    price=1e4*np.log(ref/snap['open'][:,-60])
    valid=np.isfinite(cc[:,-60:]).sum(1)>=45
    v=np.sqrt(np.nansum(hr**2,axis=1))
    u=pd.DataFrame(index=s.index)
    u['pre_gap']=1e4*np.log(ref/y.c.shift(1))
    u['pre_gapscale']=safe(u.pre_gap,rv)
    u['mom_z60']=np.where(valid,safe(price,v+1),np.nan)
    u['mom_r5']=1e4*np.log(ref/snap['open'][:,-5])
    u['vpre_rv60']=np.where(valid,v,np.nan)
    u['pa_rv']=rv;u['pa_oc']=y.bps.shift(1)
    u['vol_rv20']=rv.rolling(20,min_periods=16).mean()
    return u

def matrix(raw):
    s=schedule(raw.index[0],raw.index[-1])
    y=targets(raw,s)
    rth,terminal=rth_readouts(five_prices(raw,s),s)
    night=night_readouts(raw[list(OHLC)],s)
    x=pd.concat([rth,night,context(raw,s,y)],axis=1).replace([np.inf,-np.inf],np.nan)
    return Sample(x,y,terminal.to_numpy(float))

def compatible(reg,names,available):
    sub={}
    chosen=set(available)
    for k,s in reg.items():
        if s['series'] in ('meta','legacy') or s.get('uses_context'):continue
        if k in ['UP','HIST','ROLL','DOWN','NOISE','RANDOM']:
            sub[k]=dict(s,group='pa_oc')
            continue
        fields=columns(s['group'],names)
        if set(fields).issubset(chosen):
            require(fields==columns(s['group'],available),'PRICE_FEATURE_ORDER '+k)
            sub[k]=s
    return sub

def read_price(root,part):
    f=root/(part+'.parquet')
    require(read(root/'source.json')['parts'][part]['hash']==digest(f),'PRICE_HASH')
    return pd.read_parquet(f)

def preregister(lab,source):
    out=lab/'replication'
    out.mkdir(exist_ok=False)
    board=lab/'research/development'
    reg=read(board/'specs.json')
    names=list(pd.read_parquet(lab/'stage/features.parquet'))
    d=matrix(read_price(source,'dev'))
    sub=compatible(reg,names,d.names)
    cal=[k for k,s in reg.items() if s['family']=='Kalibracja' and s['group'] in set(sub)|{'A7','F501'}]
    primary=read(lab/'locked/choices.json')['primary']
    require(primary in sub or primary in cal,'INCOMPATIBLE_PRIMARY')
    require(set(CORE+['F502','F502P','D22','S24']).issubset(sub),'MISSING_PRIORS')
    require('A7' not in sub and 'F501' not in sub,'DUPLICATE_PRIORS')
    # Prove direct single-side reconstruction of context, labels and the three signal groups
    # against the paired calculation restricted to development only.
    from .core import devbars
    from .ingest import panel
    paired=devbars(lab/'data')
    s=schedule(paired.index[0],paired.index[-1])
    raw=panel(paired)
    y=targets(raw,s)
    z0=pd.read_parquet(lab/'stage/features.parquet')
    y0=pd.read_parquet(lab/'stage/labels.parquet')
    np.testing.assert_equal(y.y.values,y0.y.values)
    z=context(raw,s,y)
    np.testing.assert_allclose(z.values,z0[z.columns].values,rtol=1.e-8,atol=1.e-7,equal_nan=True)
    d.x.to_parquet(out/'dev_precheck.parquet')
    save(out/'design.json',dict(utc=now(),source=digest(source/'source.json'),registry=digest(board/'specs.json'),
        price_columns=d.names,adapted=sub,calibration=cal,pools=['A7','F501'],primary=primary,
        confirmation='No model selection. Separate OHLC transfer check, same dates, no execution or costs.',
        dev_precheck=digest(out/'dev_precheck.parquet'),code=digest(Path(__file__))))
    print('PRE-REGISTERED',primary,len(sub),len(cal)+2,len(d.names),flush=True)

def evaluate(lab,source,jobs=3):
    from .lock import verify
    verify(lab)
    out=lab/'replication'
    plan=read(out/'design.json')
    registry=lab/'research/development/specs.json'
    require(digest(registry)==plan['registry'] and digest(source/'source.json')==plan['source'] and
            digest(out/'dev_precheck.parquet')==plan['dev_precheck'] and
            digest(Path(__file__))==plan['code'],'ALTERED_REPLICA')
    primary=plan['primary']
    require(primary==read(lab/'freeze.json')['champions']['primary'],'REPICK')
    save(out/'opened.json',dict(utc=now(),design=digest(out/'design.json'),freeze=digest(lab/'freeze.json')))
    reg=read(registry)
    data=pd.concat([read_price(source,'dev'),read_price(source,'test')])
    d=matrix(data)
    before=pd.read_parquet(out/'dev_precheck.parquet')
    require(d.names==plan['price_columns'],'EFFECTIVE_COLS')
    np.testing.assert_allclose(d.x.loc[before.index].values,before.values,atol=1.e-7,rtol=1.e-8,equal_nan=True)
    d.x.to_parquet(out/'features.parquet')
    d.y.to_parquet(out/'labels.parquet')
    pd.DataFrame({'terminal':d.terminal},index=d.ix).to_parquet(out/'terminal.parquet')
    start='2022-01-01'
    inputs=plan['adapted']
    time=[];probs={}
    with ProcessPoolExecutor(jobs,initializer=init,initargs=(out,start)) as pool:
        for i,(k,v,t,w) in enumerate(pool.map(worker,inputs.values(),chunksize=2)):
            probs[k]=v;time.append(dict(id=k,seconds=t,warnings='|'.join(w)))
            if (i+1)%200==0:print(now(),'TRANSFER',i+1,len(inputs),flush=True)
    pd.DataFrame(time).to_csv(out/'timing.csv',index=False)
    p=pd.DataFrame(probs,index=d.ix[d.ix>=start]).reindex(d.ix)
    p,_=legacy(d,p,dict(inputs))
    added={}
    for k in plan['calibration']:
        cfg=reg[k];base=p[cfg['group']].values
        pred=np.full(len(base),np.nan)
        for t,q in d.folds(cfg['window'],cfg['step']):
            sel=t[d.ix[t]>=start];y=(d.sign[sel]>0).astype(float)
            pred[q]=calibrate(cfg['algo'],base[sel],y,base[q]) if len(y)>=75 else base[q]
        added[k]=pred
    p=pd.concat([p,pd.DataFrame(added,index=d.ix)],axis=1)
    replay(d,reg,primary,p[primary])
    p.to_parquet(out/'forecasts.parquet')
    masks={'development':(d.ix>='2023')&(d.ix<'2026'),'test':d.ix>='2026'}
    result={}
    rank=pd.read_csv(lab/'research/development/leaderboard.csv',index_col=0)
    for name,mask in masks.items():
        valid=mask&d.labels
        scores=first_level(p.loc[valid],d.sign[valid],d.ord[valid],d.ix.year[valid],B=5000)
        scores['family']=rank.family
        scores['title']=rank.title
        scores=scores.loc[rank.index[rank.index.isin(scores.index)]]
        for yr in np.unique(d.ix.year[valid]):
            ids=valid&(d.ix.year==yr)
            scores['y'+str(yr)]=hit(d.sign[ids],p.loc[ids,scores.index].values).mean(0)
        scores.to_csv(out/(name+'.csv'))
        audit=all_recount(d.sign[valid],p.loc[valid],scores)
        audit['matched']=success(d.sign[valid],p[primary].to_numpy()[valid],
             {k:p[k].to_numpy()[valid] for k in ['UP','HIST','A5']},d.ord[valid])
        result[name]=audit
        print(name,primary,scores.loc[[primary,'UP','A5'],['hits','n','acc','balanced','lo','hi']].round(5),flush=True)
    save(out/'audit.json',result)
    save(out/'receipt.json',dict(utc=now(),files={p.name:digest(p) for p in out.iterdir() if p.is_file()}))

if __name__=='__main__':
    import sys
    mode=sys.argv[1]
    if mode=='prepare':preregister(Path(sys.argv[2]),Path(sys.argv[3]))
    elif mode=='evaluate':evaluate(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 3)
    elif mode=='intake':intake(*map(Path,sys.argv[2:6]))
    else:raise ValueError('prepare / evaluate / intake')
