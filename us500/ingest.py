"""Offline price intake. Never log individual quotes or payloads. Versioned new paths only."""
from __future__ import annotations
import argparse, io, re, zipfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from .core import (require,now,digest,save,read,schedule,grid,NY,OHLC,START,SEAL,STOP,ONE,PLAN)

def to_utc(s):
    if pd.api.types.is_numeric_dtype(s):
        mid=np.nanmedian(np.abs(s.to_numpy(float)))
        unit='ns' if mid>1e17 else 'us' if mid>1e14 else 'ms' if mid>1e11 else 's'
        return pd.to_datetime(s,unit=unit,utc=True,errors='raise')
    # This parser is deliberately limited to known formats. Naive dates mean UTC.
    return pd.to_datetime(s,format='mixed',utc=True,errors='raise')

def csv_table(f):
    df=pd.read_csv(f,encoding='utf-8-sig',low_memory=False)
    if len(df.columns)==1:
        f.seek(0)
        df=pd.read_csv(f,sep=';',encoding='utf-8-sig',decimal=',',low_memory=False)
    df.columns=[re.sub('[^a-z0-9]','',str(k).lower()) for k in df.columns]
    ts=next((k for k in ['timestamp','datetime','date','time','gmt','gmttime','ts','utc'] if k in df),None)
    require(ts is not None and set(OHLC).issubset(df) and df.columns.is_unique,'CSV_FIELDS')
    ix=pd.DatetimeIndex(to_utc(df[ts]),name='ts').as_unit('ns')
    require(not ix.hasnans and ix.equals(ix.floor('min')),'NOT_MINUTE_START')
    a=df[list(OHLC)+(['volume'] if 'volume' in df else [])].apply(pd.to_numeric,errors='raise')
    a.index=ix
    return a

def read_side(paths,side):
    tables=[]
    for p in paths:
        require(p.is_file(),'FILE_MISSING')
        other='bid' if side=='ask' else 'ask'
        require(not re.search(r'(?:^|[-_. ])'+other+r'(?:[-_. ]|$)',p.stem.lower()),'SWAPPED_INPUT')
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                ms=[m for m in z.infolist() if m.filename.lower().endswith('.csv') and
                    not re.search(r'(?:^|[-_. /])'+other+r'(?:[-_. ]|$)',m.filename.lower())]
                require(0<len(ms)<=40 and sum(m.file_size for m in ms)<=650_000_000,'ZIP_MEMBERS')
                for m in sorted(ms,key=lambda m:m.filename):
                    with z.open(m) as stream:tables.append(csv_table(stream))
        elif p.suffix.lower()=='.gz':
            import gzip
            with gzip.open(p,'rb') as f:tables.append(csv_table(f))
        else:
            with p.open('rb') as f:tables.append(csv_table(f))
    x=pd.concat(tables)
    stats=dict(rows=len(x),out_of_order=int((np.diff(x.index.asi8)<0).sum()),
               duplicates=int(x.index.duplicated().sum()),first=x.index.min(),last=x.index.max())
    if stats['duplicates']:
        x=x.reset_index().drop_duplicates().set_index('ts')
        require(x.index.is_unique,'CONFLICTING_DUPLICATE')
    x=x.sort_index()
    return x.add_prefix(side[0]+'_'),stats

def tick_minutes(files):
    """One UTC month per group, no synthetic empty bars."""
    d=pd.concat([pd.read_parquet(p,columns=['timestamp','bid_price','ask_price','bid_volume','ask_volume'])
                 for p in sorted(files)],ignore_index=True)
    ts=pd.DatetimeIndex(pd.to_datetime(d.pop('timestamp'),utc=True),name='ts').as_unit('ns')
    require(not ts.hasnans and ts.is_monotonic_increasing,'TICK_ORDER')
    b=d.bid_price.to_numpy()
    a=d.ask_price.to_numpy()
    valid=np.isfinite(b)&np.isfinite(a)&(b>0)&(a>=b)
    minutes=ts.floor('min')
    bad=minutes[~valid].unique()
    stats=dict(rows=len(ts),duplicate_ts=int(ts.duplicated().sum()),bad_quotes=int((~valid).sum()),bad_minutes=len(bad))
    d.index=ts
    g=d.groupby(minutes,sort=False)
    agg=pd.concat([g.bid_price.ohlc().add_prefix('b_'),g.ask_price.ohlc().add_prefix('a_')],axis=1)
    agg['b_volume']=g.bid_volume.sum()
    agg['a_volume']=g.ask_volume.sum()
    agg['ticks']=g.size()
    ms=pd.Series((ts.asi8//1_000_000)%60000,index=minutes).groupby(level=0,sort=False)
    agg['first_ms']=ms.first()
    agg['last_ms']=ms.last()
    return agg.drop(index=bad),stats

def from_ticks(src,cache):
    months={}
    for p in sorted(src.glob('US500-????-??-part*.parquet')):
        months.setdefault(p.name[6:13],[]).append(p)
    require(len(months)>0,'NO_US500_PARTS')
    cache.mkdir(parents=True,exist_ok=True)
    stats={}
    items=[]
    for month,paths in months.items():
        key={p.name:digest(p) for p in paths}
        q=cache/(month+'.parquet')
        meta=q.with_suffix('.json')
        if meta.exists():
            s=read(meta)
            require(s['inputs']==key and s['hash']==digest(q),'TICK_CACHE')
            d=pd.read_parquet(q)
        else:
            d,s=tick_minutes(paths)
            require(str(d.index.min())[:7]==month and str(d.index.max())[:7]==month,'TICK_MONTH')
            d.to_parquet(q)
            s.update(inputs=key,hash=digest(q))
            save(meta,s)
        stats[month]=s
        items.append(d)
        print(month,len(d),s['bad_minutes'],flush=True)
    return pd.concat(items),stats

def check_quotes(x,stop=STOP):
    require(x.index.is_unique and x.index.is_monotonic_increasing,'CLOCK')
    stats=dict(merged=len(x),first=x.index.min(),last=x.index.max(),
               before_start=int((x.index<START).sum()),after_stop=int((x.index>=stop).sum()))
    ok=np.ones(len(x),bool)
    for k in ['b','a']:
        vals=x[[k+'_'+c for c in OHLC]].to_numpy(dtype=float)
        o,h,l,c=vals.T
        missing=~np.isfinite(vals).all(axis=1)
        flat=(h==l)
        bad=(np.minimum(o,c)<l)|(np.maximum(o,c)>h)|(l<=0)
        ok&=~missing&~bad
        stats[k]=dict(missing=int(missing.sum()),bad_ohlc=int(bad.sum()),flat=int(flat.sum()),
                      repeated_ohlc=int((vals[1:]==vals[:-1]).all(axis=1).sum()))
        if k+'_volume' in x:
            v=x[k+'_volume']
            stats[k].update(volume_zero=int((v==0).sum()),volume_bad=int(((v<0)|v.isna()).sum()))
    crossed=np.zeros(len(x),bool)
    for c in OHLC:crossed|=x['b_'+c].to_numpy()>x['a_'+c].to_numpy()
    stats['crossed_minutes']=int(crossed.sum())
    stats['zero_open_spread']=int((x.a_open==x.b_open).sum())
    ok&=~crossed
    stats['valid']=int(ok.sum())
    stats['rejected']=int((~ok).sum())
    require(ok.mean()>=.90,'SPREAD_OR_CLOCK')
    require((x.a_open>x.b_open).mean()>.20,'NO_SEPARATE_SIDES')
    return x.loc[ok&(x.index>=START)&(x.index<stop)],stats,x.index[~ok]

def panel(d):
    return pd.DataFrame({c:(d['b_'+c]+d['a_'+c])*.5 for c in OHLC},index=d.index)

def audit_rth(x,full,folder):
    """Only clock, data coverage and structural anomalies. Do not compare open and close labels."""
    folder.mkdir(exist_ok=True,parents=True)
    length=((full.close-full.open)//ONE).to_numpy(int)
    ix=grid(full)
    diff=ix.difference(x.index)
    session=full.index.repeat(length)
    valid=pd.Series(ix.isin(x.index),index=session)
    ref=pd.DataFrame(index=full.index)
    ref['expected']=length
    ref['observed']=valid.groupby(level=0).sum()
    ref['has_open']=full.open.isin(x.index)
    ref['has_close']=(full.close-ONE).isin(x.index)
    ref['has_pre']=(full.open-2*ONE).isin(x.index)
    ref['eligible']=ref.has_open&ref.has_close
    ref['early_close']=length<390
    ref['within_source']=(full.close>x.index.min())&(full.open<=x.index.max())
    ref['open_utc']=full.open
    ref['close_utc']=full.close
    ref.to_csv(folder/'calendar.csv')
    pd.Series(diff,name='ts').to_frame().to_parquet(folder/'missing.parquet',index=False)
    inside=ref[ref.within_source]
    local=x.index.tz_convert(NY)
    extra=~x.index.isin(ix)
    run=(x.b_close==x.b_close.shift())&(x.a_close==x.a_close.shift())&(x.index.to_series().diff()==ONE)
    ret=(x.b_open/x.b_close.shift()-1).abs()
    jumps=ret.gt(.01)&(x.index.to_series().diff()==ONE)
    spike=x.b_high.gt(1.02*x.b_low)
    long_run=run.groupby((~run).cumsum()).cumsum()>=10
    anomaly=pd.DataFrame(dict(jump_1pct=jumps,range_2pct=spike,repeat_10=long_run))
    anomaly[anomaly.any(axis=1)].to_csv(folder/'flags.csv')
    return dict(first=x.index.min(),last=x.index.max(),n=len(x),sessions_full=len(ref),
                sessions_in_range=len(inside),early_closes=int(inside.early_close.sum()),eligible=int(ref.eligible.sum()),
                scheduled_m1=int(inside.expected.sum()),missing_rth=int((inside.expected-inside.observed).sum()),
                missing_entry=int((~inside.has_open).sum()),missing_exit=int((~inside.has_close).sum()),
                missing_pre=int((~inside.has_pre).sum()),weekend_ny=int((local.weekday>=5).sum()),
                off_session=int(extra.sum()),non_xnys=int((~local.tz_localize(None).normalize().isin(full.index)).sum()),
                repeated10=int(long_run.sum()),jump1=int(jumps.sum()),range2=int(spike.sum()),
                clock_sha=digest(folder/'calendar.csv'))

def write(source,meta,dest,kind):
    dest.mkdir(exist_ok=False,parents=True)
    data,qa,rejected=check_quotes(source)
    pd.DataFrame({'ts':rejected}).to_parquet(dest/'invalid.parquet',index=False)
    c=schedule(PLAN['first_day'],PLAN['last_day'])
    section={}
    for label,flag,ss in [('development',data.index<SEAL,c[c.open<SEAL]),('sealed',data.index>=SEAL,c[c.open>=SEAL])]:
        z=data.loc[flag]
        if z.empty:continue
        folder=dest/label
        section[label]=audit_rth(z,ss,folder)
        path=folder/'M1.parquet'
        z.to_parquet(path,compression='zstd')
        section[label]['sha256']=digest(path)
        print(label,section[label],flush=True)
    manifest=dict(utc=now(),source=kind,inputs=meta,qa=qa,split=section,
                  data_class='USABLE_WITH_LIMITATIONS',script=digest(Path(__file__)))
    save(dest/'audit.json',manifest)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--bid',type=Path,nargs='+')
    parser.add_argument('--ask',type=Path,nargs='+')
    parser.add_argument('--ticks',type=Path)
    a=parser.parse_args()
    require(not a.dest.exists(),'EXISTING_DESTINATION')
    if a.ticks:
        require(not a.bid and not a.ask,'ONE_SOURCE')
        x,meta=from_ticks(a.ticks,a.dest.with_name(a.dest.name+'_tickcache'))
        write(x,meta,a.dest,'Dukascopy US500 via Tickstory / CarlosSilva1, CC BY 4.0')
    else:
        require(a.bid and a.ask,'BOTH_SIDES_REQUIRED')
        b,sb=read_side(a.bid,'bid')
        t,sa=read_side(a.ask,'ask')
        meta=dict(bid=sb,ask=sa,bid_sha256=[digest(p) for p in a.bid],ask_sha256=[digest(p) for p in a.ask])
        write(b.join(t,how='outer').sort_index(),meta,a.dest,'USA500IDXUSD M1 / CSV BID + ASK')

if __name__=='__main__':main()
