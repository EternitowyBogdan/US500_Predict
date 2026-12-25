"""One local research decision per XNYS date. Distinct historical replay and current shadow modes."""
from pathlib import Path
import argparse,hashlib,json,os
import numpy as np
import pandas as pd
from .core import NY,ROOT,ONE,now,require,read,digest,save,schedule,SEED
from .ingest import read_side,check_quotes
from .history import example_labels
from .replay import compact,rebuilt
from .portable import probability,roots,replay,legal

def hashed(value):
    b=json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode('utf-8')
    return hashlib.sha256(b).hexdigest()

def events(journal):
    last='0'*64;rows=[];seen=set()
    for i,path in enumerate(sorted(Path(journal).glob('*.json'))):
        require(path.name==f'{i+1:08d}.json','EVENT_SEQUENCE')
        event=read(path);sign=event.pop('hash')
        require(event['previous']==last and hashed(event)==sign,'EVENT_DIGEST')
        key=(event['forecast_id'],event['kind'])
        require(key not in seen,'DUPLICATE_EVENT')
        if event['kind']=='outcome':require((event['forecast_id'],'forecast') in seen,'UNKNOWN_ID')
        seen.add(key);last=sign
        event['hash']=sign
        rows.append(event)
    return rows

def append(journal,data):
    journal=Path(journal)
    journal.mkdir(exist_ok=True,parents=True)
    rows=events(journal)
    record=dict(data,previous=rows[-1]['hash'] if rows else '0'*64)
    key=data['forecast_id']
    require(not any(a['forecast_id']==key and a['kind']==data['kind'] for a in rows),'ALREADY_LOGGED')
    if data['kind']=='outcome':require(any(a['forecast_id']==key and a['kind']=='forecast' for a in rows),'UNKNOWN_ID')
    if data['kind']=='forecast':
        require(not any(a['date']==data['date'] and a['mode']==data['mode'] and a['kind']=='forecast' for a in rows),'SESSION_ALREADY_LOGGED')
    record['hash']=hashed(record)
    # Exclusive creation prevents concurrent overwrites. An interrupted write blocks further access.
    with (journal/f'{len(rows)+1:08d}.json').open('x',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(record,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())
    return record

def owner_bars(bids,asks,cut):
    b,_=read_side(list(map(Path,bids)),'bid')
    a,_=read_side(list(map(Path,asks)),'ask')
    v=b.loc[b.index<cut].join(a.loc[a.index<cut],how='outer').sort_index()
    require(len(v)>0,'DATA_UNAVAILABLE')
    x,_,_=check_quotes(v,stop=cut)
    require(not x.empty,'DATA_UNAVAILABLE')
    return x

def version(model,key,registry,models,features):
    k,cal=roots(registry,key)
    take=[k,key] if cal else [k]
    return dict(model=key,version=model,registry={i:registry[i] for i in take},
        months=models,feature_version=features,scope='RESEARCH_ONLY',source=k,horizon='XNYS_OC')

def digest_inputs(x):
    v=x[['b_open','b_high','b_low','b_close','a_open','a_high','a_low','a_close']]
    h=hashlib.sha256(v.index.as_unit('ns').asi8.astype('<i8').tobytes())
    h.update(v.to_numpy(dtype='<f8').tobytes(order='C'))
    return h.hexdigest()

def issue(raw,package,day,journal,mode='REPLAY',timestamp=None):
    require(mode in ('REPLAY','SHADOW') and package.get('scope')=='RESEARCH_ONLY','SIMULATION_ONLY')
    date=pd.Timestamp(day)
    today=schedule(date,date)
    if today.empty:return dict(status='DATA_UNAVAILABLE',reason='NO_XNYS_SESSION',date=day)
    start=today.open.iloc[0];cut=start-ONE
    current=pd.Timestamp.now(tz='UTC') if timestamp is None else pd.Timestamp(timestamp)
    if mode=='SHADOW' and not cut<=current<start:
        return dict(status='DATA_UNAVAILABLE',reason='OUTSIDE_ISSUE_WINDOW',date=day)
    x=raw.loc[raw.index<cut]
    if x.empty or x.index[-1]!=cut-ONE:
        return dict(status='DATA_UNAVAILABLE',reason='STALE_QUOTE',date=day)
    price=x[['a_close','b_close']].iloc[-1].to_numpy()
    if not(np.isfinite(price).all() and price[0]>=price[1]>0):
        return dict(status='DATA_UNAVAILABLE',reason='BAD_MARK',date=day)
    key=package['model']
    label=str(date.to_period('M'))
    month=package['months'].get(label)
    s=schedule(x.index.min(),date)
    minimum=schedule(date-pd.Timedelta(days=9),date).index[-2]
    first=s.open.loc[minimum] if minimum in s.index else None
    if first is None or s.close.loc[minimum]-ONE not in x.index:
        return dict(status='DATA_UNAVAILABLE',reason='PREVIOUS_SESSION_INCOMPLETE',date=day)
    if month:
        # Only the last few complete trading days are needed to apply an existing bundle.
        sub=s.iloc[-9:]
        if len(sub)<7:return dict(status='DATA_UNAVAILABLE',reason='INSUFFICIENT_HISTORY',date=day)
        frame=compact(x,sub)
    else:
        require(day>str(max(package['months']))+'-31','MISSING_HISTORICAL_WEIGHTS')
        if len(s)<450:return dict(status='DATA_UNAVAILABLE',reason='REQUIRE_LONGER_TRAINING_HISTORY',date=day)
        data=rebuilt(x,s)
        if data.labels[-253:-1].mean()<.95:
            return dict(status='DATA_UNAVAILABLE',reason='TRAINING_GAPS',date=day)
        _,models=replay(data,package['registry'],key,start=str(date.to_period('M')))
        month=models[label]
        frame=data.x
    require(month['id']==key and month['predict_month']==label and pd.Timestamp(month['training_last'])<date,'WRONG_VINTAGE')
    if any(f not in frame for f in month['model']['fields']):
        return dict(status='DATA_UNAVAILABLE',reason='UNSUPPORTED_INPUTS',date=day)
    last=frame[month['model']['fields']].iloc[[-1]].to_numpy()
    holes=int(np.isnan(last).sum())
    if mode=='SHADOW' and holes:return dict(status='DATA_UNAVAILABLE',reason='MISSING_FEATURES',date=day)
    probability_up=float(probability(month,last)[0])
    sha=digest_inputs(x)
    creation=pd.Timestamp.now(tz='UTC') if timestamp is None else current
    if mode=='SHADOW' and creation>=start:return dict(status='DATA_UNAVAILABLE',reason='LATE_FORECAST',date=day)
    clock=start-pd.Timedelta(milliseconds=1) if mode=='REPLAY' else creation
    detail=dict(status='RESEARCH_ONLY',kind='forecast',forecast_id=hashed([key,mode,day,package['version']])[:24],
        created=str(creation),date=day,mode=mode,asof=str(clock),cutoff=str(cut),last_bar_start=str(x.index[-1]),
        direction='UP' if probability_up>=.5 else 'DOWN',p_up=probability_up,p_down=1.-probability_up,
        confidence=max(probability_up,1.-probability_up),model=key,model_hash=hashed(month),data_hash=sha,
        feature_hash=package['feature_version'],model_version=package['version'],missing_features=holes,
        trained_through=month['training_last'],horizon='XNYS_OC')
    return append(journal,detail)

def settle(raw,journal,stamp=None):
    history=events(journal)
    done={v['forecast_id'] for v in history if v['kind']=='outcome'}
    clock=pd.Timestamp.now(tz='UTC') if stamp is None else pd.Timestamp(stamp)
    out=[]
    for f in history:
        if f['kind']!='forecast' or f['forecast_id'] in done:continue
        s=schedule(f['date'],f['date'])
        if clock<s.close.iloc[0]:continue
        y=example_labels(raw,s)
        target=y.y.iloc[0]
        if not np.isfinite(target):continue
        actual='UP' if target>0 else 'DOWN' if target<0 else 'FLAT'
        z=dict(kind='outcome',forecast_id=f['forecast_id'],date=f['date'],mode=f['mode'],created=str(clock),
               mature=str(s.close.iloc[0]),actual=actual,hit=actual==f['direction'],
               brier=(float(target>0)-float(f['p_up']))**2 if target else None,
               data_hash=digest_inputs(raw.loc[(raw.index>=s.open.iloc[0])&(raw.index<s.close.iloc[0])]))
        out.append(append(journal,z))
    return out

def monitor(path):
    events_log=events(path)
    views=[]
    for mode in ('REPLAY','SHADOW'):
        issued=[v for v in events_log if v['kind']=='forecast' and v['mode']==mode]
        closed=[v for v in events_log if v['kind']=='outcome' and v['mode']==mode]
        closed.sort(key=lambda t:t['date'])
        last=closed[-60:]
        rates=[r['brier'] for r in last if r['brier'] is not None]
        acc=float(np.mean([r['hit'] for r in last])) if last else None
        brier=float(np.mean(rates)) if rates else None
        state='INSUFFICIENT_DATA' if len(last)<60 else ('REVIEW_REQUIRED' if acc<.50 or brier is None or brier>.27 else 'MONITOR')
        views.append(dict(mode=mode,issued=len(issued),closed=len(closed),pending=len(issued)-len(closed),
                last_60_accuracy=acc,last_60_brier=brier,status=state))
    return views

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['replay','shadow','settle','health'])
    parser.add_argument('journal',type=Path)
    parser.add_argument('--package',type=Path)
    parser.add_argument('--bid',type=Path,nargs='+')
    parser.add_argument('--ask',type=Path,nargs='+')
    parser.add_argument('--date')
    o=parser.parse_args()
    require(bool(o.bid and o.ask) or o.action=='health','BOTH_SIDES_REQUIRED')
    current=pd.Timestamp.now(tz='UTC')
    if o.action=='health':
        v=monitor(o.journal)
    elif o.action=='settle':
        raw=owner_bars(o.bid,o.ask,current.floor('min'))
        v=dict(added=len(settle(raw,o.journal)),health=monitor(o.journal))
    else:
        require(o.package is not None,'RESEARCH_PACKAGE_REQUIRED')
        day=o.date if o.action=='replay' else str(current.tz_convert(NY).date())
        require(day and str(pd.Timestamp(day).date())==day,'USE_ISO_DATE')
        s=schedule(day,day)
        if s.empty:v=dict(status='DATA_UNAVAILABLE',reason='NO_XNYS_SESSION')
        else:
            raw=owner_bars(o.bid,o.ask,s.open.iloc[0]-ONE)
            v=issue(raw,read(o.package),day,o.journal,o.action.upper())
    print(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':main()

