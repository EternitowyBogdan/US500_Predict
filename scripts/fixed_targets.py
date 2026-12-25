"""Independent time horizons and range/scale study with the same training cutoff."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from us500.core import (schedule, require, save, read, now, digest, read_bars, ONE)
from us500.horizons import task, LABELS, cases
from us500.board import legacy
from us500.metrics import hit, stats, block_report
from us500.scale import scale_path
from scripts.fixed_data import train_sample, BOUNDARY, START, END, FENCE
from scripts.fixed_predict import LockedSample, issue
from scripts.fixed_train import mode_spec


def records(root):
    raw=read_bars(root/'learn/M1.parquet')
    require(raw.index.max()<FENCE,'PAST_ONLY')
    d=train_sample(root)
    s=schedule(d.ix[0],d.ix[-1])
    out=root/'targets'
    out.mkdir(exist_ok=False)
    plan={k:[mode_spec(v,'full') for v in cases(k)] for k in LABELS}
    save(out/'plan.json',dict(utc=now(),source=digest(Path(__file__)),
                              tape=digest(root/'learn/M1.parquet'),specs=plan))
    chosen={}
    for tag,specs in plan.items():
        past=task(raw,s,d,tag)
        require(not (past.y.eligible & (past.y.end_ts>=FENCE)).any(), 'ENDPOINT_IN_TEST')
        predictions=pd.DataFrame({z['id']:past.simulate(z) for z in specs},index=past.ix)
        p,_=legacy(past,predictions.copy(),{})
        valid=(past.labels & (past.end_ord<d.ord[-1]) & (past.end_ts<FENCE.value) &
               (d.ix.year>=2023) & past.y.end_ts.notna().values)
        require(valid.any() and np.isfinite(p.values[valid]).all(), 'INTERNAL_TASK_INPUT')
        scores=hit(past.sign[valid],p.values[valid]).sum(0)
        chosen[tag]=p.columns[scores.argmax()]
        predictions.to_parquet(out/(tag+'.parquet'))
        print(tag,p.shape[1],flush=True)
    save(out/'receipt.json',dict(utc=now(),chosen=chosen,
                                files={p.name:digest(p) for p in sorted(out.iterdir())}))


def issue_other(root,raw,d,out):
    old=train_sample(root)
    v=raw.loc[raw.index<FENCE]
    sr=schedule(old.ix[0],old.ix[-1])
    s=schedule(d.ix[0],d.ix[-1])
    plan=read(root/'targets/plan.json')
    target=out/'other'
    target.mkdir()
    rows=[]
    for tag,specs in plan['specs'].items():
        training=task(v,sr,old,tag)
        query=task(raw,s,d,tag)
        test=query.ix>=BOUNDARY
        pred=LockedSample(training,query.x.loc[test],query.y.issue.loc[test])
        train_scores=pd.read_parquet(root/'targets'/(tag+'.parquet'))
        output=pd.DataFrame({z['id']:issue(pred,z) for z in specs},index=pred.ix[pred.q])
        p,_=legacy(pred,pd.concat([train_scores,output]),{})
        require(np.isfinite(p.values[pred.q]).all(),'OTHER_COVERAGE')
        rows.extend(dict(horizon=tag,**log) for log in pred.audit_times())
        p.iloc[pred.q].to_parquet(target/(tag+'.parquet'))
    pd.DataFrame(rows).to_csv(target/'clock.csv',index=False)


class FullScale(LockedSample):
    def folds(self,win,step,start='2022-01-01',limit=None):
        return super().folds(0,step,start,limit)


def forecast_scale(root,d,prob,out):
    past=train_sample(root)
    test=d.ix>=BOUNDARY
    z=FullScale(past,d.x.loc[test],d.y.issue.loc[test])
    z.y['pre']=d.y.pre
    z.y['c']=past.y.c
    daily=pd.read_parquet(root/'train/daily.parquet').reindex(z.ix)
    require(z.y.iloc[z.q].c.isna().all() and daily.iloc[z.q].high.isna().all(),'QUERY_LEVELS')
    result=scale_path(z,daily,prob)
    forecast=result.iloc[z.q].drop(columns=['actual_move','actual_range','actual_close'])
    forecast.to_parquet(out/'levels.parquet')


def evaluate_other(root,raw,d,periods):
    chosen=read(root/'targets/receipt.json')['chosen']
    s=schedule(d.ix[0],d.ix[-1])
    records=[]
    for k,label in LABELS.items():
        target=task(raw,s,d,k)
        y=target.y.loc[BOUNDARY:]
        p=pd.read_parquet(root/'predictions/other'/(k+'.parquet'))
        require(y.index.equals(p.index), 'OTHER_CLOCK')
        for period,mask in periods.items():
            begin,end=y.index[mask][[0,-1]]
            # Exclude origins before the period and outcomes which mature beyond its boundary.
            first=max(FENCE,pd.Timestamp(str(begin.year)+'-01-01',tz='UTC'))
            until=pd.Timestamp(str(end.date()),tz='UTC')+pd.Timedelta(days=1)
            valid=y.eligible & (y.issue>=first) & (y.end_ts<until) & mask
            valid=valid.to_numpy()
            accept=[]
            last=None
            for i in np.flatnonzero(valid):
                if last is None or y.issue.iloc[i]>last:
                    accept.append(i)
                    last=y.end_ts.iloc[i]
            require(len(accept)>0,'NO_NONOVERLAP')
            yy=y.y.to_numpy()
            win=hit(yy,p.values)
            control=p.columns.get_loc('UP')
            for j,name in enumerate(p):
                records.append(dict(horizon=k,label=label,id=name,chosen=chosen[k]==name,
                    period=period,n=int(valid.sum()),hits=int(win[valid,j].sum()),
                    acc=win[valid,j].mean(),up=win[valid,control].mean(),independent_n=len(accept),
                    independent_hits=int(win[accept,j].sum()),nonoverlap=win[accept,j].mean()))
    return pd.DataFrame(records)


def evaluate_scale(root,d,daily,periods):
    forecast=pd.read_parquet(root/'predictions/levels.parquet')
    y=d.y.loc[BOUNDARY:]
    r=daily.loc[BOUNDARY:]
    require(y.index.equals(forecast.index) and r.index.equals(y.index),'PRICE_CLOCK')
    forecast['actual_move']=y.bps.abs()
    forecast['actual_range']=(1e4*np.log(r.high/r.low)).where(r.fraction>=.985)
    forecast['actual_close']=y.c
    checks=[]
    for tag,mask in periods.items():
        for label,ctrl,outputs in [('actual_move','mag_control',['mag_med','mag_mean']),
                                    ('actual_range','range_control',['range_med','range_mean']),
                                    ('actual_close','level_control',['predicted','directional'])]:
            ok=mask & y.eligible & forecast[[label,ctrl,*outputs]].notna().all(axis=1)
            actual=forecast.loc[ok,label]
            ref=(actual-forecast.loc[ok,ctrl]).abs()
            for model in outputs:
                err=forecast.loc[ok,model]-actual
                imp=ref-err.abs()
                b=block_report(imp.values,y.ord.loc[ok].values,B=5000)
                checks.append(dict(period=tag,label=label,model=model,n=len(actual),
                        mae=err.abs().mean(),reference=ref.mean(),rmse=np.sqrt((err**2).mean()),
                        improvement=imp.mean(),lo=b['lo'][0],hi=b['hi'][0]))
    return forecast,pd.DataFrame(checks)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('run',type=Path)
    records(a.parse_args().run)
