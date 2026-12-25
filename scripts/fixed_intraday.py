"""Independent 15-, 60- and 240-minute targets from the same pre-open information set."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from us500.core import (schedule, require, save, read, now, digest, read_bars, ONE, code_hashes)
from us500.walk import Sample
from us500.board import legacy
from us500.pools import apply_pools
from us500.lock import verify_files
from scripts.fixed_data import train_sample, verify_inputs, BOUNDARY, START, END, FENCE, PROTOCOL
from scripts.fixed_predict import LockedSample, issue, stack, train_rows
from scripts.fixed_train import model_sig, masked_train, internal_matrix

HORIZONS={'t15':15,'t60':60,'t240':240}


def relabel(d,raw,minutes):
    require(minutes in HORIZONS.values(), 'UNREGISTERED_HORIZON')
    y=d.y.copy()
    at=y.open_ts+minutes*ONE
    end=(raw.a_close+raw.b_close).reindex(at-ONE).to_numpy()*.5
    y['c']=pd.Series(end,index=d.ix).where(at<=y.end_ts)
    y['end_ts']=at
    y['y']=np.sign((y.c-y.o).round(6))
    y['eligible']=y.y.notna()
    y['bps']=1e4*np.log(y.c/y.o)
    # A4 terminal states describe completed training days. No query states are sent.
    return Sample(d.x,y,d.terminal.copy())


def dataset(root,tag):
    tape=read_bars(root/'learn/M1.parquet')
    require(tape.index.max()<FENCE,'PAST_TAPE')
    return relabel(train_sample(root),tape,HORIZONS[tag])


def prepare(ob,queries):
    global DATA, OOF
    OOF=queries is None
    DATA=masked_train(ob) if OOF else LockedSample(ob,*queries)


def work(spec):
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter('once')
        if OOF:
            p=DATA.simulate(spec)
            require(np.isfinite(p[DATA.ix>=pd.Timestamp('2022-01-01')]).all(),'INTERNAL_NAN')
        else:
            p=issue(DATA,spec)
    return p,sorted(set(w.category.__name__ for w in events))


def compute(ob,reg,jobs,queries=None):
    records,values={},{}
    training=queries is None
    keys={k:model_sig(s,training) for k,s in reg['base'].items()}
    configs={keys[k]:s for k,s in reg['base'].items()}
    with ProcessPoolExecutor(jobs,initializer=prepare,initargs=(ob,queries)) as pool:
        for i,(signature,(p,notes)) in enumerate(zip(configs,pool.map(work,configs.values(),chunksize=2),strict=True)):
            values[signature]=p
            records[signature]=notes
            if (i+1)%500==0:
                print(now(),'train' if training else 'fixed',i+1,len(configs),flush=True)
    index=ob.ix if training else queries[0].index
    f=pd.DataFrame({k:values[h] for k,h in keys.items()},index=index)
    return f,pd.DataFrame(dict(id=list(keys),warnings=['|'.join(records[h]) for h in keys.values()]))


def fit(root,jobs):
    require(1<=jobs<=6 and not (root/'frozen.json').exists(),'PRE_FREEZE_ONLY')
    verify_inputs(root)
    manifest=read(root/'training/full/receipt.json')
    verify_files(root/'training/full',manifest['files'])
    reg,_=train_rows(root,'full')
    out=root/'intraday'
    plan=dict(code=digest(Path(__file__)),tape=digest(root/'learn/M1.parquet'),core=code_hashes(),
              specs=digest(root/'training/full/definitions.json'),horizons=HORIZONS,
              origin='09:29:59.999 America/New_York, cutoff 09:29',
              endpoints='last closed M1 through the exact minute. Exclude after early close',
              purpose='pre-specified secondary comparison, separate targets and 3 x 3834 trials',
              choice=PROTOCOL['selection'])
    if (out/'plan.json').exists():
        require(read(out/'plan.json')['plan']==plan,'INTRADAY_DESIGN')
    else:
        save(out/'plan.json',dict(utc=now(),plan=plan))
    choices={}
    for tag in HORIZONS:
        folder=out/tag
        print(now(),tag,flush=True)
        if (folder/'receipt.json').exists():
            stored=read(folder/'receipt.json')
            verify_files(folder,stored['files'])
            choices[tag]=stored['choice']
            continue
        folder.mkdir(exist_ok=True)
        ob=dataset(root,tag)
        d=masked_train(ob)
        f,logs=compute(ob,reg,jobs)
        f,r=legacy(d,f,reg['base'].copy())
        p,_,select=apply_pools(d,f,r,reg['meta'],log=True)
        require(len(p.columns)==PROTOCOL['models_per_panel'] and
                np.isfinite(p.loc['2022':].values).all(),'SECONDARY_COUNT')
        table=internal_matrix(d,p)
        table.index.name='id'
        chosen=table.reset_index().sort_values(['utility','acc','id'],ascending=[False,False,True]).id.iloc[0]
        choices[tag]=chosen
        p.to_parquet(folder/'internal.parquet',compression='zstd')
        logs.to_csv(folder/'attempts.csv',index=False)
        select.to_csv(folder/'selectors.csv',index=False)
        save(folder/'receipt.json',dict(utc=now(),choice=chosen,unique=len(p.columns),
                                         files={p.name:digest(p) for p in sorted(folder.iterdir())}))
        print(now(),tag,len(p.columns),chosen,flush=True)
    save(out/'receipt.json',dict(utc=now(),choice=choices,files={p.relative_to(out).as_posix():digest(p)
                                 for p in sorted(out.rglob('*')) if p.is_file()}))


def predict_other(root,queries,jobs,out):
    reg,_=train_rows(root,'full')
    rows=[]
    for tag in HORIZONS:
        ob=dataset(root,tag)
        d=LockedSample(ob,*queries)
        f,logs=compute(ob,reg,jobs,queries)
        path=root/'intraday'/tag
        internal=pd.read_parquet(path/'internal.parquet')
        p,select=stack(d,reg,internal,f)
        for w in {s['window'] for s in reg['base'].values()}:
            d.outer(w)
        rows.extend(dict(horizon=tag,**row) for row in d.audit_times())
        p.iloc[d.q].to_parquet(out/(tag+'.parquet'),compression='zstd')
        select.to_csv(out/(tag+'_selectors.csv'),index=False)
        logs.to_csv(out/(tag+'_fits.csv'),index=False)
    pd.DataFrame(rows).to_csv(out/'intraday_clock.csv',index=False)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('run',type=Path)
    a.add_argument('--jobs',type=int,default=3)
    args=a.parse_args()
    fit(args.run,args.jobs)
