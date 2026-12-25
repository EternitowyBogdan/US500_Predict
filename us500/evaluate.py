"""Forward-only readouts. Identical engine for the 2025 technical rehearsal and the sealed run."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import time,sys,warnings,traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .core import PLAN,SEAL,now,read,save,require,digest
from .board import legacy
from .walk import Sample
from .pools import apply_pools
from .metrics import first_level
from .checks import all_recount

def init(folder,first):
    global DATA,FIRST
    DATA=Sample(pd.read_parquet(folder/'features.parquet'),pd.read_parquet(folder/'labels.parquet'),
            pd.read_parquet(folder/'terminal.parquet').terminal.to_numpy(float))
    FIRST=first

def worker(s):
    tic=time.perf_counter()
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter('once')
        raw=DATA.simulate(s,start=FIRST)
        values=raw[DATA.ix>=FIRST]
        require(np.isfinite(values).all(),'FORECAST_FAILURE')
    return s['id'],values,time.perf_counter()-tic,sorted({w.category.__name__ for w in events})

def run(d,stage,meta,dest,first='2026-01-01',jobs=3):
    previous=pd.read_parquet(meta/'OOF.parquet')
    registry=read(meta/'specs.json')
    manifest=read(meta/'plan.json')
    require(d.ix[d.ix<first].equals(previous.index[previous.index<first]),'OOF_KEYS')
    future=d.ix>=first
    require(future.any(),'NO_TEST')
    base={k:registry[k] for k in previous if registry[k]['series'] not in ['meta','legacy']}
    order=list(base)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'plan.json',dict(utc=now(),first=first,reference=digest(meta/'receipt.json'),
        recipe=digest(meta/'specs.json'),design=digest(stage/'provenance.json'),jobs=jobs))
    rows=[];data={}
    def collect(results):
        for j,(k,y,seconds,warn) in enumerate(results):
            rows.append(dict(id=k,seconds=seconds,warnings='|'.join(warn),n=len(y)))
            data[k]=y
            if (j+1)%500==0:print(now(),'TEST',j+1,len(base),flush=True)
    if jobs<=1:
        init(stage,first)
        collect(map(worker,base.values()))
    else:
        with ProcessPoolExecutor(jobs,initializer=init,initargs=(stage,first)) as pool:
            collect(pool.map(worker,base.values(),chunksize=2))
    q=pd.DataFrame(data,index=d.ix[future])
    pd.DataFrame(rows).to_csv(dest/'timing.csv',index=False)
    m=pd.concat([previous.loc[previous.index<first,order],q])
    m,base=legacy(d,m,base)
    probs,_,log=apply_pools(d,m,base,manifest['meta'])
    require(probs.columns.equals(previous.columns),'RECIPES_CHANGED')
    # Also check every earlier forecast, and every held-out-day forecast for the technical rehearsal.
    expected=previous.reindex(probs.index)
    common=probs.index.isin(previous.index)
    a=probs.loc[common].to_numpy();b=expected.loc[common].to_numpy()
    errors=np.nanmax(abs(a-b),axis=0)
    changed=np.sum((a>=.5)!=(b>=.5),axis=0)
    trace=pd.DataFrame(dict(id=probs.columns,max_error=errors,changed=changed))
    trace.to_csv(dest/'reconstruction.csv',index=False)
    require(np.array_equal(np.isnan(a),np.isnan(b)) and changed.sum()==0 and np.nanmax(errors)<1.e-7,'PAST_MISMATCH')
    probs.to_parquet(dest/'OOF.parquet')
    log.to_csv(dest/'choices.csv',index=False)
    score=future&d.labels
    require(score.sum()>20,'TOO_FEW_TEST_DAYS')
    # Order is frozen on development. Do not select or reorder by future results.
    summary=first_level(probs.loc[score],d.sign[score],d.ord[score],d.ix.year[score],B=5000)
    for f in ['family','title','algo','group','window','step','series']:
        summary[f]=[registry[k][f] for k in summary.index]
    old=pd.read_csv(meta/'leaderboard.csv',index_col=0)
    table=summary.loc[old.index]
    table.to_csv(dest/'leaderboard.csv')
    audit=all_recount(d.sign[score],probs.loc[score],table)
    audit.update(replayed=int(np.isfinite(a).sum()),max_error=float(np.nanmax(errors)),directions_changed=int(changed.sum()))
    save(dest/'audit.json',audit)
    save(dest/'receipt.json',dict(utc=now(),hashes={p.name:digest(p) for p in dest.iterdir() if p.is_file()}))
    print('MATCH',audit,flush=True)
    return probs,table

def rehearsal(folder,meta,out,jobs=3):
    d=Sample.development(folder)
    return run(d,folder,meta,out,'2025-01-01',jobs)

if __name__=='__main__':
    rehearsal(*map(Path,sys.argv[1:4]),int(sys.argv[4]) if len(sys.argv)>4 else 3)

