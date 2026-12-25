"""Production of the development prediction ledger. Each recipe is checkpointed independently."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,json,time,warnings,argparse,traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .core import code_hashes,now,digest,save,read,require,PLAN
from .specs import initial
from .walk import Sample

def init(folder,output):
    global DATA,OUT
    DATA=Sample.development(folder)
    OUT=Path(output)

def worker(spec):
    key=spec['id']
    require(key.replace('_','').isalnum(),'TRIAL_NAME')
    path=OUT/'trials'/(key+'.npy')
    meta=path.with_suffix('.json')
    if meta.exists():
        r=read(meta)
        require(r['spec']==spec,'MODIFIED_TRIAL')
        if r['status']=='OK':require(digest(path)==r['sha256'],'CHECKPOINT')
        return r
    a=time.perf_counter()
    r=dict(spec=spec,started=now())
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter('once')
        try:
            pred=DATA.simulate(spec)
            ix=(DATA.ix>=PLAN['oos_start'])
            require(np.isfinite(pred[ix]).all(),'COVERAGE')
            np.save(path,pred,allow_pickle=False)
            r.update(status='OK',sha256=digest(path),emitted=int(np.isfinite(pred[ix]).sum()))
        except Exception as e:
            r.update(status='ERROR',exception=type(e).__name__,reason=str(e)[:160],
                  trace=[f.name+':'+str(f.lineno) for f in traceback.extract_tb(e.__traceback__)[-6:]])
        r.update(seconds=time.perf_counter()-a,warnings=sorted({w.category.__name__ for w in events}))
    save(meta,r)
    return r

def plan(folder,out,specs,note):
    require(len({s['id'] for s in specs})==len(specs)>0,'DUPLICATE_ID')
    config=dict(protocol=PLAN['name'],data=digest(folder/'provenance.json'),sources=code_hashes(),specs=specs,note=note)
    path=out/'plan.json'
    if path.exists():
        old=read(path);old.pop('utc')
        require(config==old,'FROZEN_RECIPE_MISMATCH')
    else:
        out.mkdir(exist_ok=True,parents=True)
        (out/'trials').mkdir(exist_ok=False)
        save(path,dict(utc=now(),**config))

def train(folder,out,specs,note,jobs):
    plan(folder,out,specs,note)
    d=Sample.development(folder)
    for win,step in sorted({(s['window'],s['step']) for s in specs}):d.folds(win,step)
    pd.DataFrame(d.fold_log()).to_csv(out/'folds.csv',index=False)
    results=[]
    def record(it):
        for i,r in enumerate(it):
            results.append(r)
            if r['status']!='OK':print('FAIL',r['spec']['id'],r.get('exception'),r.get('reason'),flush=True)
            if (i+1)%10==0 or i+1==len(specs):
                print(now(),i+1,'/',len(specs),flush=True)
    if jobs<=1:
        init(folder,out);record(map(worker,specs))
    else:
        with ProcessPoolExecutor(jobs,initializer=init,initargs=(folder,out)) as pool:
            record(pool.map(worker,specs,chunksize=1))
    good=[r['spec']['id'] for r in results if r['status']=='OK']
    frame=pd.DataFrame({k:np.load(out/'trials'/(k+'.npy'),allow_pickle=False) for k in good},index=d.ix)
    frame.to_parquet(out/'scores.parquet')
    save(out/'receipt.json',dict(utc=now(),plan=digest(out/'plan.json'),trials=results,pred=digest(out/'scores.parquet')),replace=True)
    print('OK',len(good),'of',len(results))
    return frame

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--series',default='initial')
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--prior',type=Path,nargs='+')
    a=p.parse_args()
    if a.series=='initial':
        specs=initial();note='Pierwsza seria. Pełny zestaw kontroli, A1–A6, reprezentacje XLAB i osobne modele wzrostu oraz spadku. A7 i F5-01 powstają z zapisanych prognoz.'
    else:
        from .search import enumerate_trials
        specs,note=enumerate_trials(a.series,a.folder,a.prior)
    train(a.folder,a.output,specs,note,a.jobs)
if __name__=='__main__':main()

