"""Train at a single boundary. The query object has no realized test labels or terminal states."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from concurrent.futures import ProcessPoolExecutor
import json
import warnings
import numpy as np
import pandas as pd
from us500.core import require, read, now
from us500.board import legacy
from us500.pools import apply_pools
from us500.models import forecast
from us500.walk import Sample
from us500.selective import COVERAGE, sources
from scripts.fixed_data import train_sample, BOUNDARY, END, FENCE, PROTOCOL
from scripts.fixed_train import model_sig, MODES


class LockedSample(Sample):
    """Internal folds stop before 2025. All query rows share one final fit."""
    def __init__(self, past, features, issues):
        # A future calendar timestamp can exist for a missing 24-hour endpoint.
        # Only known outcomes can be used, and each must mature on the training tape.
        ok=past.y.loc[past.y.eligible,'end_ts']
        require(past.ix.max()<BOUNDARY and len(ok) and ok.notna().all() and ok.max()<FENCE, 'TRAINING_CUT')
        require(features.index.min()>=BOUNDARY and features.index.max()<=END and
                features.columns.equals(past.x.columns), 'QUERY_AXES')
        require(issues.index.equals(features.index) and not issues.isna().any()
                and issues.is_monotonic_increasing, 'ISSUE_CLOCK')
        self.past=past
        self.n=len(past.ix)
        self.q=np.arange(self.n,self.n+len(features))
        y=past.y[['issue','end_ts','ord','eligible','y','bps']].copy()
        y['end_ord']=past.end_ord
        ix=features.index
        empty=pd.DataFrame(index=ix)
        empty['issue']=issues
        empty['end_ts']=pd.Series(pd.NaT,index=ix,dtype=y.end_ts.dtype)
        empty['ord']=past.ord[-1]+1+np.arange(len(features))
        empty['end_ord']=empty['ord']
        empty['eligible']=False
        empty['y']=np.nan
        empty['bps']=np.nan
        y=pd.concat([y,empty[y.columns]])
        super().__init__(pd.concat([past.x,features]),y,np.r_[past.terminal,np.full(len(features),np.nan)])
        require(not self.labels[self.q].any() and np.isnan(self.sign[self.q]).all()
                and np.isnan(self.ret[self.q]).all() and np.isnan(self.terminal[self.q]).all(), 'TEST_TARGET')
        self.final_cache={}

    def outer(self,win=0):
        if win in self.final_cache:
            return self.final_cache[win]
        d=self.past
        ok=d.labels & np.isfinite(d.sign) & (d.sign!=0)
        ok&=(d.end_ord<self.ord[self.n]-PROTOCOL['embargo_sessions']) & (d.end_ts<self.issue[self.n])
        ok&=d.y.end_ts.notna().to_numpy() & (d.end_ts<FENCE.value)
        if win:
            ok&=d.ix>=BOUNDARY-pd.DateOffset(months=int(win))
        t=np.flatnonzero(ok)
        require(len(t)>=35 and t.max()<self.n-1 and d.ix[t].max()<BOUNDARY and
                self.end_ord[t].max()+1<self.ord[self.n] and self.end_ts[t].max()<self.issue[self.n],
                'BOUNDARY_EMBARGO')
        self.final_cache[win]=(t,self.q)
        return t,self.q

    def folds(self,win,step,start='2022-01-01',limit=None):
        require(start=='2022-01-01' and limit is None, 'NO_EXPANDING_TEST')
        return [*self.past.folds(win,step),self.outer(win)]

    def audit_times(self):
        for win,(t,q) in sorted(self.final_cache.items()):
            yield dict(window_months=int(win),n=len(t),first=self.ix[t[0]].date().isoformat(),
                       last=self.ix[t[-1]].date().isoformat(),last_label=self.y.end_ts.iloc[t].max(),
                       first_issue=self.y.issue.iloc[q].min(),last_issue=self.y.issue.iloc[q].max(),
                       queries=len(q),fits=1,embargo=int(self.ord[q].min()-1-self.end_ord[t].max()))


def issue(d,s):
    t,q=d.outer(s['window'])
    prediction=forecast(*d.frame(s,t,q))
    require(prediction.shape==(len(q),) and np.isfinite(prediction).all()
            and np.all((prediction>=0)&(prediction<=1)), 'INVALID_PREDICTIONS')
    return prediction


def train_rows(root,mode):
    reg=read(root/'training'/mode/'definitions.json')
    internal=pd.read_parquet(root/'training'/mode/'internal.parquet')
    require(internal.index.max()<BOUNDARY and internal.columns.is_unique,'TRAINING_PREDICTORS')
    return reg,internal


def stack(d,reg,internal,outer_values):
    cols=list(reg['base'])
    require(internal.index.equals(d.past.ix) and outer_values.index.equals(d.ix[d.q]) and
            cols==list(outer_values), 'PREDICTOR_ORDER')
    inputs=pd.concat([internal[cols],outer_values])
    inputs,base=legacy(d,inputs,reg['base'].copy())
    p,allreg,selections=apply_pools(d,inputs,base,reg['meta'],log=True)
    require(set(p)==set(internal)==set(allreg),'MODEL_KEYS')
    p=p[internal.columns]
    np.testing.assert_allclose(p.iloc[:d.n].values,internal.values,rtol=0,atol=1.e-10,equal_nan=True)
    selected=selections.loc[selections['first']>=str(BOUNDARY.date())]
    require((pd.to_datetime(selected.last_mature)<BOUNDARY).all() and
            selected.id.nunique()==len(selected)==180, 'OUTER_SELECTORS')
    require(np.isfinite(p.values[d.q]).all(), 'ALL_RAW_DAYS')
    return p,selected


def filtered(d,p,keys):
    require(len(keys)==len(set(keys))==29 and set(keys)<=set(p), 'FILTER_KEYS')
    accepted={}
    records=[]
    for key,kind,raw,yes,threshold in sources(d,p,keys):
        for j,c in enumerate(COVERAGE):
            if c==100 and kind!='strength':
                continue
            sid=f'{key}__{kind}_{c}'
            v=threshold[d.q,j]
            require(np.all(v==v[0]) and (c==100 or np.isfinite(v[0])), 'DYNAMIC_TEST_GATE')
            accepted[sid]=yes[d.q,j]
            records.append(dict(sid=sid,id=key,gate=kind,nominal=int(c),
                                threshold=v[0] if c!=100 else None))
    require(len(accepted)==1943, 'FILTER_GRID')
    return pd.DataFrame(accepted,index=d.ix[d.q]),pd.DataFrame(records)


def init_worker(folder,queries):
    global DATA
    DATA=LockedSample(train_sample(folder),*queries)


def eval_spec(s):
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter('once')
        try:
            values=issue(DATA,s)
            return values,sorted({w.category.__name__ for w in events}),None
        except Exception as exc:
            return None,[],type(exc).__name__+' '+str(exc)[:100]


def batches(root,queries,jobs):
    recipes={}
    for mode in MODES:
        registry=read(root/'training'/mode/'definitions.json')['base']
        for s in registry.values():
            recipes.setdefault(model_sig(s,training=False),s)
    results={}
    records=[]
    with ProcessPoolExecutor(jobs,initializer=init_worker,initargs=(root,queries)) as pool:
        for i,(signature,(p,notes,err)) in enumerate(zip(recipes,pool.map(eval_spec,recipes.values(),chunksize=2),strict=True)):
            if err:
                raise ValueError('FORECAST_ERROR '+recipes[signature]['id']+' '+err)
            results[signature]=p
            records.append(dict(key=recipes[signature]['id'],window=recipes[signature]['window'],
                                warnings='|'.join(notes),status='OK'))
            if (i+1)%500==0:
                print(now(),'locked readouts',i+1,'/',len(recipes),flush=True)
    return results,pd.DataFrame(records)
