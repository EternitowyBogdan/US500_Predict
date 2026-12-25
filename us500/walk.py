"""Forward-chaining folds. Feature values of future rows never enter a fit."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from .core import SEAL,PLAN,SEED,require,digest,read
from .models import forecast
from .specs import columns

@dataclass
class Sample:
    x:pd.DataFrame
    y:pd.DataFrame
    terminal:np.ndarray
    def __post_init__(self):
        require(self.x.index.equals(self.y.index) and self.y.index.is_unique and self.y.index.is_monotonic_increasing,'SESSION_KEYS')
        require(self.x.columns.is_unique and len(self.terminal)==len(self.x),'FEATURE_KEYS')
        self.ix=self.x.index
        self.sign=self.y.y.to_numpy(float)
        self.ret=self.y.bps.to_numpy(float)
        self.labels=self.y.eligible.to_numpy(bool)
        self.ord=self.y.ord.to_numpy(int)
        self.end_ord=self.y.end_ord.to_numpy(int) if 'end_ord' in self.y else self.ord.copy()
        self.end_ts=self.y.end_ts.array.asi8
        self.issue=self.y.issue.array.asi8
        self.names=list(self.x)
        self.mat=self.x.to_numpy(dtype=float)
        self._split={}
        self._cols={}

    @classmethod
    def development(cls,folder):
        folder=Path(folder)
        info=read(folder/'provenance.json')
        for k,h in info['hashes'].items():
            require(h==digest(folder/k),'DATA_SHA')
        ob=cls(pd.read_parquet(folder/'features.parquet'),pd.read_parquet(folder/'labels.parquet'),
            pd.read_parquet(folder/'terminal.parquet').terminal.to_numpy(float))
        require(ob.ix.max()<SEAL.tz_localize(None) and ob.y.end_ts.dropna().max()<SEAL,'DEVELOPMENT_ONLY')
        return ob

    def fields(self,group):
        if group not in self._cols:
            keys=columns(group,self.names)
            ii=self.x.columns.get_indexer(keys)
            require((ii>=0).all() and len(ii),'FEATURE_SET '+group)
            self._cols[group]=ii,keys
        return self._cols[group]

    def folds(self,win,step,start='2022-01-01',limit=None):
        key=win,step,str(start),str(limit)
        if key in self._split:return self._split[key]
        require(step in (1,3),'STEP')
        take=self.ix>=pd.Timestamp(start)
        if limit is not None:take&=self.ix<=pd.Timestamp(limit)
        dates=self.ix[take]
        periods=dates.to_period('M' if step==1 else 'Q')
        folds=[]
        for tag in periods.unique():
            q=np.flatnonzero(take)[periods==tag]
            mature=(self.end_ord<self.ord[q[0]]-PLAN['embargo_sessions'])&(self.end_ts<self.issue[q[0]])
            train=mature&self.labels&np.isfinite(self.sign)&(self.sign!=0)
            if win:train&=self.ix>=tag.start_time-pd.DateOffset(months=win)
            t=np.flatnonzero(train)
            if len(t)<35:
                require(self.ix[q[0]]<pd.Timestamp('2023-01-01'),'INSUFFICIENT_WARMUP')
                continue
            require(t[-1]<q[0] and self.end_ord[t].max()+1<self.ord[q].min() and
                    self.end_ts[t].max()<self.issue[q].min(),'FUTURE_LABEL')
            folds.append((t,q))
        require(len(folds)>0,'NO_FOLDS')
        self._split[key]=folds
        return folds

    def frame(self,spec,t,q):
        ii,names=self.fields(spec['group'])
        a=self.mat[np.ix_(t,ii)]
        b=self.mat[np.ix_(q,ii)]
        ctx=None
        if spec.get('uses_context',False):
            jj,_=self.fields('gates')
            ctx=(self.mat[np.ix_(t,jj)],self.mat[np.ix_(q,jj)])
        return (spec,a,(self.sign[t]>0).astype(float),b,names,self.ord[t],self.ord[q],
                self.terminal[t],self.ret[t],ctx)

    def simulate(self,spec,start='2022-01-01',limit=None,only_last=False):
        result=np.full(len(self.ix),np.nan)
        folds=self.folds(spec['window'],spec['step'],start,limit)
        if only_last:folds=folds[-1:]
        for t,q in folds:
            raw=forecast(*self.frame(spec,t,q))
            require(raw.shape==(len(q),) and np.isfinite(raw).all() and
                np.min(raw)>=0 and np.max(raw)<=1,'INVALID_FORECAST')
            result[q]=raw
        return result

    def fold_log(self):
        for (window,step,first,last),folds in sorted(self._split.items()):
            for t,q in folds:
                yield dict(window=window,step=step,first_eval=first,last_eval=last,n=len(t),test_n=len(q),
                           train_start=str(self.ix[t[0]].date()),train_last=str(self.ix[t[-1]].date()),
                           last_target=self.y.end_ts.iloc[t].max(),first_issue=self.y.issue.iloc[q].min(),
                           test_first=str(self.ix[q[0]].date()),test_last=str(self.ix[q[-1]].date()),
                           embargo=int(self.ord[q].min()-1-self.end_ord[t].max()))

