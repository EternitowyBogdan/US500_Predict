"""One-pass preparation. No final evaluation without opening a separate locked job."""
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .core import PLAN,SEAL,ONE,now,read,save,devbars,digest,code_hashes,schedule,require
from .feature import produce
from .history import example_labels
from .sequence import path_statistics
from .alignment import aligned
from .extremes import extremes
from .checks import independent_labels
from .walk import Sample

def assemble(d,s):
    z,t,r=produce(d,s)
    seq=path_statistics(d,s)
    a=aligned(d,s)
    p=extremes(d,s)
    for key,tag,frame in [('clock0','PD19',a),('pot240q900','E11',p),('pastwave0','S17',p)]:
        u=frame.filter(regex='^'+key+'_').values
        v=z.filter(regex='^'+tag+'_').values
        ok=np.isfinite(v).all(1)
        require(ok.sum()>=20,'HISTORY_'+tag)
        np.testing.assert_allclose(u[ok],v[ok],rtol=1e-8,atol=1e-7)
    for c in ('resol4_0','resol8_0','clock0_0'):
        require(a[c].count()>len(s)*.25,'INSUFFICIENT_PREOPEN_HISTORY')
    labels=example_labels(d,s)
    np.testing.assert_equal(independent_labels(d,s).values,labels.y.values)
    features=pd.concat([z,seq,a,p],axis=1).replace([np.inf,-np.inf],np.nan)
    return Sample(features,labels,t.to_numpy(float)),r

def store(stage,d,r,sha,extra=None):
    stage.mkdir(exist_ok=False,parents=True)
    data={'features':d.x,'labels':d.y,'daily':r,
        'terminal':pd.DataFrame({'terminal':d.terminal},index=d.ix)}
    for nm,x in data.items():x.to_parquet(stage/(nm+'.parquet'))
    qc=pd.DataFrame({'count':d.x.count(),'unique':d.x.nunique(),'missing_rate':d.x.isna().mean()})
    qc.to_csv(stage/'fields.csv',index_label='feature')
    save(stage/'provenance.json',dict(version=PLAN['name'],inputs=sha,utc=now(),
        features=code_hashes(),hashes={p.name:digest(p) for p in stage.glob('*.parquet')},extra=extra))
    print('SHAPE',d.x.shape,'NO DATA',int((qc['count']==0).sum()),'CONSTANT',int((qc.unique<=1).sum()),flush=True)

def development(root,stage):
    raw=devbars(root)
    require(not stage.exists(),'EXISTING_STAGE')
    s=schedule(raw.index.min(),raw.index.max())
    print('TRAINING INPUT',len(raw),len(s),flush=True)
    d,r=assemble(raw,s)
    require(d.ix.max()<SEAL.tz_localize(None),'SPLIT')
    store(stage,d,r,digest(root/'development/M1.parquet'))
    return d

def check_overlap(root,reference,output):
    # This optional comparison never changes prices. Both sides are restricted to development.
    main=devbars(root);control=devbars(reference)
    fields=['a_open','b_open','a_close','b_close','a_high','a_low','b_high','b_low']
    ix=main.index.intersection(control.index)
    require(len(ix)>2000,'TOO_LITTLE_OVERLAP')
    ae=np.abs(main.loc[ix,fields]-control.loc[ix,fields])
    x=(main.b_close+main.a_close)*.5
    y=(control.b_close+control.a_close)*.5
    def changes(m):
        return np.log(m).diff().where(m.index.to_series().diff().eq(ONE)).dropna()
    a=changes(x);b=changes(y)
    r={}
    for lag in (-60,-5,-1,0,1,5,60):
        shared=(b.index+lag*ONE).intersection(a.index)
        r[str(lag)]=dict(n=len(shared),r=float(np.corrcoef(a.loc[shared],b.loc[shared-lag*ONE])[0,1]))
    report=dict(paired=len(ix),start=ix[0],end=ix[-1],
         primary=digest(root/'development/M1.parquet'),reference=digest(reference/'development/M1.parquet'),
         match=(ae<=1e-6).mean().to_dict(),mean_error=ae.mean().to_dict(),shift=r)
    save(output,report)
    print('CHECK_CLOCK',len(ix),report['match'],r,flush=True)
    require(r['0']['r']>.94 and r['0']['r']==max(t['r'] for t in r.values()),'UNVERIFIED_TIMESTAMP')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('stage',type=Path)
    p.add_argument('--compare',type=Path)
    opts=p.parse_args()
    if opts.compare:check_overlap(opts.root,opts.compare,opts.root/'same_source.json')
    development(opts.root,opts.stage)

