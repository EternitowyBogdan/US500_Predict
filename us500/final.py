"""One final evaluation under the frozen recipe. No adaptive trial generation is available here."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .core import PLAN,SEAL,now,read,save,digest,require,devbars,read_bars,schedule
from .lock import verify,fit_portable,verify_files
from .prepare import assemble,store
from .walk import Sample
from .replay import compare
from .checks import success
from .metrics import hit
from .portable import attribution
from . import evaluate,selective,economics,horizons

def paired_features(raw,before,target):
    s=schedule(raw.index.min(),raw.index.max())
    d,r=assemble(raw,s)
    require(before.ix.equals(d.ix[d.ix<'2026-01-01']),'SPLIT_KEY')
    np.testing.assert_allclose(d.x.loc[before.ix].values,before.x.values,equal_nan=True,atol=1.e-7,rtol=1e-8)
    np.testing.assert_equal(before.sign,d.sign[:len(before.ix)])
    require(before.names==d.names,'FEATURE_ORDER')
    proof=compare(raw,d)
    return d,r,proof

def selective_test(d,p,lab,out,picks):
    dev=lab/'research/selective'
    start=read(dev/'plan.json')
    z,flags,raw,thresholds=selective.frontier(d,p,start['keys'],test=True,specs=set(picks.values()))
    old=pd.read_parquet(dev/'decisions.parquet')
    require(flags.loc[old.index].equals(old),'SELECTIVE_HISTORY')
    out.mkdir(exist_ok=False,parents=True)
    z.to_csv(out/'frontier.csv')
    flags.to_parquet(out/'decisions.parquet')
    pd.DataFrame(raw,index=d.ix).to_parquet(out/'ranking.parquet')
    pd.DataFrame(thresholds,index=d.ix).to_parquet(out/'thresholds.parquet')
    report=[]
    for group,key in picks.items():
        a=z.loc[key];goal,floor=selective.GOALS[group]
        report.append(dict(test=group,sid=key,min_coverage=floor,min_conditional=goal,
             coverage_ok=bool(a.coverage>=floor),observed=bool(a.coverage>=floor and a.selective>=goal),
             conditional_lb=bool(a.coverage>=floor and a.cond_lo>=goal),**a.to_dict()))
    pd.DataFrame(report).to_csv(out/'frozen.csv',index=False)
    save(out/'receipt.json',dict(utc=now(),checks={p.name:digest(p) for p in out.iterdir() if p.is_file()}))

def open_final(lab,jobs=3):
    require(not (lab/'opened.json').exists() and not (lab/'test').exists(),'ALREADY_OPENED')
    plan=verify(lab)
    chosen=plan['champions']['primary']
    dev=Sample.development(lab/'stage')
    target=lab/'test'
    target.mkdir(exist_ok=False)
    save(lab/'opened.json',dict(utc=now(),manifest=digest(lab/'freeze.json'),purpose='SINGLE_TEMPORAL_TEST'))
    first=devbars(lab/'data')
    last=read_bars(lab/'data/sealed/M1.parquet')
    require(last.index.min()>=SEAL and first.index.max()<SEAL and last.index.max()<pd.Timestamp(PLAN['last_day'],tz='UTC')+pd.Timedelta(days=1),'OUTSIDE_RANGE')
    raw=pd.concat([first,last])
    del first,last
    print(now(),'FINAL INPUT',len(raw),flush=True)
    d,r,proof=paired_features(raw,dev,target)
    store(target/'stage',d,r,digest(lab/'data/audit.json'),extra=proof)
    del dev
    reference=lab/'research/development'
    p,stats=evaluate.run(d,target/'stage',reference,target/'forward',jobs=jobs)
    sel=(d.ix>='2026-01-01')&d.labels
    audit=success(d.sign[sel],p[chosen].to_numpy()[sel],{k:p[k].to_numpy()[sel] for k in ['UP','HIST','A5']},d.ord[sel])
    save(target/'inference.json',audit)
    print(now(),'FROZEN PRIMARY',chosen,stats.loc[chosen,['n','hits','acc','balanced','lo','hi','p_joint']].to_dict(),flush=True)
    reg=read(reference/'specs.json')
    coef=fit_portable(target/'champion.json',d,p,reg,chosen)
    z,local=attribution(d,reg,chosen,coef,p[chosen],start=PLAN['holdout_start'],stop=PLAN['last_day'])
    z.to_csv(target/'feature_importance.csv',index=False)
    local.to_parquet(target/'local.parquet')
    selective_test(d,p,lab,target/'selective',plan['selective_picks'])
    print(now(),'OTHER HORIZONS',flush=True)
    horizons.run(raw,d,target/'horizons',prior=lab/'horizons')
    economics.run(raw,d,p,plan['risk_models'],lab/'fx.csv',lab/'spy.csv',target/'risk',final=True)
    save(target/'receipt.json',dict(utc=now(),manifest=digest(lab/'freeze.json'),released=digest(lab/'opened.json'),
       hashes={f.relative_to(target).as_posix():digest(f) for f in target.rglob('*') if f.is_file()}))
    print('FINAL COMPLETE',digest(target/'receipt.json'),flush=True)

if __name__=='__main__':
    open_final(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 3)

