"""One-way separation between development, frozen choices, and final evaluation."""
from pathlib import Path
import math,sys,platform
from importlib.metadata import version,PackageNotFoundError
import numpy as np
import pandas as pd
from .core import PLAN,ROOT,SEAL,now,save,read,require,digest,code_hashes
from .walk import Sample
from .portable import roots,legal,replay,attribution
from .forecast import hashed,version as payload
from .replay import compact
from .metrics import hit,stats
from .checks import success

def env():
    versions={}
    for name in ['numpy','pandas','duckdb','pyarrow','exchange-calendars','scikit-learn','scipy',
                 'hmmlearn','lightgbm','catboost','xgboost-cpu','xgboost','PyWavelets','pytest']:
        try:versions[name]=version(name)
        except PackageNotFoundError:pass
    return dict(python=platform.python_version(),system=platform.system(),machine=platform.machine(),packages=versions)

def verify_files(root,hashes):
    for name,h in hashes.items():require(digest(root/name)==h,'HASH_MISMATCH '+name)

def select(board,risk,sel):
    # The score is specified in metrics.score_array. Exact ties favour a single simple readout.
    result=board[board.coverage==1.].copy()
    require(len(result)==len(board),'MISSING_FORECAST')
    result['complexity']=np.select([result.algo=='rule',result.algo.isin(['ridge_logit','state','structured'])],[0,1],2)
    order=result.sort_values(['utility','acc','complexity'],ascending=[False,False,True],kind='stable')
    first=order.index[0]
    cost=risk[(risk['case']=='base')&(risk.status=='SCENARIO')&(risk.trades>=100)&(risk.halted==False)]
    fast=result[(result.seconds>0)&(result.series!='meta')&(result.family!='Baza')&(result.acc>=result.loc['UP','acc'])]
    return dict(primary=first,best_acc=order.acc.idxmax(),balanced=order.balanced.idxmax(),
        brier=order.brier.idxmin(),ece=order.ece.idxmin(),
        robustness=order.sort_values(['worst','dispersion'],ascending=[False,True]).index[0],
        economic=cost.sort_values('ret',ascending=False,kind='stable').iloc[0].id if len(cost) else None,
        fast=fast.seconds.idxmin() if len(fast) else None,selective=sel)

def fit_portable(out,d,p,specs,key):
    pred,coeff=replay(d,specs,key,p[key])
    version_id=hashed([key,specs[key],str(d.ix[-1].date())])[:16]
    fv=hashed({k:v for k,v in code_hashes().items() if k.endswith(('replay.py','portable.py','extremes.py','alignment.py'))})
    package=payload(version_id,key,specs,coeff,fv)
    save(out,package)
    return coeff

def prepare(lab,out):
    d=Sample.development(lab/'stage')
    risk=pd.read_csv(lab/'risk/performance.csv')
    meta=lab/'research/development'
    sel=lab/'research/selective'
    registry=read(meta/'specs.json')
    p=pd.read_parquet(meta/'OOF.parquet')
    rank=pd.read_csv(meta/'leaderboard.csv',index_col=0)
    picks=select(rank,risk,read(sel/'chosen.json'))
    transfer=lab/'transfer.json'
    if transfer.exists():
        picks['local_rank_leader']=picks['primary']
        picks['primary']=read(transfer)['primary']
    key=picks['primary']
    require(key in rank.index and (key==rank.index[0] or transfer.exists()),'TIE_REVIEW')
    # Serialization uses an independently implemented transparent readout.
    require(legal(registry,key),'ADD_INDEPENDENT_REPLAY_BEFORE_FINAL')
    out.mkdir(exist_ok=False,parents=True)
    coef=fit_portable(out/'champion.json',d,p,registry,key)
    features,local=attribution(d,registry,key,coef,p[key])
    features.to_csv(out/'feature_importance.csv',index=False)
    local.to_parquet(out/'local.parquet')
    k=roots(registry,key)[0]
    challengers=list(dict.fromkeys([k,'GPX_2_0001','MEM_01_3_2','E11','PD19','S17','D22','S24']))
    for name in challengers:
        if legal(registry,name) and name!=key:
            fit_portable(out/('challenger_'+name+'.json'),d,p,registry,name)
    ix=(d.ix>='2023')&d.labels
    tests=success(d.sign[ix],p[key].to_numpy()[ix],{k:p[k].to_numpy()[ix] for k in ['UP','HIST','A5']},d.ord[ix])
    save(out/'development_inference.json',tests)
    save(out/'choices.json',picks)
    return picks

def dependencies(lab):
    files=['data/audit.json','data/development/M1.parquet','data/sealed/M1.parquet',
        'data/development/calendar.csv','data/sealed/calendar.csv','data/development/RTH/status.json',
        'data/sealed/RTH/status.json','fx.csv','fx.json','spy.csv','spy.json',
        'prefix.json','stage/provenance.json','research/development/receipt.json',
        'research/selective/plan.json','research/selective/chosen.json','research/selective/decisions.parquet',
        'research/selective/frontier.csv','risk/receipt.json','controls/receipt.json','horizons/receipt.json','rehearsal/receipt.json']
    if (lab/'transfer.json').exists():files.append('transfer.json')
    if (lab/'replication/design.json').is_file():
        files+=['replication/design.json','replication/dev_precheck.parquet']
    for path in (lab/'locked').iterdir():
        if path.is_file():files.append(path.relative_to(lab).as_posix())
    for folder,field in [('stage','hashes'),('research/development','files'),('risk','hashes'),('controls','checks'),
                ('horizons','checks'),('rehearsal','hashes')]:
        record='provenance.json' if folder=='stage' else 'receipt.json'
        root=lab/folder
        m=read(root/record)
        verify_files(root,m[field])
        files.extend([folder+'/'+f for f in m[field]])
    base=read(lab/'research/development/plan.json')['base']
    for name,h in base.items():
        folder=lab/'research'/name
        note=read(folder/'receipt.json')
        require(digest(folder/'receipt.json')==h and digest(folder/'plan.json')==note['plan'] and
                digest(folder/'scores.parquet')==note['pred'],'ORIGIN_'+name)
        files+=[f'research/{name}/{file}' for file in ('receipt.json','plan.json','scores.parquet')]
    data=read(lab/'data/audit.json')
    for split in ('development','sealed'):
        require(data['split'][split]['sha256']==digest(lab/'data'/split/'M1.parquet'),'RAW_'+split)
    require(digest(lab/'fx.csv')==read(lab/'fx.json')['sha'],'FX_MODIFIED')
    require(digest(lab/'spy.csv')==read(lab/'spy.json')['hash'],'PROXY_MODIFIED')
    return {f:digest(lab/f) for f in sorted(set(files))}

def freeze(lab):
    dest=lab/'freeze.json'
    require(not dest.exists() and not (lab/'opened.json').exists(),'FROZEN')
    require(read(lab/'controls/audit.json')['status']=='MATCH','CONTROL_DID_NOT_PASS')
    require(read(lab/'rehearsal/audit.json')['directions_changed']==0,'REHEARSAL_FAILED')
    require(read(lab/'prefix.json')['missing_disagreements']==0,'LOOKAHEAD_DETECTED')
    if not (lab/'locked').exists():picks=prepare(lab,lab/'locked')
    else:picks=read(lab/'locked/choices.json')
    recorded=dependencies(lab)
    meta=lab/'research/development'
    recipe=read(meta/'specs.json')
    n=len(recipe)
    require(n<=4096,'BUDGET')
    chosen=picks['primary']
    if (lab/'transfer.json').exists():
        plan0=read(lab/'transfer.json')
        require(plan0['code']==code_hashes() and chosen==plan0['primary'] and plan0['models']==n and
            plan0['selective']==read(lab/'research/selective/chosen.json') and
            plan0['horizons']==read(lab/'horizons/picks.json') and
            plan0['risk']==read(lab/'risk/design.json')['models'],'TRANSFER_DECISIONS')
    else:require(chosen==pd.read_csv(meta/'leaderboard.csv',index_col=0).index[0],'FROZEN_RULE')
    plan=dict(timestamp_utc=now(),protocol=PLAN,code=code_hashes(),environment=env(),evidence=recorded,
         models=n,champions=picks,primary_recipe=recipe[chosen],
         components=read(lab/'locked/champion.json')['registry'],
         selective_picks=read(lab/'research/selective/chosen.json'),other_horizons=read(lab/'horizons/picks.json'),
         risk_models=read(lab/'risk/design.json')['models'],daily_threshold=.5,flat_hit=0,
         test='All temporal forecasts under frozen rules. Exactly one primary champion, all other results descriptive.',
         contamination='Earlier experiments across related instruments included dates in 2026.',
         primary_success='Observed >=.75. Separately all three paired block intervals >0 and lower 95% bound >=.75.',
         lock='LOCAL_SHA256_NO_SIGNATURE')
    save(dest,plan)
    (lab/'freeze.sha256').open('x').write(digest(dest)+'  freeze.json\n')
    print('FROZEN',chosen,n,digest(dest))
    return plan

def verify(lab,check_code=True):
    sha=digest(lab/'freeze.json')
    require(sha==(lab/'freeze.sha256').read_text().split()[0],'MANIFEST_CHANGED')
    plan=read(lab/'freeze.json')
    require(PLAN==plan['protocol'],'PROTOCOL_CHANGED')
    verify_files(lab,plan['evidence'])
    if check_code:verify_files(ROOT,plan['code'])
    return plan

if __name__=='__main__':
    freeze(Path(sys.argv[1]))

