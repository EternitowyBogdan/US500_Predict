"""Re-estimate an existing experiment on another history, without choosing a new champion.
Only numeric rule parameters are accepted. No download, pickle or execution of data.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import sys,re
import pandas as pd
from .core import PLAN,now,save,read,require,digest,code_hashes
from .walk import Sample
from .train import train
from .research import child
from .pools import nested_specs,calibration_specs

def package(lab,dest):
    """Fixed recipe without market prices, feature observations or fitted coefficients."""
    research=lab/'research'
    m=read(research/'development/plan.json')
    specs=[]
    for group in m['base']:
        p=read(research/group/'plan.json')
        specs.append(dict(group=group,design=p['specs'],hypothesis=p['note']))
    selection=read(research/'selective/plan.json')
    save(dest,dict(version=1,protocol=PLAN,primary=read(lab/'locked/choices.json')['primary'],
        cohorts=specs,meta=m['meta'],selective_models=selection['keys'],
        selective=read(research/'selective/chosen.json'),horizons=read(lab/'horizons/picks.json'),
        risk=read(lab/'risk/design.json')['models'],source_plan=digest(research/'development/plan.json'),
        number=len(read(research/'development/specs.json'))))

def verify_recipe(r):
    require(r['protocol']==PLAN and r['version']==1,'INCOMPATIBLE_PLAN')
    require(nested_specs()+calibration_specs()==r['meta'],'META_CHANGED')
    groups=[t['group'] for t in r['cohorts']]
    require(len(groups)==len(set(groups)) and all(re.fullmatch(r'(?:tk|run)[A-P][0-9]?',v) for v in groups),'BAD_SERIES')
    ids=[v['id'] for t in r['cohorts'] for v in t['design']]+[s['id'] for s in r['meta']]+['A7','F501']
    require(len(ids)==len(set(ids))==r['number']<=4096 and
            all(re.fullmatch('[a-zA-Z0-9_]+',v) for v in ids),'BUDGET')
    require(r['primary'] in ids and set(r['risk']+r['selective_models'])<=set(ids),'BAD_DESIGN')
    return True

def bind(lab,recipe):
    r=read(recipe)
    verify_recipe(r)
    note=lab/'transfer.json'
    if note.exists():
        require(read(note)['recipe']==digest(recipe),'DIFFERENT_RECIPE')
    else:
        require(not any((lab/k).exists() for k in ('research','stage','locked','freeze.json','test','opened.json')),'PRECOMMIT_FIRST')
        save(note,dict(utc=now(),recipe=digest(recipe),source_plan=r['source_plan'],primary=r['primary'],
                selective=r['selective'],horizons=r['horizons'],models=r['number'],risk=r['risk'],code=code_hashes()))
    return r

def develop(lab,recipe,jobs):
    obj=bind(lab,recipe)
    require(not (lab/'opened.json').exists(),'SEALED_OR_OPENED')
    require(code_hashes()==read(lab/'transfer.json')['code'],'CODE_CHANGED')
    stage=lab/'stage'
    Sample.development(stage)
    root=lab/'research'
    runs=[]
    for record in obj['cohorts']:
        path=root/record['group']
        print(now(),'REPLAY',record['group'],flush=True)
        if not (path/'receipt.json').exists():
            train(stage,path,record['design'],record['hypothesis'],jobs)
        r=read(path/'receipt.json')
        require(read(path/'plan.json')['specs']==record['design'] and r['pred']==digest(path/'scores.parquet')
            and len(r['trials'])==len(record['design']) and all(a['status']=='OK' for a in r['trials']),'TRIAL_FAILURE')
        runs.append(path)
    meta=root/'development'
    if not (meta/'receipt.json').exists():child('pools',stage,meta,*runs)
    rank=pd.read_csv(meta/'leaderboard.csv',index_col=0)
    require(len(rank)==obj['number'] and obj['primary'] in rank.index,'RECIPE_MISMATCH')
    if not (root/'selective/chosen.json').exists():child('selective',stage,meta,root/'selective',*obj['selective_models'])
    require(read(root/'selective/chosen.json')==obj['selective'],'SELECTIVE_TRANSFER')
    print(now(),'REGISTERED PRIMARY',obj['primary'],'LOCAL DESCRIPTIVE RANK',rank.index.get_loc(obj['primary'])+1,flush=True)

if __name__=='__main__':
    a,b=map(lambda x:Path(x).resolve(),sys.argv[2:4])
    if sys.argv[1]=='package':package(a,b)
    elif sys.argv[1]=='run':develop(a,b,int(sys.argv[4]) if len(sys.argv)>4 else 3)
    else:raise ValueError('package / run')
