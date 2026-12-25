"""Versioned development runner. Executes all cases; early profit is never a stopping criterion."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
import sys,argparse,subprocess
from pathlib import Path
import pandas as pd
from .core import PLAN,ROOT,now,save,read,require,digest,code_hashes
from .specs import initial
from .search import enumerate_trials
from .walk import Sample
from .train import train
from .rounds import run as gp_loop
from .board import collect

STAGES=dict(zip('ABCDEFGHIJKLMN',('initial','memory','linear','trees','statistics','regimes',
    'timing','random','evolution','sequence','robust','alignment','extremes','adapt')))
SELECT_KEYS=['GPX_2_0001','C_16_magnitude_12','GPX_0_0896','POT_33_3','CLK_07_2',
             'N_first_0_3_halving','P_anchors_0_median','N_sobol_12_1_top7']

def child(module,*args):
    subprocess.run([sys.executable,'-m','us500.'+module,*[str(x) for x in args]],cwd=ROOT,check=True)

def development(stage,out,jobs=3):
    stage=Path(stage).resolve();out=Path(out).resolve()
    d=Sample.development(stage)
    stores=[]
    out.mkdir(exist_ok=True,parents=True)
    mark=out/'start.json'
    if not mark.exists():
        save(mark,dict(utc=now(),project=PLAN,code=code_hashes(),sha=digest(stage/'provenance.json'),jobs=jobs))
    require(read(mark)['sha']==digest(stage/'provenance.json'),'INPUT_CHANGED')
    for label,name in STAGES.items():
        dest=out/('run'+label)
        print(now(),'SERIES',label,name,flush=True)
        if name=='initial':
            specs=initial()
            note='Modele A, XLAB i F5 oraz kontrole. Dwa dodatkowe zespoły powstają z ich wcześniejszych prognoz.'
        else:
            specs,note=enumerate_trials(name,stage,stores)
        if not (dest/'receipt.json').exists():
            train(stage,dest,specs,note,jobs)
        else:
            require(read(dest/'plan.json')['specs']==specs,'CONFIG_CHANGED')
        done=read(dest/'receipt.json')
        require(all(t['status']=='OK' for t in done['trials']),'INSPECT_FAILURES_'+label)
        require(done['pred']==digest(dest/'scores.parquet'),'PREDICTIONS_DAMAGED')
        if label=='A':
            p,_=collect(d,[dest])
            mask=(d.ix>=PLAN['oos_start'])&d.labels
            from .metrics import hit
            print('BASELINES',dict(zip(p.columns[:20],hit(d.sign[mask],p.loc[mask].values[:,:20]).mean(0).round(4).tolist())),flush=True)
        stores.append(dest)
    stores.extend(gp_loop(stage,out/'runO',jobs))
    from .ablate import ablations
    dest=out/'runP'
    specs,note=ablations()
    if not (dest/'receipt.json').exists():train(stage,dest,specs,note,jobs)
    require(read(dest/'plan.json')['specs']==specs and all(r['status']=='OK' for r in read(dest/'receipt.json')['trials']),'ABLATIONS')
    stores.append(dest)
    board=out/'development'
    if not (board/'receipt.json').exists():
        child('pools',stage,board,*stores)
    protect=read(board/'receipt.json')
    require(all(digest(board/f)==h for f,h in protect['files'].items()),'BAD_BOARD')
    table=pd.read_csv(board/'leaderboard.csv',index_col=0)
    keys=list(dict.fromkeys(SELECT_KEYS+[table.index[0],table.acc.idxmax(),table.balanced.idxmax(),table.brier.idxmin()]))
    sel=out/'selective'
    if not (sel/'chosen.json').exists():child('selective',stage,board,sel,*keys)
    receipt=out/'end.json'
    if not receipt.exists():save(receipt,dict(utc=now(),source=digest(mark),n=len(table),
        series=[s.name for s in stores],evidence=digest(board/'receipt.json'),selection=digest(sel/'frontier.csv')))
    print('DEVELOPMENT COMPLETE',len(table),table.index[0],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    development(args.stage,args.out,args.jobs)

