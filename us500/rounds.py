"""Bayesian development loop with registered, reusable GP batches. Never accepts sealed inputs."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from .adaptive import gp_proposals
from .train import train
from .board import collect,summarize
from .walk import Sample
from .core import require,save,read,now,digest
BATCHES=6

def run(stage,path,jobs=3):
    previous=None;reg={};prior=[]
    d=Sample.development(stage)
    total=0
    for i in range(BATCHES):
        specs=gp_proposals(i,previous,reg)
        name=path.with_name(path.name+str(i))
        prev_hash='Sobol' if not prior else digest(prior[-1]/'development.csv')
        if not (name/'receipt.json').exists():
            train(stage,name,specs,'Etap GP '+str(i+1)+' z 6. Polepszenie oczekiwane dla funkcji wyboru. Wejście '+prev_hash,jobs)
        else:
            require(read(name/'plan.json')['specs']==specs,'GP_HISTORY')
        prior.append(name)
        total+=len(specs)
        pp,reg=collect(d,prior)
        require(len(pp.columns)==total,'FAILED_GP_TRIAL')
        previous=summarize(d,pp,reg,b=500)
        file=name/'development.csv'
        if not file.exists():previous.to_csv(file)
        else:np.testing.assert_allclose(previous.utility,pd.read_csv(file,index_col=0).loc[previous.index,'utility'],atol=1e-10)
        print('GP ROUND',i,total,previous.acc.max(),previous.utility.max(),flush=True)
    return prior

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 3)

