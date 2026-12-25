"""Reproduce the fixed 2020–24 → 2025–26 study locally. Never update an existing experiment."""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path


def commands(inputs,root,output,jobs):
    if jobs not in (1,2,3,4):
        raise ValueError('JOBS')
    if not (inputs/'legacy_slots.json').is_file() or not (inputs/'quotes').is_dir():
        raise ValueError('WYMAGANY_PRYWATNY_PAKIET_WEJSCIOWY')
    if root.exists() or output.exists() or root==output:
        raise FileExistsError('UŻYJ_NOWEGO_KATALOGU')
    both=[str(inputs),str(root)]
    path=[str(root)]
    workers=['--jobs',str(jobs)]
    return [
        ('fixed_data',both),('fixed_guard',path),('fixed_train',both+workers),
        ('fixed_targets',path),('fixed_intraday',path+workers),
        ('fixed_experiment',['freeze']+both),('fixed_experiment',['predict']+both+workers),
        ('fixed_guard',path+['--test']),('fixed_experiment',['independent']+both),
        ('fixed_experiment',['replay']+both+workers),('fixed_metrics',path+workers),
        ('fixed_cash',both+workers),('fixed_verify',both+[str(root/'audit_cash.json')]),
        ('fixed_db',path+[str(root/'US500.duckdb')]),('fixed_view',path+[str(output)])]


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('run',type=Path)
    a.add_argument('output',type=Path)
    a.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    args=a.parse_args()
    steps=commands(args.inputs.resolve(),args.run.resolve(),args.output.resolve(),args.jobs)
    env=os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    env['PYTHONUTF8']='1'
    for i,(name,opts) in enumerate(steps,start=1):
        print(f'[{i}/{len(steps)}] {name}',flush=True)
        subprocess.run([sys.executable,'-u','-m','scripts.'+name,*opts],
                       cwd=Path(__file__).resolve().parents[1],check=True,env=env)
    print('Gotowe',args.output/'US500_test_2025_2026.html')


if __name__=='__main__':
    main()
