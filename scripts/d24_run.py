"""Offline driver for the daily US500 price study and the matched I60 benchmark.

Run from the project directory with Python 3.12:
    python -m scripts.d24_run inputs work_day26 --jobs 3
The owner-supplied data and frozen training artifacts belong in inputs. Reuse an
existing work directory only with the same code, dependencies and source files.
"""
from __future__ import annotations

import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse
from pathlib import Path
import shutil
import sys
import tempfile
from importlib.metadata import version

from scripts import (d24_core as core, d24_resub, d24_prefix, d24_features, d24_source, d24_open,
                     d24_wave, d24_pool, d24_levels, d24_score, d24_uncertainty, d24_reference,
                     d24_vol, d24_bridge, d24_roll, d24_matched, d24_wire, d24_audit, d24_cash)
from us500.core import ROOT, code_hashes, digest, now, read, require, save
from us500.lock import env, verify_files

PHASES = ('prepare','pre','close','open','variance','audit','dashboard')
FIXED = ('history','fixed24','fixed25','fit26','daily')
INPUTS = ('PLAN_PL.md','DWA_ZEGARY_PL.md','POZIOMY_PL.md','RV_CENA_PL.md',
          'RV_POWTORZENIE_PL.md','definitions.json','morning_training.parquet','spx.zip')


def recipe_files(contract):
    rv = contract/'rv'
    checkpoint = rv/'checkpoint.json'
    require(digest(checkpoint)==d24_vol.CHECK,'RV_CHECKPOINT')
    table = read(checkpoint)
    verify_files(rv,table)
    requested = [contract/k for k in INPUTS]+[checkpoint]+[rv/item for item in table]
    require(all(p.is_file() and p.resolve().is_relative_to(contract.resolve()) for p in requested),
            'CONTRACT_BUNDLE')
    hashes = {p.relative_to(contract).as_posix():digest(p) for p in requested}
    require(hashes['definitions.json']==core.REG_HASH and
            hashes['morning_training.parquet']==d24_pool.MORNING_CHECKPOINT and
            hashes['spx.zip']==d24_reference.SPX_SHA,'CONTRACT_HASHES')
    return hashes


def environment():
    info = env()
    for name in ('arch','statsmodels','patsy','cloudpickle'):
        info['packages'][name] = version(name)
    return info


def cash_files(inputs):
    """Optional offline cash control. Missing both files leaves the main study intact."""
    location = inputs/'cash_control'
    if not location.exists():
        return {}
    files = [location/name for name in ('SPX_history.csv','sp500_fred.csv')]
    require(all(p.is_file() and p.resolve().is_relative_to(inputs.resolve()) for p in files),
            'INCOMPLETE_CASH_CONTROL')
    return {f.name:digest(f) for f in files}


def begin(inputs,base):
    inputs,base = inputs.resolve(),base.resolve()
    require(not (base.is_relative_to(inputs) or inputs.is_relative_to(base)),'SEPARATE_WORKDIR')
    recipes = recipe_files(inputs/'day26')
    sources = d24_source.names(inputs)
    require(all(any(k.startswith(f+'/') for k in sources) for f in ('quotes','rv','later')),
            'INCOMPLETE_INPUTS')
    scripts = {p.relative_to(ROOT).as_posix():digest(p) for p in sorted((ROOT/'scripts').iterdir())
               if p.is_file() and (p.suffix=='.py' or p.name.startswith('d24_'))}
    settings = dict(inputs=sources,contract=recipes,engine=code_hashes(),scripts=scripts,
                    cash=cash_files(inputs),
                    environment=environment(),stages=core.MODES,clock='XNYS UTC',offline=True)
    file = base/'day26.json'
    if file.exists():
        record = read(file)
        require(record['settings']==dict(settings,stages=list(core.MODES)),'CHANGED_INPUT_OR_CODE')
        verify_files(base/'contract',recipes)
    else:
        require(not base.exists() or (base.is_dir() and not any(base.iterdir())),'UNRELATED_DIRECTORY')
        base.mkdir(exist_ok=True,parents=True)
        for k in recipes:
            dest = base/'contract'/k
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(inputs/'day26'/k,dest)
        verify_files(base/'contract',recipes)
        save(file,dict(utc=now(),settings=settings))
    return digest(file)


def create_once(folder,receipt,worker):
    """Promote a completed input directory without replacing partial user work."""
    if (folder/receipt).is_file():
        return
    require(not folder.exists(),'INCOMPLETE_DIRECTORY '+folder.name)
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix='preparing_') as wd:
        temp = Path(wd)/folder.name
        worker(temp)
        require((temp/receipt).is_file(),'NO_STAGE_RECEIPT')
        temp.rename(folder)


def prepare(inputs,base):
    src = base/'source'
    create_once(src,'source.json',lambda d:d24_source.load(inputs,d))
    raw = read(src/'source.json')
    verify_files(inputs,raw['sources'])
    verify_files(src,raw['parts'])
    for k in ('pre','close','open_raw'):
        method = 'open' if k=='open_raw' else k
        parent = None if k=='pre' else base/'pre'
        def build(folder):
            d24_features.create(inputs,src,folder,method,parent)
        create_once(base/k,'ready.json',build)
    if not (base/'open/ready.json').is_file():
        d24_open.build(inputs,base)
    for k in ('pre','close','open'):
        core.sample(base,k)
    for k in ('open','close'):
        pending = []
        for day in d24_prefix.CUTS:
            file = base/'checks'/k/(day+'.json')
            if not file.exists():
                pending.append(day)
            else:
                report = read(file)
                require(report['source']==digest(base/k/'ready.json') and
                        report['result']['day']==day,'DIFFERENT_PREFIX')
        if pending:
            if k=='open':
                d24_open.check(inputs,base,pending)
            else:
                d24_prefix.run(inputs,base,'close',pending)


def fit(base,method,stage,jobs):
    """Read states at fitted rows for the retrospective diagnostic, never reverse time."""
    if stage=='fit26':
        d24_resub.run(base,method)
    elif (base/('models_'+method)/stage/'issued.json').exists():
        core.values(base,method,stage)
    else:
        core.run(base,method,stage,jobs)


def price(base,method,jobs):
    require(method in ('pre','close','open'),'PRICE_CLOCK')
    morning = method=='pre'
    stages = ['fixed24'] if morning else core.MODES
    tasks = ['history','fixed24'] if morning else FIXED
    d24_wave.run(base,method,tasks)
    for key in tasks:
        if not morning:
            fit(base,method,key,jobs)
        if not (morning and key=='history'):
            d24_pool.run(base,method,key)
    d24_levels.run(base,method,stages)
    for key in stages:
        d24_score.run(base,method,key)
        if method=='open':
            d24_score.run(base,'dual',key)
        if key!='fit26':
            for clock in (['open','dual'] if method=='open' else [method]):
                blocks = [5,10,20] if key=='daily' else [5]
                root = base/'inference'/(clock+'_'+key)
                if (root/'issued.json').is_file():
                    r = read(root/'issued.json')
                    require(r['code']==digest(Path(d24_uncertainty.__file__)) and
                            r['source']==digest(base/'tables'/(clock+'_'+key)/'issued.json'),
                            'INFERENCE_PROVENANCE')
                    verify_files(root,r['files'])
                else:
                    d24_uncertainty.run(base,clock,key,blocks=blocks)
    if method=='close' and not (base/'reference/issued.json').is_file():
        d24_reference.run(base)


def variance(inputs,base):
    d24_vol.run(inputs,base)
    d24_bridge.run(base)
    d24_roll.run(inputs,base)
    d24_matched.run(base)


def main(inputs,base,jobs=3,until='dashboard'):
    inputs,base = inputs.resolve(),base.resolve()
    require(1<=jobs<=6 and until in PHASES,'RUN_OPTIONS')
    lock = begin(inputs,base)
    for stage in PHASES[:PHASES.index(until)+1]:
        print(now(),stage,flush=True)
        done = base/'run'/(stage+'.json')
        if done.exists():
            r = read(done)
            require(r['lock']==lock and r['phase']==stage,'RUN_INTEGRITY')
            verify_files(base,r['files'])
            continue
        if stage=='prepare':
            prepare(inputs,base)
        elif stage in ('pre','close','open'):
            price(base,stage,jobs)
        elif stage=='variance':
            variance(inputs,base)
        elif stage=='audit':
            d24_audit.run(inputs,base)
            if cash_files(inputs):
                d24_cash.run(base,inputs/'cash_control')
        else:
            d24_wire.build(base,base/'US500_2026.html')
        files = {f.relative_to(base).as_posix():digest(f) for f in sorted(base.rglob('*'))
                 if f.is_file() and f.relative_to(base).parts[0]!='run'}
        require(begin(inputs,base)==lock,'SOURCE_OR_CODE_CHANGED')
        save(done,dict(phase=stage,lock=lock,utc=now(),files=files))
    print(now(),'FINISHED',until,flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('base',type=Path)
    a.add_argument('--jobs',type=int,default=3)
    a.add_argument('--until',choices=PHASES,default='dashboard')
    if sys.version_info[:2]!=(3,12):
        print('Reproduction was tested on Python 3.12.',file=sys.stderr)
    main(**vars(a.parse_args()))
