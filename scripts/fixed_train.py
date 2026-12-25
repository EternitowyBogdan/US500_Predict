"""Build the training-only cross-fitted inputs. No evaluation tape or old fitted artifacts."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import re
import warnings
import numpy as np
import pandas as pd
from scipy.stats import qmc

from us500.core import read, save, digest, require, now, SEED, ROOT, code_hashes
from us500.research import STAGES
from us500.search import enumerate_trials
from us500.specs import initial
from us500.ablate import ablations
from us500.pools import nested_specs, calibration_specs, apply_pools
from us500.board import legacy
from us500.walk import Sample
from us500.metrics import score_array
from us500.adaptive import gp_proposals
from us500.lock import verify_files
from scripts.fixed_data import BOUNDARY, FENCE, PROTOCOL, train_sample, verify_inputs

MODES=('full','catalog','native')


def base_lists():
    cohorts={}
    for k,name in STAGES.items():
        cohort='tkL2' if k=='L' else 'tk'+k
        cohorts[cohort]=initial() if k=='A' else enumerate_trials(name, None, [])[0]
    cohorts['tkO0']=gp_proposals(0,None,{})
    cohorts['tkP']=ablations()[0]
    return cohorts


def archived_gp(keys):
    """Historical ID replay only. Never used for the primary GP search."""
    require(len(keys)==len(set(keys))==160, 'LEGACY_SLOT_COUNT')
    sites=qmc.Sobol(d=6,scramble=True,seed=SEED).random_base2(10)
    refs={s['id'].split('_')[1]:s for s in gp_proposals(0,None,{})}
    result=[]
    for i,k in enumerate(keys):
        require(bool(re.fullmatch('GPX_[0-3]_[0-9]{4}',k)), 'BAD_GP_ID')
        _,family,num=k.split('_')
        require(16<=int(num)<len(sites), 'BAD_GP_SLOT')
        ref=refs[family]
        result.append(dict(ref,id=k,params={'point':sites[int(num)].tolist()},
                           title=ref['group']+' · GP etap '+str(i//32+2)))
    return result


def mode_spec(spec, mode):
    """In full and catalog only structural horizons/features retain their lookbacks."""
    require(mode in MODES, 'MODE')
    if mode=='native' or spec['id']=='ROLL':
        return dict(spec)
    return dict(spec,window=0)


def model_sig(s, training=True):
    # This is deliberately conservative. Different rule IDs and seeds can change predictions.
    use={k:v for k,v in s.items() if k not in ('title','family','series','seconds','warnings')}
    if s['algo']!='rule':
        use.pop('id')
    if not training:
        use.pop('step')
    return json.dumps(use,sort_keys=True,allow_nan=False)


def masked_train(d):
    # Last scheduled session of training is embargoed even for training-time ranking.
    y=d.y.copy()
    mask=y.index>=BOUNDARY
    require(not mask.any() and y.end_ts.dropna().max()<FENCE, 'TRAINING_ONLY')
    y.iloc[-1,y.columns.get_loc('eligible')]=False
    y.loc[y.index[-1],['y','bps']]=np.nan
    final=d.terminal.copy()
    final[-1]=np.nan
    return Sample(d.x,y,final)


def initialize(path):
    global DATA
    DATA=masked_train(train_sample(path))


def fit_one(spec):
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter('once')
        try:
            pred=DATA.simulate(spec)
            require(np.isfinite(pred[DATA.ix>=pd.Timestamp('2022-01-01')]).all(), 'OOF_MISSING')
        except Exception as exc:
            return None,[],type(exc).__name__+' '+str(exc)[:120]
        return pred,sorted({w.category.__name__ for w in events}),None


def internal_matrix(d, p):
    use=d.labels&(d.ix.year>=2023)&(d.ix<BOUNDARY)
    require(not use[-1] and np.isfinite(p.values[use]).all(), 'OOF_BOUNDARY')
    return pd.DataFrame(score_array(d.sign[use],p.values[use],d.ix.year[use]),index=p.columns)


def run(inputs,root,jobs):
    require(1<=jobs<=6, 'JOBS')
    verify_inputs(root)
    design=read(root/'design.json')
    require(design['sources']==code_hashes() and design['adapter']==digest(ROOT/'scripts/fixed_data.py'), 'SOURCES')
    d=masked_train(train_sample(root))
    legacy_file=inputs/'legacy_slots.json'
    require(design['inputs'][legacy_file.name]==digest(legacy_file),'ARCHIVED_ID_HASH')
    old=read(legacy_file)
    entries=base_lists()
    fixed_old=archived_gp(old['gp_ids'])
    out=root/'training'
    out.mkdir(exist_ok=True)
    require(not (root/'frozen.json').exists() and not (root/'predictions').exists(), 'TRAINING_IS_LOCKED')
    nested=nested_specs()+calibration_specs()
    plan=dict(design=digest(root/'design.json'),training=digest(root/'train/provenance.json'),
              source=digest(Path(__file__)),protocol=PROTOCOL,base=entries,meta=nested,
              gp_rounds=6,slot_source=digest(legacy_file),modes=MODES,
              training_last_label=d.ix[np.flatnonzero(d.labels)[-1]],embargo=d.ix[-1])
    plan_path=out/'plan.json'
    if plan_path.exists():
        require(json.loads(json.dumps(plan,default=str))==read(plan_path)['program'], 'TRAIN_PLAN_CHANGED')
    else:
        save(plan_path, dict(utc=now(),program=plan))
    cache={}
    records={}
    with ProcessPoolExecutor(max_workers=jobs,initializer=initialize,initargs=(root,)) as pool:
        def fit_batch(tag,specs):
            path=out/('block_'+tag+'.parquet')
            receipt=out/('block_'+tag+'.json')
            mapping={model_sig(s):s for s in specs}
            required={k:s for k,s in mapping.items() if k not in cache}
            if receipt.exists():
                stored=read(receipt)
                require(stored['plan']==digest(plan_path) and stored['values']==digest(path)
                        and stored['mapping']==required,'TRAIN_RESUME')
                z=pd.read_parquet(path)
                require(z.index.equals(d.ix) and len(z.columns)==len(required),'BLOCK_KEYS')
                for i,k in enumerate(required):
                    cache[k]=z.iloc[:,i].values
                    records[k]=stored['warnings'][i]
                return
            save(out/('registered_'+tag+'.json'),dict(utc=now(),plan=digest(plan_path),specs=specs))
            logs=[]
            for i,(k,(pred,notices,error)) in enumerate(zip(required,pool.map(fit_one,required.values(),chunksize=2),strict=True)):
                if error:
                    save(out/('failed_'+tag+'.json'),dict(key=required[k]['id'],error=error))
                    raise ValueError('TRAINING_FAILED '+required[k]['id']+' '+error)
                cache[k]=pred
                records[k]=notices
                logs.append(notices)
                if i%100==99:
                    print(now(),tag,i+1,'/',len(required),flush=True)
            z=pd.DataFrame({str(j):cache[k] for j,k in enumerate(required)},index=d.ix)
            z.to_parquet(path,compression='zstd')
            save(receipt,dict(utc=now(),plan=digest(plan_path),values=digest(path),mapping=required,warnings=logs))
            print(now(),'OOF',tag,len(specs),len(required),flush=True)

        def lookup(s,mode):
            return cache[model_sig(mode_spec(s,mode))]

        # Fit common candidates and regenerate the sequential Sobol/GP selection using training folds only.
        common=[s for cohort in entries.values() for s in cohort]
        for j in range(0,len(common),400):
            fit_batch('main_%02d'%(j//400),[mode_spec(s,'full') for s in common[j:j+400]])
        new_gp=list(entries['tkO0'])
        fresh={}
        for i in range(1,6):
            proposals={s['id']:lookup(s,'full') for s in new_gp}
            rewards=internal_matrix(d,pd.DataFrame(proposals,index=d.ix))
            newer=gp_proposals(i,rewards,proposals)
            fit_batch('GP'+str(i),[mode_spec(s,'full') for s in newer])
            fresh['tkO'+str(i)]=newer
            new_gp.extend(newer)
        fit_batch('legacy_gp',[mode_spec(s,'catalog') for s in fixed_old])
        for j in range(0,len(common)+len(fixed_old),400):
            fit_batch('native_%02d'%(j//400),(common+fixed_old)[j:j+400])

    choices={}
    for mode in MODES:
        folder=out/mode
        if (folder/'receipt.json').exists():
            stored=read(folder/'receipt.json')
            verify_files(folder,stored['files'])
            choices[mode]=stored['choice']
            continue
        folder.mkdir(exist_ok=False)
        old_gp={'tkO'+str(1+i//32):fixed_old[i:i+32] for i in range(0,len(fixed_old),32)}
        groups={**entries,**(fresh if mode=='full' else old_gp)}
        base={}
        registry={}
        logs=[]
        for series,cohort in sorted(groups.items()):
            for oldspec in cohort:
                s=mode_spec(oldspec,mode)
                k=s['id']
                require(k not in registry, 'DUPLICATE_ID')
                base[k]=lookup(oldspec,mode)
                registry[k]=dict(s,series=series)
                logs.append(dict(id=k,series=series,window=s['window'],step=s['step'],
                                 warnings='|'.join(records[model_sig(s)])))
        for win,step in sorted({(s['window'],s['step']) for s in registry.values()}):
            d.folds(win,step)
        frame=pd.DataFrame(base,index=d.ix)
        frame,reg=legacy(d,frame,registry.copy())
        spec_meta=[mode_spec(s,mode) for s in nested]
        result,allreg,selections=apply_pools(d,frame,reg,spec_meta,log=True)
        require(len(allreg)==len(result.columns)==PROTOCOL['models_per_panel'] and
                np.isfinite(result.loc['2022':].values).all(), 'MISSING_CANDIDATE')
        require(pd.to_datetime(selections.last_mature).max()<BOUNDARY,'TRAINING_SELECTION')
        # Internal ranking is saved for provenance. No training-period result is shown as evaluation.
        ranks=internal_matrix(d,result)
        ranks.index.name='id'
        chosen=ranks.reset_index().sort_values(['utility','acc','id'],ascending=[False,False,True]).id.iloc[0]
        choices[mode]=chosen
        save(folder/'definitions.json',dict(base=registry,meta=spec_meta,choice=chosen))
        result.to_parquet(folder/'internal.parquet',compression='zstd')
        pd.DataFrame(logs).to_csv(folder/'attempts.csv',index=False)
        selections.to_csv(folder/'selectors.csv',index=False)
        ranks.to_csv(folder/'training_selection.csv')
        save(folder/'receipt.json',dict(utc=now(),choice=chosen,unique=len(result.columns),
                                       files={p.name:digest(p) for p in sorted(folder.iterdir())}))
        print(now(),mode,'CANDIDATES',len(allreg),'TRAINING_SELECTION',chosen,flush=True)
    pd.DataFrame(d.fold_log()).to_csv(out/'cross_fit_clock.csv',index=False)
    save(out/'receipt.json',dict(utc=now(),choice=choices,program=digest(plan_path),
                                files={p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob('*')) if p.is_file()}))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('run',type=Path)
    a.add_argument('--jobs',type=int,default=3)
    args=a.parse_args()
    run(args.inputs,args.run,args.jobs)
