"""Versioned fixed-split experiment. No market data or forecasts needed by registry code."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd
from us500.core import (now, digest, read, save, code_hashes, ROOT, require,
                        schedule, read_bars, ONE, SEED)
from us500.walk import Sample
from us500.prepare import assemble
from us500.lock import verify_files, env
from us500.selective import DEFAULTS
from us500.economics import CASES
from scripts.archive_check import endpoints
from scripts.laboratorium import find_sides
from scripts.fixed_data import (PROTOCOL, START, BOUNDARY, END, FENCE, PRIMARY, verify_inputs,
                                train_sample)
from scripts.fixed_train import MODES, model_sig
from scripts.fixed_predict import LockedSample, train_rows, batches, stack, filtered
from scripts.fixed_guard import compare_features, verify_calendar
from scripts.fixed_intraday import HORIZONS, predict_other
from scripts.fixed_targets import forecast_scale, issue_other

PERIODS=('both','2025','2026')
MAIN_FILTERS=DEFAULTS+['A2','A3','A6','F502P','C_16_magnitude_12','GPX_2_0001','D16','S10','S24']
PROGRAM=('data','train','guard','predict','targets','intraday','experiment','metrics','cash')
CONTROLS=['UP','HIST','A5']
LABELS=list(MODES)+list(HORIZONS)
PANEL_MARKET=dict(cases=['base','stress'],nrandom=100,seed=SEED,capital_pln=50000.,
    reference='SPY adjusted NAV + ex-date distributions, NBP A USDPLN, no replication costs',
    keys='all primary signals, collapse exact duplicates, same starting capital, continuous',
    matched='SPY with previous 21 sessions of mean time weighted absolute exposure, rest cash',
    data_gate='decision requires a valid pre-open quote, no ex-post filtering for missing close')


def hashes(folder):
    return {p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}


def adapter():
    sources=['scripts/fixed_'+k+'.py' for k in PROGRAM]+['scripts/archive_check.py','scripts/laboratorium.py']
    return {f:digest(ROOT/f) for f in sources}


def period_masks(index):
    require(index.min()>=BOUNDARY and index.max()<=END and index.is_unique and
            index.is_monotonic_increasing, 'TEST_YEARS_ONLY')
    return {'both':np.ones(len(index),dtype=bool),'2025':index.year==2025,'2026':index.year==2026}


def full_tape(root):
    return pd.concat([read_bars(root/k/'M1.parquet') for k in ('learn','blind')])


def freeze(inputs,root):
    require(not (root/'frozen.json').exists() and not (root/'opened.json').exists(),'ALREADY_FROZEN')
    rec=verify_inputs(root)
    d=train_sample(root)
    design=read(root/'design.json')
    source=adapter()
    require(design['sources']==code_hashes() and design['env']==env(),'CORE_OR_ENVIRONMENT_CHANGED')
    for name,value in design['inputs'].items():
        candidate=inputs/name if name in ['fx.csv','spy.csv','spy.json','fx.json','legacy_slots.json'] else inputs/'quotes'/name
        require(candidate.parent in [inputs,inputs/'quotes'] and digest(candidate)==value,'INPUT_HASH')
    train=read(root/'training/plan.json')['program']
    intraday=read(root/'intraday/plan.json')['plan']
    check=read(root/'train_cut.json')
    for name,h in [('data',design['adapter']),('train',train['source']),('guard',check['script']),
                   ('targets',read(root/'targets/plan.json')['source']),('intraday',intraday['code'])]:
        require(h==source['scripts/fixed_'+name+'.py'],'PROGRAM_CHANGED '+name)
    require(check['missing_disagreements']==0 and check['features']==len(d.x.columns),'PREFLIGHT')
    require(intraday['specs']==digest(root/'training/full/definitions.json') and
            train['training']==digest(root/'train/provenance.json'),'RECEIPTS')
    stamps=['design.json','intake.json','train_cut.json','train/provenance.json']
    for group in ('training','targets','intraday'):
        doc=read(root/group/'receipt.json')
        verify_files(root/group,doc['files'])
        stamps.append(group+'/receipt.json')
    choices={**read(root/'training/receipt.json')['choice'],**read(root/'intraday/receipt.json')['choice']}
    old=read(inputs/'legacy_slots.json')['filter_keys']
    keys={m:MAIN_FILTERS if m==PRIMARY else old for m in MODES}
    counts={}
    for m in MODES:
        registry,p=train_rows(root,m)
        require(choices[m]==registry['choice'] and len(p.columns)==PROTOCOL['models_per_panel'] and
                len(set(keys[m]))==len(keys[m])==29 and set(keys[m])<=set(p), 'INVALID_CATALOGUE')
        counts[m]=len(p.columns)
    require(set(choices)==set(LABELS) and set(choices[t] for t in HORIZONS)<=set(train_rows(root,PRIMARY)[1]),
            'FULL_ROSTER')
    history=read(root/'targets/receipt.json')['chosen']
    save(root/'frozen.json',dict(utc=now(),protocol=PROTOCOL,core=code_hashes(),scripts=source,
        selections=choices,other=history,freeze_input={p:digest(root/p) for p in stamps},
        data=design['inputs'],environment=env(),counts=counts,filter_keys=keys,train_n=len(d.ix),
        test_n=rec['split']['blind']['sessions_in_range'],test_eligible=rec['split']['blind']['eligible'],
        periods=PERIODS,controls=CONTROLS,evaluation=dict(
            cutoff='2024-12-31, last scheduled day embargoed',dependence='5-session non-overlapping blocks',
            alpha=.05,screen_size=3834,draws=5000,selected_draws=20000,sign_flip_draws=10000,
            fixed_model='preselected cross-fitted utility choice, without any test tuning',
            exploratory_order=['hits desc','id asc'],abstention='count as missed on eligible days',
            checks=['2025 prefix without 2026','calendar quarter','direct Decimal from both zip files',
                    'independent recount','quote truncation','training vs test clocks']),
        economy=dict(**PANEL_MARKET,prices={k:CASES[k] for k in PANEL_MARKET['cases']})))
    with open(root/'frozen.sha256','x',encoding='ascii') as f:
        f.write(digest(root/'frozen.json')+'\n')
    print('FROZEN',digest(root/'frozen.json'),choices,flush=True)


def verify_freeze(root,deep=False):
    lock=read(root/'frozen.json')
    require(digest(root/'frozen.json')==(root/'frozen.sha256').read_text('ascii').strip(),'FREEZE_CHANGED')
    require(lock['protocol']==PROTOCOL and code_hashes()==lock['core'] and adapter()==lock['scripts'],
            'IMPLEMENTATION_MISMATCH')
    require(lock['environment']==env(),'ENVIRONMENT_CHANGED')
    verify_files(root,lock['freeze_input'])
    if deep:
        verify_inputs(root)
        for group in ('training','targets','intraday'):
            verify_files(root/group,read(root/group/'receipt.json')['files'])
    return lock


def forecast_panel(root,d,mode,values,keys):
    reg,internal=train_rows(root,mode)
    for w in set(s['window'] for s in reg['base'].values()):
        d.outer(w)
    ff=pd.DataFrame({k:values[model_sig(s,False)] for k,s in reg['base'].items()},index=d.ix[d.q])
    p,roster=stack(d,reg,internal,ff)
    gates,thresholds=filtered(d,p,keys)
    return p,roster,gates,thresholds


def predict(root,jobs):
    lock=verify_freeze(root,deep=True)
    require(not (root/'opened.json').exists() and not (root/'predictions').exists(),'TEST_ALREADY_OPENED')
    save(root/'opened.json',dict(utc=now(),lock=digest(root/'frozen.json'),scripts=adapter()))
    raw=full_tape(root)
    print(now(),'features',flush=True)
    all_rows,daily=assemble(raw,schedule(START,END))
    train=train_sample(root)
    evidence=compare_features(train.x,all_rows.x.loc[:'2024'])
    evidence['calendar']=verify_calendar(all_rows.x)
    q=all_rows.x.loc[BOUNDARY:]
    issues=all_rows.y.issue.loc[BOUNDARY:]
    require(q.index.equals(schedule(BOUNDARY,END).index) and len(q)==lock['test_n'] and
            (issues==schedule(BOUNDARY,END).open-pd.Timedelta(milliseconds=1)).all(),'OFF_CLOCK')
    # No test target, realized return or unobserved terminal state is a model input.
    queries=(q,issues)
    out=root/'predictions'
    out.mkdir()
    q.to_parquet(out/'query.parquet',compression='zstd')
    issues.to_frame().to_parquet(out/'origins.parquet')
    vals,records=batches(root,queries,jobs)
    records.to_csv(out/'fits.csv',index=False)
    windows=[]
    for mode in MODES:
        d=LockedSample(train,*queries)
        p,roster,gates,thresholds=forecast_panel(root,d,mode,vals,lock['filter_keys'][mode])
        windows.extend(dict(mode=mode,**v) for v in d.audit_times())
        p.iloc[d.q].to_parquet(out/(mode+'.parquet'),compression='zstd')
        gates.to_parquet(out/(mode+'_flags.parquet'),compression='zstd')
        thresholds.to_csv(out/(mode+'_thresholds.csv'),index=False)
        roster.to_csv(out/(mode+'_selectors.csv'),index=False)
        print(now(),mode,len(p.columns),len(gates.columns),flush=True)
        if mode==PRIMARY:
            forecast_scale(root,all_rows,p[lock['selections'][mode]],out)
    pd.DataFrame(windows).to_csv(out/'clock.csv',index=False)
    predict_other(root,queries,jobs,out)
    issue_other(root,raw,all_rows,out)
    # This is the first point where the forecasts and test outcomes are both persisted.
    labels=root/'outcomes'
    labels.mkdir()
    all_rows.y.to_parquet(labels/'labels.parquet')
    daily.to_parquet(labels/'daily.parquet')
    for tag in ('oc','h01','h04'):
        direct={'oc':PRIMARY,'h01':'t60','h04':'t240'}[tag]
        universe=pd.read_parquet(out/(direct+'.parquet'))
        small=pd.read_parquet(out/'other'/(tag+'.parquet'))
        overlap=universe.columns.intersection(small.columns)
        # RTH and NIGHT are dedicated task controls. The algorithms common to both grids must agree.
        np.testing.assert_allclose(small[overlap].values,universe[overlap].values,atol=1.e-9,rtol=0.)
    save(out/'receipt.json',dict(utc=now(),opening=digest(root/'opened.json'),features=evidence,
                 outcomes=hashes(labels),files=hashes(out),lock=digest(root/'frozen.json')))
    print(now(),'predictions complete',flush=True)


def verify_prediction(root):
    lock=verify_freeze(root)
    out=root/'predictions'
    receipt=read(out/'receipt.json')
    require(receipt['opening']==digest(root/'opened.json') and
            receipt['lock']==read(root/'opened.json')['lock']==digest(root/'frozen.json'),'OPENING_STAMP')
    verify_files(root/'outcomes',receipt['outcomes'])
    verify_files(out,receipt['files'])
    return lock


def realized(root):
    tr=train_sample(root)
    x=pd.concat([tr.x,pd.read_parquet(root/'predictions/query.parquet')])
    y=pd.read_parquet(root/'outcomes/labels.parquet')
    return Sample(x,y,np.r_[tr.terminal,np.full(len(x)-len(tr.ix),np.nan)])


def replay(root,jobs):
    """Remove every 2026 query. Check identical 2025 signs, scores, gates and frozen selectors."""
    lock=verify_prediction(root)
    out=root/'predictions'
    X=pd.read_parquet(out/'query.parquet').loc['2025']
    issu=pd.read_parquet(out/'origins.parquet').issue.loc['2025']
    vals,_=batches(root,(X,issu),jobs)
    logs=[]
    for mode in MODES:
        d=LockedSample(train_sample(root),X,issu)
        p,roster,gates,thresholds=forecast_panel(root,d,mode,vals,lock['filter_keys'][mode])
        orig=pd.read_parquet(out/(mode+'.parquet')).loc['2025']
        flags=pd.read_parquet(out/(mode+'_flags.parquet')).loc['2025']
        fixed=pd.read_csv(out/(mode+'_selectors.csv'),keep_default_na=False)
        require(orig.index.equals(X.index) and orig.columns.equals(p.columns),'PREFIX_KEYS')
        z=p.iloc[d.q].values
        delta=np.abs(z-orig.values)
        bad=(z>=.5)!=(orig.values>=.5)
        require(not bad.any() and np.nanmax(delta)<1.e-8 and np.isfinite(delta).all(),
                'NON_CAUSAL '+','.join(p.columns[(bad|(delta>=1e-8)).any(0)][:8]))
        require(gates.equals(flags),'GATE_SHIFT')
        pd.testing.assert_frame_equal(roster.drop(columns='last').reset_index(drop=True),
                                       fixed.drop(columns='last'),check_dtype=False)
        require(roster['last'].str[:4].eq('2025').all(),'PREFIX_DATE')
        logs.append(dict(mode=mode,through=X.index[-1],n=len(X),models=len(p.columns),
                         max_error=delta.max(),different_signs=bad.sum(),gates=len(gates.columns),
                         different_gates=0,consistent_selectors=len(roster)))
        print(logs[-1],flush=True)
    save(root/'replay.json',dict(utc=now(),panels=logs,source=digest(out/'receipt.json')))


def independent(inputs,root):
    """Reread both original zip streams as Decimal and check targets without the feature pipeline."""
    lock=verify_prediction(root)
    bid,ask=find_sides(inputs/'quotes')
    require(len(bid)==len(ask)==1,'PAIR')
    rec=read(root/'intake.json')
    cal=pd.read_csv(root/'blind/calendar.csv',index_col='date',parse_dates=['date'])
    stamp=lambda x:int(x.value//1000000)
    civil=[pd.Timestamp(str(t.date())+' 09:30:00',tz='America/New_York') for t in cal.index]
    starts=[stamp(t) for t in civil]
    ends={'oc':[stamp(t+ONE*(209 if early else 389)) for t,early in zip(civil,cal.early_close,strict=True)]}
    for tag,n in HORIZONS.items():
        ends[tag]=[stamp(t+ONE*(n-1)) if not early or n<=210 else -1
                   for t,early in zip(civil,cal.early_close,strict=True)]
    wanted=set(t for z in ends.values() for t in z if t>=0)
    sides=[]
    for name,file in [('bid',bid[0]),('ask',ask[0])]:
        require(lock['data'][file.name]==digest(file),'ARCHIVE_CHANGED')
        op,cl,count=endpoints(file,set(starts),wanted)
        require(count==rec['sides'][name]['rows'],'DIRECT_INTAKE')
        sides.append((op,cl))
    source=realized(root)
    tape=full_tape(root)
    data={}
    from scripts.fixed_intraday import relabel
    for tag,final in ends.items():
        outcome=[]
        for a,b in zip(starts,final,strict=True):
            if all(a in op and b in cl for op,cl in sides):
                move=round(sum(cl[b]-op[a] for op,cl in sides)/Decimal(2),6)
                outcome.append(int(move>0)-int(move<0))
            else:
                outcome.append(np.nan)
        y=(source if tag=='oc' else relabel(source,tape,HORIZONS[tag])).y.loc[BOUNDARY:]
        require(y.index.equals(cal.index),'DIRECT_CALENDAR')
        np.testing.assert_equal(y.y.to_numpy(float),np.asarray(outcome,dtype=float))
        np.testing.assert_array_equal(y.eligible.to_numpy(bool),np.isfinite(outcome))
        data[tag]=outcome
    f=pd.DataFrame(data,index=cal.index)
    f.to_parquet(root/'independent.parquet')
    save(root/'independent.json',dict(utc=now(),source=digest(root/'predictions/receipt.json'),
         verified=digest(root/'independent.parquet'),n=len(cal),ok=f.count().to_dict(),different=0))
    print('Independent targets verified',f.count().to_dict(),flush=True)


def checks(root):
    lock=verify_prediction(root)
    for k in ['independent','replay']:
        require(read(root/(k+'.json'))['source']==digest(root/'predictions/receipt.json'),'WRONG_RECEIPT')
    require(read(root/'independent.json')['verified']==digest(root/'independent.parquet'),'INDEPENDENT')
    require(len(read(root/'prefix_test.json')['checks'])==5,'PREFIX_CHECKS')
    return lock


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=['freeze','predict','replay','independent'])
    a.add_argument('inputs',type=Path)
    a.add_argument('run',type=Path)
    a.add_argument('--jobs',type=int,default=3,choices=range(1,7))
    args=a.parse_args()
    if args.stage in ['freeze','independent']:
        (freeze if args.stage=='freeze' else independent)(args.inputs,args.run)
    else:
        (predict if args.stage=='predict' else replay)(args.run,args.jobs)
