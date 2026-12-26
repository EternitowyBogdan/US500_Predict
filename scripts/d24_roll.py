"""Chronological updates of the two frozen volatility families on a later training clock.

Leave the original fixed-2024 release unchanged. Reconcile all 2025 predictions
at its historical cutoff before appending out-of-fold history for later fits.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from scripts import d24_vol as ref, vol_models as v, vol_pool as pool, rv2_bank as bank
from scripts.vol_features import design
from scripts.vol_measure import HORIZONS, labels, make_panel
from scripts.d24_source import minute_history
from us500.core import digest, now, read, require, save
from us500.lock import verify_files


def mature(truth,start,h):
    """Mask outcomes at the embargo and all overlapping forecast origins."""
    require(start>h+22 and start<len(truth) and h>=1,'CLOCK_LENGTH')
    y = truth.iloc[:start].copy()
    y.loc[y.index[-h:],['target','actual','observed']] = np.nan
    y.loc[y.index[-h:],['eligible','complete']] = False
    y.loc[y.index[-h:],'end'] = pd.NaT
    require((y.end[y.eligible]<y.issue.iloc[-1]).all() and y.issue.iloc[-1]<truth.issue.iloc[start],
            'OVERLAPPING_OUTCOMES')
    return y


def first_family(panel,x,y,t,q,h):
    """Use the same fixed estimators and transformations as the original fit_block."""
    start,end = int(q[0]),int(q[-1])+1
    target = y.target.to_numpy()[t]
    require((target>0.).all() and t.max()+h<start and len(y)==start,'RV_FIRST_CUTOFF')
    levels = v.har(x,panel,t,q,0,start-1,target)
    levels.update(v.ablations(x,t,q,target))
    learned,_ = v.machine(x,t,q,target)
    levels.update(learned)
    direct = v.classify(x,t,q,y.actual.to_numpy()[t])
    filtered,_ = v.filters(x,0,start-1,start,end,h)
    levels.update(filtered)
    require(set(levels)==set(v.RAW_LEVEL) and set(direct)==set(v.RAW_SIGN),'RV_FIRST_ROSTER')
    index = x.x.index[q]
    a = pd.DataFrame(levels,index=index)[v.RAW_LEVEL]
    b = pd.DataFrame(direct,index=index)[v.RAW_SIGN]
    linear = [k for k in a if k in v.HAR_NAMES or k.startswith('M_')]
    a.loc[:,linear] = a[linear].clip(lower=float(np.quantile(target,.01)*.20))
    ok = a.PERSIST.notna()
    require(np.isfinite(a[ok]).all().all() and (a[ok]>0).all().all() and
            np.isfinite(b[ok]).all().all(),'RV_FIRST_BOUNDS')
    return a.where(ok,np.nan,axis=0),b.where(ok,np.nan,axis=0)


def second_family(d,y,t,q,h):
    start,end = int(q[0]),int(q[-1])+1
    require(t.max()+h<start and len(y)==start,'RV_SECOND_CUTOFF')
    obs = np.log(y.target.to_numpy()[t])
    base,other = d['base'][:end],d['other'][:end]
    ext,part = d['external'].iloc[:end],d['part'].iloc[:end]
    state,_ = bank.filter_rows(part,0,start,end)
    for k,z in d['signals'].items():
        state[k] = z[:end]
    state[220],lap,_ = bank.topology(ext,t)
    use = {0:bank.project(base,obs,t,q)}
    for number,features in state.items():
        use[number] = bank.project(np.column_stack([base,features]),obs,t,q)
    use.update(bank.direct(base,other,np.log(part.rv.to_numpy()),ext,obs,t,q,h,lap,start))
    out = pd.DataFrame({bank.id_for(k):use[k][0] for k in [0]+bank.NUMBERS},index=part.index[q])
    require(list(out)==bank.IDS and (out>0).all().all() and np.isfinite(out).all().all(),'RV_SECOND_BOUNDS')
    return out.where(d['ref'].iloc[q].notna(),np.nan,axis=0)


def distribution(hist,y,level,previous):
    """Empirical upper-tail probability with the original finite sample correction."""
    require(hist.index.equals(y.index) and level.index.equals(previous.index) and
            hist.index.max()<level.index.min() and (hist>0.).all().all(),'RESIDUAL_PERIOD')
    residual = np.log(y.to_numpy()[:,None])-np.log(hist.to_numpy())
    bound = np.log(previous.to_numpy()[:,None])-np.log(level.to_numpy())
    out = np.column_stack([np.searchsorted(np.sort(r),bound[:,j],side='right')
                           for j,r in enumerate(residual.T)])
    return pd.DataFrame((1.+len(y)-out)/(len(y)+2.),index=level.index,columns=level.columns).where(
        previous.notna(),np.nan,axis=0)


def calibrate(raw,y,hist,second_previous):
    l,s,m = raw
    past,signs,second = hist
    require(past.index.equals(signs.index) and past.index.equals(second.index) and
            past.index.is_unique and past.index.max()<l.index.min(),'OOF_INDICES')
    train = y.loc[past.index]
    train = train[train.eligible]
    a,b,c = (x.loc[train.index] for x in hist)
    ok = l.PERSIST.notna()
    require(len(train)>25 and train.end.max()<y.issue.iloc[-1] and
            all(np.isfinite(x).all().all() for x in (a,b,c)),'CALIBRATION_PERIOD')
    if not ok.any():
        # A long horizon can exhaust every usable reference in a calendar month.
        # Preserve its timestamps, do not call a classifier with zero rows.
        require(s.index.equals(l.index) and m.index.equals(l.index) and
                second_previous.index.equals(l.index) and second_previous.isna().all()
                and all(frame.isna().all().all() for frame in (l,s,m)), 'EMPTY_REFERENCE')
        one = {k:pd.DataFrame(np.nan,index=l.index,columns=columns)
               for k,columns in [('prob',pool.SIGN),('level',pool.LEVEL)]}
        return ref.parts(one,dict(level=m,prob=m.copy()),l.index)
    cal,f,_ = pool.level_pool(a,l[ok],train.target.to_numpy())
    direct = pool.probability_pool(b,s[ok],train.actual.to_numpy(int),a,l[ok])
    probability = distribution(cal,train.target,f,f.PERSIST)
    one = dict(level=f.reindex(l.index),
               prob=pd.concat([probability,direct],axis=1)[pool.SIGN].reindex(l.index))
    two = dict(level=m,prob=distribution(c,train.target,m,second_previous))
    return ref.parts(one,two,l.index)


def fit(panel,first,second,truth,start,end,history,key):
    h = HORIZONS[key]
    y = mature(truth,start,h)
    t = v.guarded_fit(y,start,h)
    q = np.arange(start,end)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        a,b = first_family(panel,first,y,t,q,h)
        c = second_family(second,y,t,q,h)
        prob,level = calibrate((a,b,c),y,history,second['ref'].iloc[q])
    notices = sorted({w.category.__name__ for w in caught})
    require(not any(issubclass(w.category,ConvergenceWarning) for w in caught),'ML_CONVERGENCE')
    info = dict(key=key,start=str(truth.index[start].date()),end=str(truth.index[end-1].date()),
                n=len(t),last_label=y.end.iloc[t].max(),embargo=y.issue.iloc[-1],
                first_issue=truth.issue.iloc[start],notices=notices,
                available=int(prob.notna().any(axis=1).sum()))
    if key=='I60':
        open_rv = first.x.clock_now_rv
        u = t[open_rv.iloc[t].gt(0).to_numpy()]
        mult = float(np.median(y.target.iloc[u]/open_rv.iloc[u]))
        op = open_rv.iloc[q]
        ratio = (op*mult>level.PERSIST).astype(float).where((op>0)&level.PERSIST.gt(0))
        info['ratio'] = mult
    else:
        ratio = pd.Series(np.nan,index=level.index)
    return prob,level,ratio,info,(a,b,c)


def run_key(base,panel,external,key):
    rv = ref.archive(base)
    folder = base/'variance/update'/key
    folder.mkdir(exist_ok=True,parents=True)
    spec = dict(code=digest(Path(__file__)),protocol=digest(base/'contract/RV_POWTORZENIE_PL.md'),
                control=ref.settings(base,key),verified=digest(base/'variance/fixed24'/key/'issued.json'))
    if (folder/'plan.json').exists():
        require(read(folder/'plan.json')['config']==spec,'UPDATE_CONFIG')
    else:
        save(folder/'plan.json',dict(utc=now(),config=spec))
    lock = digest(folder/'plan.json')
    known,p24,l24 = ref.load(base,key)
    truth = labels(panel,key)
    pd.testing.assert_frame_equal(known,truth.loc['2025':],check_exact=True,check_freq=False)
    first,second = design(panel,external,key),bank.make_input(panel,external,key)
    prefix = rv/'study/learn'/key/'expanding'
    hist = [pd.read_parquet(f) for f in [prefix/'raw.parquet',prefix/'direct.parquet',
              rv/'wave2/study/learn'/key/'expanding/raw.parquet']]
    start = int(truth.index.searchsorted('2025-01-01'))
    year = int(truth.index.searchsorted('2026-01-01'))
    periods = truth.index.to_period('M')
    groups = [np.flatnonzero(periods==p) for p in periods[year:].unique()]
    regime = [('replay',start,year),('fixed25',year,len(truth))]
    regime += [(str(periods[q[0]]),int(q[0]),int(q[-1])+1) for q in groups]
    for name,i,j in regime:
        dest = folder/name
        dest.mkdir(exist_ok=True,parents=True)
        proof = dest/'issued.json'
        if proof.exists():
            r = read(proof)
            require(r['lock']==lock,'UPDATE_LOCK')
            verify_files(dest,r['files'])
            raw = [pd.read_parquet(dest/(k+'.parquet')) for k in ('a','b','c')]
        else:
            print(now(),key,name,'FROM',len(hist[0]),flush=True)
            p,l,ratio,log,raw = fit(panel,first,second,truth,i,j,hist,key)
            if name=='replay':
                for actual,previous in [(p,p24),(l,l24)]:
                    pd.testing.assert_frame_equal(actual,previous.loc[actual.index],check_freq=False,
                                                  check_exact=False,rtol=1.e-7,atol=2.e-8)
                np.testing.assert_array_equal(p.ge(.5),p24.loc[p.index].ge(.5))
                if key=='I60':
                    old = pd.read_parquet(base/'variance/fixed24/I60/comparison.parquet')
                    np.testing.assert_allclose(ratio,old.OPEN_RATIO.loc[ratio.index],equal_nan=True)
            out = {'prob':p,'level':l,'ratio':ratio.to_frame('OPEN_RATIO'),**dict(zip('abc',raw))}
            for k,frame in out.items():
                frame.to_parquet(dest/(k+'.parquet'),compression='zstd')
            save(proof,dict(lock=lock,utc=now(),fit=log,
                       files={f.name:digest(f) for f in dest.glob('*.parquet')}))
        if name!='fixed25':
            hist = [pd.concat([x,y]) for x,y in zip(hist,raw,strict=True)]
    print(now(),'FINISHED UPDATES',key,flush=True)


def load(base,key,stage):
    if stage=='fixed24':
        t,p,l = ref.load(base,key)
        ratio = (pd.read_parquet(base/'variance/fixed24/I60/comparison.parquet').OPEN_RATIO
                 if key=='I60' else pd.Series(np.nan,index=t.index))
        return t.loc['2026'],p.loc['2026'],l.loc['2026'],ratio.loc['2026']
    require(stage in ['fixed25','monthly'],'VARIANCE_STAGE')
    folder = base/'variance/update'/key
    parts = ['fixed25'] if stage=='fixed25' else [f'2026-{m:02d}' for m in range(1,13)]
    outputs = {}
    for name in parts:
        sub = folder/name
        r = read(sub/'issued.json')
        require(r['lock']==digest(folder/'plan.json') and
                pd.Timestamp(r['fit']['last_label'])<pd.Timestamp(r['fit']['embargo'])<
                pd.Timestamp(r['fit']['first_issue']),'VARIANCE_FENCE')
        verify_files(sub,r['files'])
        for k in ['prob','level','ratio']:
            outputs.setdefault(k,[]).append(pd.read_parquet(sub/(k+'.parquet')))
    p,l,r = (pd.concat(outputs[k]) for k in ['prob','level','ratio'])
    t = pd.read_parquet(base/'variance/fixed24'/key/'clock.parquet').loc['2026']
    require(p.index.equals(t.index) and l.index.equals(t.index) and r.index.equals(t.index),'MISSING_MONTH')
    return t,p,l,r.OPEN_RATIO


def run(inputs,base,keys=None):
    raw = minute_history(inputs,base/'source')
    cal = pd.read_parquet(base/'source/calendar.parquet')
    panel = make_panel(raw,cal)
    external = ref.earlier.read_external(inputs)
    for key in keys or list(HORIZONS):
        run_key(base,panel,external,key)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('base',type=Path)
    a.add_argument('keys',nargs='*')
    args = a.parse_args()
    require(set(args.keys)<=set(HORIZONS),'RV_HORIZON')
    run(**vars(args))
