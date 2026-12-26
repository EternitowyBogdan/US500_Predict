"""In-sample volatility experiment. This module never produces holdout evidence.

Original estimators, 22-session warm-up, all complete labels through the last
session. Chronological predictions for the pooling layer are fitted separately.
The original out-of-time guards are left intact in the reference implementation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from scripts import (d24_roll as roll, d24_vol as ref, rv2_bank as bank,
                     rv2_direct as direct, vol_conditional as vc, vol_models as v,
                     vol_pool as pool)
from scripts.d24_source import minute_history
from scripts.vol_features import design
from scripts.vol_measure import HORIZONS, labels, make_panel
from us500.core import SEED, digest, now, read, require, save
from us500.lock import verify_files


def arch_path(r, start, h, key):
    """Fit on all observed returns, then filter from the state before each query."""
    valid = np.isfinite(r)
    counts = np.r_[0, valid.cumsum()]
    obs = r[valid]
    scale = np.std(obs)
    require(0 < start < len(r) and counts[start] > 80 and scale > 1.e-7, 'ARCH_RESUB_SCALE')
    eps = np.ascontiguousarray(obs/scale)
    factory, innovation = vc.ARCH_FAMILY[key]
    vol = factory()
    model = vc.ZeroMean(eps, volatility=vol, distribution=innovation(seed=int(SEED)), rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        res = model.fit(disp='off', show_warning=False, tol=1.e-7, options={'maxiter':700})
        if res.convergence_flag != 0:
            res = model.fit(disp='off', show_warning=False, tol=1.e-5,
                            options={'maxiter':1500, 'eps':1.e-6})
    require(res.convergence_flag == 0 and np.isfinite(res.params).all(), 'ARCH_FULL_'+key)
    first = 0 if key == 'MIDAD' else counts[start]-1
    stochastic = h > 1 and key in ('EGARCH', 'ZARCH', 'APARCH')

    def draws(shape):
        z = np.random.default_rng(SEED).standard_normal((shape[0]//2, shape[1]))
        return np.vstack([z, -z])

    fc = vol.forecast(res.params.to_numpy()[:vol.num_params], eps, vol.backcast(eps),
                      np.tile([1.e-10, 1.e8], (len(eps),1)), start=first, horizon=h,
                      method='simulation' if stochastic else 'analytic', simulations=384, rng=draws)
    return fc.forecasts[counts[start:-1]-1-first].mean(1)*scale**2


def conditional(data, start, h):
    n, r, m = len(data.r), data.r, data.rv
    out = {}
    for key in vc.CONDITIONAL:
        if key in vc.ARCH_FAMILY:
            out[key] = arch_path(r, start, h, key)
            continue
        if key == 'HEAVY':
            vals, _ = vc.heavy(r, m, n, h)
        elif key == 'REALG':
            vals, _ = vc.realized_garch(r, m, n, h)
        elif key == 'RFSV':
            vals, _ = vc.rough(m, n, h)
        elif key == 'SV':
            vals, _ = vc.sv(m, n, h)
        elif key.endswith('MIDAS'):
            z = (np.log(data.x.har_day) if key == 'GMIDAS' else data.x.rates_slope).to_numpy()
            vals, _ = vc.midas(r, z, n, h)
        else:
            vals, _ = vc.asymmetric(r, n, h, key)
        out[key] = vals[start:]
    a = np.column_stack(list(out.values()))
    require(np.isfinite(a).all() and (a > 0).all(), 'INVALID_FULL_CONDITIONAL')
    return out


def first_family(panel, x, y, t, q, h):
    target = y.target.to_numpy()[t]
    require((target > 0.).all() and q[-1]+1 == len(y) and t[-1] >= q[0], 'FULL_LABELS')
    levels = v.har(x, panel, t, q, 0, len(y), target)
    levels.update(v.ablations(x, t, q, target))
    learned, _ = v.machine(x, t, q, target)
    levels.update(learned)
    sign = v.classify(x, t, q, y.actual.to_numpy()[t])
    levels.update(conditional(x, int(q[0]), h))
    require(set(levels) == set(v.RAW_LEVEL) and set(sign) == set(v.RAW_SIGN), 'FULL_FIRST_ROSTER')
    a = pd.DataFrame(levels, index=y.index[q])[v.RAW_LEVEL]
    b = pd.DataFrame(sign, index=y.index[q])[v.RAW_SIGN]
    linear = [k for k in a if k in v.HAR_NAMES or k.startswith('M_')]
    a.loc[:,linear] = a[linear].clip(lower=float(np.quantile(target,.01)*.20))
    ok = a.PERSIST.notna()
    require(np.isfinite(a[ok]).all().all() and (a[ok]>0).all().all() and
            np.isfinite(b[ok]).all().all(), 'FULL_FIRST_BOUNDS')
    return a.where(ok, np.nan, axis=0), b.where(ok, np.nan, axis=0)


def regressions(d, lap, y, t, q, h):
    """Keep the original equations. VAR training requires the state at t+1."""
    base, other, ext = d['base'], d['other'], d['external']
    logrv = np.log(d['part'].rv.to_numpy())
    a, b = v.standard(np.column_stack([base, other]), t, q)
    net = np.log(ext[direct.NETWORK].to_numpy(dtype=float))
    iv = np.column_stack([np.log(ext.VIX), np.log(ext.VIX3M/ext.VIX)])
    pair = t+1 < len(logrv)
    # The ARMA routine bounds label indices by start minus h. The equivalent
    # exclusive bound for a retrospective fit is the full observation count.
    label_stop = len(logrv)
    fits = {89: direct.expectile(direct.intercept(a), direct.intercept(b), y),
            90: direct.extreme_classifier(a, b, y),
            140: direct.graph(base, net, lap, y, t, q),
            191: direct.arimax(logrv, iv, t, q, y, h, label_stop+h),
            196: direct.vectorar(logrv, iv, t[pair], q, y[pair], h, False),
            197: direct.vectorar(logrv, np.column_stack([iv, net]), t[pair], q, y[pair], h, True),
            226: direct.bma(a, b, y)}
    for no, method in ((161, direct.mars), (163, direct.rules), (164, direct.bart)):
        pred, info = method(a, b, y)
        fits[no] = (v.duan(y, pred[:len(y)], pred[len(y):]), info)
    shock = base[:,0]-base[:,1]
    matrix = np.column_stack([base, shock, np.maximum(0., shock), other[:,0], other[:,0]*shock])
    left, right = v.standard(matrix, t, q)
    coef = direct.solve(direct.intercept(left), y, 1.e-4)
    fits[194] = (v.duan(y, direct.intercept(left)@coef, direct.intercept(right)@coef), {})
    require(set(fits) == set(direct.DIRECT), 'FULL_REGRESSIONS')
    return fits


def second_family(d, y, t, q, h):
    obs = np.log(y.target.to_numpy()[t])
    part = d['part']
    # filter_rows estimates on observations [:start-1] and returns exactly
    # len(part) states, each shifted one observation. No new rows are added.
    state, _ = bank.filter_rows(part, 0, len(part)+1, len(part))
    state.update(d['signals'])
    state[220], lap, _ = bank.topology(d['external'], t)
    use = {0:bank.project(d['base'], obs, t, q)}
    for number, features in state.items():
        use[number] = bank.project(np.column_stack([d['base'], features]), obs, t, q)
    use.update(regressions(d, lap, obs, t, q, h))
    out = pd.DataFrame({bank.id_for(k):use[k][0] for k in [0]+bank.NUMBERS}, index=part.index[q])
    require(list(out) == bank.IDS and (out>0).all().all() and np.isfinite(out).all().all(),
            'FULL_SECOND_BOUNDS')
    return out.where(d['ref'].iloc[q].notna(), np.nan, axis=0)


def oof(base, key):
    """Read the actual forward raw forecasts through the final available month."""
    rv = ref.archive(base)
    folder = base/'variance/update'/key
    prefix = rv/'study/learn'/key/'expanding'
    past = [pd.read_parquet(f) for f in [prefix/'raw.parquet', prefix/'direct.parquet',
              rv/'wave2/study/learn'/key/'expanding/raw.parquet']]
    series = [[f] for f in past]
    for name in ['replay']+[f'2026-{m:02d}' for m in range(1,13)]:
        sub = folder/name
        r = read(sub/'issued.json')
        require(r['lock']==digest(folder/'plan.json') and
                pd.Timestamp(r['fit']['last_label']) < pd.Timestamp(r['fit']['embargo']) <
                pd.Timestamp(r['fit']['first_issue']), 'OOF_FENCE')
        verify_files(sub, r['files'])
        for j,k in enumerate('abc'):
            series[j].append(pd.read_parquet(sub/(k+'.parquet')))
    hist = [pd.concat(a) for a in series]
    require(all(x.index.equals(hist[0].index) and x.index.is_unique and
                x.index.is_monotonic_increasing for x in hist), 'OOF_STACK')
    return hist


def posterior(hist, target, level, prior):
    """Same smoothed empirical residual distribution, calibrated in sample."""
    require(hist.columns.equals(level.columns) and hist.index.equals(target.index) and
            level.index.equals(prior.index) and (hist>0).all().all(), 'FIT_RESIDUALS')
    residual = np.log(target.to_numpy()[:,None])-np.log(hist.to_numpy())
    bound = np.log(prior.to_numpy()[:,None])-np.log(level.to_numpy())
    below = np.column_stack([np.searchsorted(np.sort(r), bound[:,j], side='right')
                             for j,r in enumerate(residual.T)])
    prob = (1.+len(target)-below)/(len(target)+2.)
    return pd.DataFrame(prob, index=level.index, columns=level.columns).where(prior.notna(),np.nan,axis=0)


def combine(raw, truth, hist):
    l, s, m = raw
    known = truth.loc[hist[0].index]
    train = known.loc[known.eligible]
    a, b, c = (x.loc[train.index] for x in hist)
    ok = l.PERSIST.notna()
    require(train.index.max().year == 2026 and all(np.isfinite(x).all().all() for x in (a,b,c)),
            'FULL_POOL_WINDOW')
    cal, level, _ = pool.level_pool(a, l[ok], train.target.to_numpy())
    aux = pool.probability_pool(b, s[ok], train.actual.to_numpy(int), a, l[ok])
    probability = posterior(cal, train.target, level, level.PERSIST)
    one = dict(level=level.reindex(l.index),
               prob=pd.concat([probability,aux], axis=1)[pool.SIGN].reindex(l.index))
    two = dict(level=m, prob=posterior(c, train.target, m, l.PERSIST))
    prob, level = ref.parts(one, two, l.index)
    return prob, level, len(train)


def fit(panel, external, key, hist):
    y = labels(panel, key)
    t = np.flatnonzero(y.eligible.to_numpy() & (np.arange(len(y))>=22))
    q = np.flatnonzero(y.index.year == 2026)
    require(np.all(np.diff(q)==1) and q[-1]==len(y)-1 and len(t)>100, 'RV_FULL_CLOCK')
    h = HORIZONS[key]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        first = design(panel, external, key)
        a,b = first_family(panel, first, y, t, q, h)
        second = bank.make_input(panel, external, key)
        c = second_family(second, y, t, q, h)
        p,l,n = combine((a,b,c), y, hist)
    require(not any(issubclass(w.category,ConvergenceWarning) for w in caught), 'ML_CONVERGENCE')
    info = dict(key=key, n=len(t), train_2026=(y.index[t].year==2026).sum(),
                fold_history=n, first_date=str(y.index[t[0]].date()), last_date=str(y.index[t[-1]].date()),
                last_label=y.end.iloc[t].max(), issue_min=y.issue.iloc[q].min(),
                last_complete_state=y.index[-1], retrospective=True,
                notices=sorted({w.category.__name__ for w in caught}))
    if key=='I60':
        open_rv = first.x.clock_now_rv
        u = t[open_rv.iloc[t].gt(0).to_numpy()]
        mult = float(np.median(y.target.iloc[u]/open_rv.iloc[u]))
        op = open_rv.iloc[q]
        ratio = (op*mult>l.PERSIST).astype(float).where((op>0)&l.PERSIST.gt(0))
        info['ratio'] = mult
    else:
        ratio = pd.Series(np.nan,index=l.index)
    return y.iloc[q],p,l,ratio,info


def settings(base,key):
    root = base/'variance/update'/key
    return dict(control=ref.settings(base,key), code=digest(Path(__file__)),
                inputs={p.parent.name:digest(p) for p in sorted(root.glob('*/issued.json'))},
                frame=digest(base/'variance/fixed24'/key/'issued.json'), operation='IN_SAMPLE')


def load(base,key,stage='fit26'):
    if stage!='fit26':
        return roll.load(base,key,stage)
    folder = base/'full_rv'/key
    r = read(folder/'issued.json')
    require(read(folder/'plan.json')['config']==settings(base,key) and
            r['lock']==digest(folder/'plan.json') and r['fit']['retrospective'] and
            r['fit']['train_2026']>0, 'FULL_RV_INTEGRITY')
    verify_files(folder,r['files'])
    t,p,l,s = (pd.read_parquet(folder/(k+'.parquet')) for k in ('clock','prob','level','ratio'))
    require(t.index.equals(p.index) and p.index.equals(l.index) and s.index.equals(l.index) and
            (t.index.year==2026).all() and p.shape[1]==213 and l.shape[1]==197, 'FULL_RV_AXIS')
    return t,p,l,s.OPEN_RATIO


def run(inputs,base,keys=None):
    raw = minute_history(inputs,base/'source')
    cal = pd.read_parquet(base/'source/calendar.parquet')
    panel = make_panel(raw,cal)
    external = ref.earlier.read_external(inputs)
    for k in keys or list(HORIZONS):
        path = base/'full_rv'/k
        path.mkdir(exist_ok=True,parents=True)
        if (path/'issued.json').exists():
            load(base,k)
            continue
        spec = settings(base,k)
        plan = path/'plan.json'
        if plan.exists():
            require(read(plan)['config']==spec,'FULL_RV_CONFIG')
        else:
            save(plan, dict(utc=now(),config=spec))
        print(now(),k,'BEGIN IN SAMPLE',flush=True)
        t,p,l,ratio,log = fit(panel,external,k,oof(base,k))
        old,probs,levels,_ = roll.load(base,k,'monthly')
        pd.testing.assert_frame_equal(t,old,check_exact=True,check_freq=False)
        require(probs.columns.equals(p.columns) and levels.columns.equals(l.columns) and
                np.isfinite(l[t.eligible]).all().all() and np.isfinite(p[t.eligible]).all().all()
                and (l[t.eligible]>0).all().all(), 'FULL_RV_COVERAGE')
        outputs = dict(clock=t,prob=p,level=l,ratio=ratio.to_frame('OPEN_RATIO'),score=ref.score(t,p,l))
        if k=='I60':
            outputs['comparison'] = ref.control_table(t,p,ratio)
        for name,f in outputs.items():
            f.to_parquet(path/(name+'.parquet'),compression='zstd')
        require(settings(base,k)==spec,'FULL_RV_CHANGED')
        save(path/'issued.json',dict(utc=now(),fit=log,lock=digest(plan),
              files={p.name:digest(p) for p in path.glob('*.parquet')}))
        load(base,k)
        print(now(),k,'IN SAMPLE FINISHED',p.shape,log,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('base',type=Path)
    parser.add_argument('keys',nargs='*')
    args = parser.parse_args()
    require(set(args.keys)<=set(HORIZONS),'RV_HORIZON')
    run(**vars(args))
