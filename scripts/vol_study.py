"""Volatility study with training-only cross fitting, a separate seal and a one-way query."""
from __future__ import annotations

import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from us500.core import (now, digest, read, require, save, code_hashes, ROOT, ONE)
from us500.lock import env, verify_files
from scripts.vol_sources import START, FENCE, END, load_tape, external
from scripts.vol_measure import production_panel, labels, HORIZONS, make_panel
from scripts.vol_features import design
from scripts.vol_models import fit_block, guarded_fit, har
from scripts.vol_pool import combine, conformal, qlike
from scripts.vol_spec import CATALOG, PARAMS, SIGN, LEVEL

MODULES = ['sources', 'measure', 'features', 'conditional', 'spec', 'models', 'pool', 'study']
WALKS = ['expanding', 'rolling']
FOLDS = ['2022-01', '2022-07', '2023-01', '2023-07', '2024-01', '2024-07']
POLICY = dict(
    **PARAMS,
    level_selection='Mean of equal-weighted training regime-year QLIKE / HAR loss, plus 0.20 times worst ratio.',
    class_selection='Mean of .60 balanced accuracy + .20 accuracy + .20 (1-Brier) minus .10 dispersion.',
    selection_period='Out-of-fold 2023+24 only. Both expanding and rolling. Earliest estimates from 2022.',
    ties='ID ascending. Final fit is expanding on 2020-24, no tuning or selection on 2025+.',
    count='All common complete M5 endpoint windows. Class missing on known target would be a miss.',
    calibration='Frozen smoothed residual ECDF. Three conditional quantiles on log sigma.',
    conformal='Separate HAR trained through 2023. Calibration in 2024. Adaptive step on calibration set only.',
    governance='No GO without fresh independent evidence. Network training held back until stability.',
    infer='DM and GW, HAC, stationary bootstrap and SPA, MCS and multiplicity. Annual scores descriptive.',
    audit='Check mature labels, recalculate target grid, compare truncated 2025 and single-origin runs.',
    main_criteria='Level vs all controls, direction >=.75 and balanced >=.75 at full common coverage.',
    endpoints='Decision by year of origin. Future must finish by 1 Dec 2026. Nonoverlapping diagnostics.',
    trial_size=(len(LEVEL)+len(SIGN))*len(HORIZONS),
)


def files(folder):
    return {f.relative_to(folder).as_posix(): digest(f) for f in sorted(folder.rglob('*')) if f.is_file()}


def code():
    sources = ['scripts/vol_'+m+'.py' for m in MODULES]+['scripts/mw_models.py', 'scripts/mw_features.py',
               'scripts/laboratorium.py', 'linux-rv.lock', 'windows-rv.lock']
    return {**code_hashes(), **{f: digest(ROOT/f) for f in sources}}


def environment():
    return dict(**env(), extra={k: version(k) for k in ('arch', 'statsmodels', 'patsy')})


def record(inputs, tape):
    meta = read(tape/'data.json')
    require(digest(inputs/'rv/provenance.json') == meta['sources'], 'PIT_SOURCE')
    verify_files(inputs/'quotes', meta['raw'])
    return dict(data=digest(tape/'data.json'), external=meta['sources'], training=meta['tape']['learn.parquet'],
                test=meta['tape']['blind.parquet'], archives=meta['raw'], clock='America/New_York')


def verify_plan(inputs, tape, dest):
    p = read(dest/'plan.json')
    require(p['sources'] == record(inputs, tape) and p['rules'] == POLICY and p['models'] == CATALOG and
            p['program'] == code() and p['environment'] == environment(), 'DESIGN_CHANGED')
    return p


def limited(truth, start, h):
    """Do not hand out the still immature or embargoed labels to a training operation."""
    cut = truth.iloc[:start].copy()
    require(start > h and cut.index.max().year <= 2024, 'TRAINING_YEARS')
    last = cut.index[-h:]
    cut.loc[last, ['target', 'actual', 'observed']] = np.nan
    cut.loc[last, ['eligible', 'complete']] = False
    cut.loc[last, 'end'] = pd.NaT
    return cut


def fit_period(p, x, truth, start, end, left):
    mature = limited(truth, start, HORIZONS[x.key])
    return fit_block(p, x, mature, start, end, left=left)


def past(train_index, first_query, h, levels, signs, truth):
    eligible = limited(truth, first_query, h).loc[train_index, 'eligible']
    history = train_index[eligible]
    return levels.loc[history], signs.loc[history], truth.loc[history]


def save_group(dest, payload):
    dest.mkdir(exist_ok=False, parents=True)
    for k, v in payload.items():
        v.to_parquet(dest/(k+'.parquet'), compression='zstd')


def rank_training(panels, truth):
    """Select without consulting a single evaluation-period label."""
    require(truth.index.max().year <= 2024, 'LATE_SELECTION')
    pooled = []
    diagnostics = []
    for mode in WALKS:
        for year in (2023, 2024):
            prices = panels[mode]['level']
            idx = truth.index[(truth.index.year == year) & truth.eligible]
            y, u = truth.target.loc[idx].to_numpy(), truth.actual.loc[idx].to_numpy().astype(int)
            require(len(idx) >= 25 and set(u) == {0, 1}, 'INTERNAL_OOF_COVERAGE')
            fore = prices.loc[idx, LEVEL].to_numpy()
            err = qlike(y[:, None], fore).mean(0)
            q = panels[mode]['prob'].loc[idx, SIGN].to_numpy()
            require(np.isfinite(q).all() and np.isfinite(err).all(), 'INTERNAL_MISSING')
            correct = (q >= .5) == u[:, None]
            balanced = .5*(correct[u == 1].mean(0)+correct[u == 0].mean(0))
            score = .60*balanced+.20*correct.mean(0)+.20*(1.-((q-u[:, None])**2).mean(0))
            frame = pd.DataFrame(dict(utility=score, ba=balanced, acc=correct.mean(0)), index=SIGN)
            frame.loc[LEVEL, 'loss'] = err
            frame['relative'] = frame.loss/frame.at['HAR', 'loss']
            frame['mode'], frame['year'], frame['n'] = mode, year, len(u)
            pooled.append(frame.rename_axis('id').reset_index())
            diagnostics.append(dict(mode=mode, year=year, n=len(u)))
    matrix = pd.concat(pooled, ignore_index=True)
    g = matrix.groupby('id', sort=True)
    selection = pd.DataFrame(dict(level=g.relative.mean()+.20*g.relative.max(),
                                  direction=g.utility.mean()-.10*g.utility.std(ddof=0)))
    winners = dict(level=selection.level.idxmin(), direction=selection.direction.idxmax())
    require(winners['level'] in LEVEL and winners['direction'] in SIGN, 'BAD_CHOICE')
    return winners, matrix, selection, diagnostics


def learn_one(inputs, tape, dest, key):
    verify_plan(inputs, tape, dest)
    folder = dest/'learn'/key
    folder.mkdir(parents=True, exist_ok=False)
    m = load_tape(tape)
    p = production_panel(m)
    e = external(inputs/'rv')
    x = design(p, e, key)
    y = labels(p, key)
    h = HORIZONS[key]
    boundaries = [int(y.index.searchsorted(v)) for v in FOLDS]+[len(y)]
    x.x.to_parquet(folder/'input.parquet')
    y.to_parquet(folder/'clock.parquet')
    raw = {w: ([], []) for w in WALKS}
    step = {w: [] for w in WALKS}
    for i, d in enumerate(FOLDS):
        start, end = boundaries[i:i+2]
        same = {}
        for mode in WALKS:
            left = max(0, start-756) if mode == 'rolling' else 0
            if left not in same:
                same[left] = fit_period(p, x, y, start, end, left)
            level, prob, info = same[left]
            hh, cc = raw[mode]
            meta = {}
            if d >= '2023-01':
                a, b = pd.concat(hh), pd.concat(cc)
                args = past(a.index, start, h, a, b, y)
                combo, meta = combine(*args, level, prob)
                step[mode].append(combo)
            hh.append(level)
            cc.append(prob)
            save(folder/(mode+'_'+d+'.json'), dict(base=info, pool=meta))
        print(now(), 'VOL_OOF', key, d, len(level), flush=True)
    panels = {}
    for mode in WALKS:
        a, b = raw[mode]
        panels[mode] = {k: pd.concat([r[k] for r in step[mode]]) for k in ['level', 'prob']}
        save_group(folder/mode, dict(raw=pd.concat(a), direct=pd.concat(b), **panels[mode]))
    choices, diagnostics, selection, counts = rank_training(panels, limited(y, len(y), h))
    diagnostics.to_parquet(folder/'internal.parquet')
    selection.to_parquet(folder/'utility.parquet')
    save(folder/'selection.json', dict(choices=choices, folds=counts, feature_groups=x.cols,
                                      cut=boundaries[-1], features=len(x.x.columns)))
    return key, choices


def tree_run(fn, inputs, tape, dest, jobs):
    if jobs == 1:
        return dict(fn(inputs, tape, dest, k) for k in HORIZONS)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        future = [pool.submit(fn, inputs, tape, dest, k) for k in HORIZONS]
        return dict(t.result() for t in future)


def train(inputs, tape, dest, jobs):
    dest.mkdir(exist_ok=False, parents=True)
    save(dest/'plan.json', dict(utc=now(), rules=POLICY, sources=record(inputs, tape),
                                models=CATALOG, program=code(), environment=environment()))
    choices = tree_run(learn_one, inputs, tape, dest, jobs)
    verify_plan(inputs, tape, dest)
    save(dest/'training.json', dict(utc=now(), choices=choices, plan=digest(dest/'plan.json'),
                                   files=files(dest/'learn')))
    print('VOL_TRAINING_ONLY', choices, flush=True)


def verify_training(inputs, tape, dest):
    plan = verify_plan(inputs, tape, dest)
    receipt = read(dest/'training.json')
    verify_files(dest/'learn', receipt['files'])
    require(receipt['plan'] == digest(dest/'plan.json') and plan['utc'] < receipt['utc'], 'TRAIN_PLAN')
    for key in HORIZONS:
        y = pd.read_parquet(dest/'learn'/key/'clock.parquet')
        require(y.index.max().year == 2024 and y.end.max().year == 2024, 'TEST_IN_TRAINING')
        require(read(dest/'learn'/key/'selection.json')['choices'] == receipt['choices'][key], 'CHOICE')
    return receipt['choices']


def evaluation_code():
    return {f: digest(ROOT/f) for f in ('scripts/vol_scores.py', 'scripts/vol_tests.py',
                                        'scripts/vol_verify.py', 'scripts/vol_evaluate.py')}


def freeze(inputs, tape, dest):
    keys = verify_training(inputs, tape, dest)
    require(not (dest/'opened.json').exists(), 'TEST_ALREADY_OPEN')
    save(dest/'frozen.json', dict(utc=now(), plan=digest(dest/'plan.json'),
        training=digest(dest/'training.json'), selection=keys, tests=evaluation_code(),
        evaluation='2025-01-02 through 2026-12-01', rules=POLICY))
    h = digest(dest/'frozen.json')
    (dest/'frozen.sha256').write_text(h+'\n', encoding='ascii')
    print('VOL_FROZEN', h, keys, flush=True)


def validate(inputs, tape, dest):
    require(digest(dest/'frozen.json') == (dest/'frozen.sha256').read_text('ascii').strip(), 'SEAL')
    receipt = read(dest/'frozen.json')
    require(receipt['selection'] == verify_training(inputs, tape, dest) and
            receipt['plan'] == digest(dest/'plan.json') and receipt['rules'] == POLICY and
            receipt['training'] == digest(dest/'training.json') and receipt['tests'] == evaluation_code(),
            'POST_FREEZE_CHANGE')
    return receipt['selection']


def proper_interval(panel, x, train, start, end):
    """Fixed 2020–23 HAR fit. Only mature residuals from the separate 2024 block."""
    cut = int(train.index.searchsorted('2024-01'))
    h = HORIZONS[x.key]
    earlier = limited(train, cut, h)
    tr = guarded_fit(earlier, cut, h)
    ix = np.arange(cut, end)
    point = har(x, panel, tr, ix, 0, cut-1, earlier.target.to_numpy()[tr])['HAR']
    point = np.maximum(.2*np.quantile(earlier.target.to_numpy()[tr], .01), point)
    valid = train.eligible.iloc[cut:start].to_numpy()
    forecasts = point[start-cut:]
    c, info = conformal(point[:start-cut][valid], train.target.iloc[cut:start].to_numpy()[valid], forecasts)
    return pd.DataFrame(dict(HAR_23=forecasts, **c), index=x.x.index[start:end]), info


def feed(panel, x, trained):
    start, end = len(trained), len(x.x)
    h = HORIZONS[x.key]
    tr = limited(trained, start, h)
    levels, sign, details = fit_block(panel, x, tr, start, end)
    return levels, sign, details


def query_run(panel, ext, folder, key):
    x = design(panel, ext, key)
    original = pd.read_parquet(folder/'input.parquet')
    y = pd.read_parquet(folder/'clock.parquet')
    require(list(x.x) == list(original) and len(original) == len(y), 'COLUMNS_CHANGED')
    np.testing.assert_allclose(x.x.iloc[:len(y)], original, rtol=1.e-9, atol=1.e-10, equal_nan=True)
    s = folder/'expanding'
    a, b = [pd.read_parquet(s/(name+'.parquet')) for name in ('raw', 'direct')]
    level, sign, info = feed(panel, x, y)
    h = HORIZONS[key]
    args = past(a.index, len(y), h, a, b, y)
    pred, meta = combine(*args, level, sign)
    calibrated, ci = proper_interval(panel, x, limited(y, len(y), h), len(y), len(x.x))
    pred['interval'] = calibrated.where(level.PERSIST.notna(), np.nan, axis=0)
    pred['features'] = x.x.iloc[len(y):]
    return pred, dict(training=info, pool=meta, split=ci)


def issue_one(inputs, tape, dest, key):
    m = load_tape(tape, True)
    p = production_panel(m, True)
    e = external(inputs/'rv', True)
    folder = dest/'learn'/key
    n = len(pd.read_parquet(folder/'clock.parquet'))
    out = dest/'predictions'/key
    p0, record_ = query_run(p, e, folder, key)
    save_group(out, p0)
    save(out/'final_fit.json', record_)
    checks = []
    for end in (n+1, int((e.index.year <= 2025).sum())):
        # Last allowed minute on the last query day. Exclude every subsequent quote.
        limit = p.calendar.open.iloc[end-1]+(60 if key == 'I60' else -5)*ONE
        truncated = m.loc[m.index < limit]
        prefix = make_panel(truncated, p.calendar.iloc[:end])
        test, _ = query_run(prefix, e.iloc[:end], folder, key)
        for group, d in test.items():
            same = p0[group].iloc[:end-n]
            require(same.index.equals(d.index) and same.columns.equals(d.columns), 'PREFIX_AXIS')
            np.testing.assert_allclose(same, d, rtol=1.e-7, atol=2.e-8, equal_nan=True, err_msg=key+' '+group)
            if group == 'prob':
                np.testing.assert_array_equal(same >= .5, d >= .5)
        checks.append(dict(through=e.index[end-1], last_minute=truncated.index.max(), limit=limit,
                      dates=end-n, level_cells=(end-n)*len(LEVEL), probability_cells=(end-n)*len(SIGN),
                      features=len(p0['features'].columns), discrepancies=0))
    print('VOL_PREFIX', key, [d['dates'] for d in checks], 'MATCH', flush=True)
    return key, checks


def predict(inputs, tape, dest, jobs):
    validate(inputs, tape, dest)
    save(dest/'opened.json', dict(utc=now(), frozen=digest(dest/'frozen.json')))
    checks = tree_run(issue_one, inputs, tape, dest, jobs)
    validate(inputs, tape, dest)
    save(dest/'issued.json', dict(utc=now(), opened=digest(dest/'opened.json'), checks=checks,
                                  files=files(dest/'predictions')))
    print('VOL_ISSUED', flush=True)


def confirmed(inputs, tape, dest):
    models = validate(inputs, tape, dest)
    f, o, i = [read(dest/(k+'.json')) for k in ('frozen', 'opened', 'issued')]
    require(f['utc'] < o['utc'] < i['utc'] and o['frozen'] == digest(dest/'frozen.json') and
            i['opened'] == digest(dest/'opened.json'), 'SEQUENCE')
    require(set(i['checks']) == set(HORIZONS) and all(len(v) == 2 and
            sum(z['discrepancies'] for z in v) == 0 for v in i['checks'].values()), 'REPLAY')
    verify_files(dest/'predictions', i['files'])
    return models


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['train', 'freeze', 'predict'])
    cli.add_argument('inputs', type=Path)
    cli.add_argument('tape', type=Path)
    cli.add_argument('experiment', type=Path)
    cli.add_argument('--jobs', default=2, choices=[1, 2, 3, 4], type=int)
    args = cli.parse_args()
    paths = (args.inputs, args.tape, args.experiment)
    if args.stage == 'freeze':
        freeze(*paths)
    else:
        (train if args.stage == 'train' else predict)(*paths, args.jobs)
