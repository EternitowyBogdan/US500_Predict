"""Independent, fixed-training extension. Only training data are opened before model and protocol freeze."""
from __future__ import annotations

import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scripts import vol_study as first
from scripts.rv2_contract import POLICY, IDS, registry
from scripts.rv2_bank import make_input, start_fit, distribution, reviewed_splits
from scripts.vol_sources import START, FENCE, END, load_tape, external
from scripts.vol_measure import make_panel, production_panel, labels, HORIZONS
from scripts.vol_pool import qlike
from us500.core import ROOT, now, digest, save, read, require, schedule, ONE
from us500.lock import verify_files

PARTS = ['contract', 'arch', 'latent', 'risk', 'signal', 'flexible', 'direct', 'bank', 'study']


def source_code():
    extra = ['scripts/rv2_'+k+'.py' for k in PARTS]+['scripts/vol_catalog.py']
    return {**first.code(), **{f: digest(ROOT/f) for f in extra}}


def plan(inputs, rv):
    # The reference study's selection was learned without test data. No test scores enter the ranking.
    first.verify_training(inputs, rv/'tape', rv/'study')
    return dict(models=registry(), rules=POLICY, data=first.record(inputs, rv/'tape'), code=source_code(),
                environment=first.environment(), previous_train=digest(rv/'study/training.json'))


def validate_plan(inputs, rv, dest):
    expected = read(dest/'plan.json')
    expected.pop('utc')
    require(expected == plan(inputs, rv), 'RV2_ORIGINAL_INPUTS')


def ranking(clock, folds, study, key):
    """Same utility as the first cycle, using its fixed training-only HAR as a common denominator."""
    require(clock.index.max().year <= 2024, 'TEST_BEFORE_SELECTION')
    rows = []
    for mode in first.WALKS:
        har = pd.read_parquet(study/'learn'/key/mode/'raw.parquet', columns=['HAR'])
        for year in (2023, 2024):
            dates = clock.index[(clock.index.year == year) & clock.eligible]
            d = clock.loc[dates]
            y = d.target.to_numpy()
            truth = d.actual.to_numpy(int)
            level = folds[mode]['level'].loc[dates].to_numpy()
            p = folds[mode]['prob'].loc[dates].to_numpy()
            require(np.isfinite(level).all() and np.isfinite(p).all() and set(truth) == {0, 1}
                    and len(truth) >= 25, 'RV2_COMMON_TRAIN')
            good = (p >= .5) == truth[:, None]
            acc = good.mean(0)
            balanced = .5*(good[truth == 1].mean(0)+good[truth == 0].mean(0))
            brier = ((p-truth[:, None])**2).mean(0)
            utility = .60*balanced+.20*acc+.20*(1.-brier)
            reference = qlike(y, har.loc[dates, 'HAR'].to_numpy()).mean()
            loss = qlike(y[:, None], level).mean(0)
            rows.append(pd.DataFrame(dict(id=IDS, scheme=mode, year=year, n=len(y), loss=loss,
                                  relative=loss/reference, utility=utility)))
    evidence = pd.concat(rows, ignore_index=True)
    by = evidence.groupby('id', sort=True)
    relative = by.relative.mean()+.20*by.relative.max()
    utility = by.utility.mean()-.10*by.utility.std(ddof=0)
    return dict(level=relative.idxmin(), direction=utility.idxmax()), evidence


def fit(data, clock, key, start, end, left):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = start_fit(data, clock, key, start, end, left)
    return result


def do_train(inputs, rv, dest, key):
    raw = load_tape(rv/'tape')
    panel = production_panel(raw)
    ext = external(inputs/'rv')
    folder = dest/'learn'/key
    folder.mkdir(parents=True, exist_ok=False)
    y = labels(panel, key)
    expected = pd.read_parquet(rv/'study/learn'/key/'clock.parquet')
    pd.testing.assert_frame_equal(y, expected, check_exact=True, check_freq=False)
    data = make_input(panel, ext, key)
    h = HORIZONS[key]
    limits = [int(y.index.searchsorted(s)) for s in first.FOLDS]+[len(y)]
    outputs, raw_fits = {k: [] for k in first.WALKS}, {k: [] for k in first.WALKS}
    for i, stamp in enumerate(first.FOLDS):
        start, end = limits[i:i+2]
        same = {}
        for mode in first.WALKS:
            left = max(0, start-756) if mode == 'rolling' else 0
            if left not in same:
                same[left] = fit(data, y, key, start, end, left)
            levels, report = same[left]
            info = {}
            if stamp >= '2023-01':
                hist = pd.concat(raw_fits[mode])
                prediction, info = distribution(hist, y, start, h, levels, data['ref'].iloc[start:end])
                outputs[mode].append(prediction)
            raw_fits[mode].append(levels)
            save(folder/f'{mode}_{stamp}.json', dict(fit=report, calibration=info))
        print('RV2_TRAIN', key, stamp, flush=True)
    folds = {}
    for mode in first.WALKS:
        group = {name: pd.concat([v[name] for v in outputs[mode]]) for name in ('level', 'prob')}
        first.save_group(folder/mode, dict(raw=pd.concat(raw_fits[mode]), **group))
        folds[mode] = group
    choice, record = ranking(y, folds, rv/'study', key)
    record.to_parquet(folder/'internal.parquet', index=False)
    save(folder/'selection.json', choice)
    save(folder/'cpcv.json', reviewed_splits(y, h))
    return key, choice


def workers(fn, inputs, rv, dest, jobs):
    require(1 <= jobs <= 4, 'WORKER_COUNT')
    if jobs == 1:
        return dict(fn(inputs, rv, dest, k) for k in HORIZONS)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(fn, inputs, rv, dest, k) for k in HORIZONS]
        return dict(t.result() for t in tasks)


def train(inputs, rv, dest, jobs=3):
    dest.mkdir(parents=True, exist_ok=False)
    save(dest/'plan.json', dict(utc=now(), **plan(inputs, rv)))
    choices = workers(do_train, inputs, rv, dest, jobs)
    validate_plan(inputs, rv, dest)
    save(dest/'training.json', dict(utc=now(), plan=digest(dest/'plan.json'), selection=choices,
         files=first.files(dest/'learn')))
    print('RV2_TRAINED', choices, flush=True)


def trained(inputs, rv, dest):
    validate_plan(inputs, rv, dest)
    meta = read(dest/'training.json')
    require(read(dest/'plan.json')['utc'] < meta['utc'] and meta['plan'] == digest(dest/'plan.json'),
            'RV2_TRAIN_SEQUENCE')
    verify_files(dest/'learn', meta['files'])
    choices = meta['selection']
    for key, h in HORIZONS.items():
        folder = dest/'learn'/key
        require(read(folder/'selection.json') == choices[key] and len(read(folder/'cpcv.json')) == 10 and
                all(x in IDS for x in choices[key].values()), 'RV2_SELECTION')
        for mode in first.WALKS:
            for stamp in first.FOLDS:
                rec = read(folder/f'{mode}_{stamp}.json')
                row = rec['fit']
                require(row['last']+h < row['start'] and pd.Timestamp(row['last_outcome']) <
                        pd.Timestamp(row['embargo']) and pd.Timestamp(row['first_query']).year <= 2024,
                        'RV2_TRAIN_CLOCK')
                if rec['calibration']:
                    require(pd.Timestamp(rec['calibration']['end']) < pd.Timestamp(row['embargo']),
                            'RV2_CALIBRATION')
    return choices


def scorer():
    return {k: digest(ROOT/'scripts'/k) for k in ('rv2_evaluate.py', 'vol_evaluate.py', 'vol_scores.py',
                                                       'vol_tests.py', 'vol_verify.py')}


def freeze(inputs, rv, dest, jobs=1):
    choices = trained(inputs, rv, dest)
    require(not (dest/'opened.json').exists(), 'RV2_ALREADY_OPEN')
    save(dest/'frozen.json', dict(utc=now(), plan=digest(dest/'plan.json'),
        training=digest(dest/'training.json'), selection=choices, scoring=scorer(), rules=POLICY))
    h = digest(dest/'frozen.json')
    (dest/'frozen.sha256').write_text(h+'\n', encoding='ascii')
    print('RV2_FROZEN', h, flush=True)


def valid(inputs, rv, dest):
    require(digest(dest/'frozen.json') == (dest/'frozen.sha256').read_text('ascii').strip(), 'RV2_SEAL')
    receipt = read(dest/'frozen.json')
    require(receipt['selection'] == trained(inputs, rv, dest) and receipt['rules'] == POLICY and
            receipt['plan'] == digest(dest/'plan.json') and receipt['training'] == digest(dest/'training.json')
            and receipt['scoring'] == scorer(), 'RV2_FREEZE')
    return receipt['selection']


def query(tape, calendar, ext, rv, dest, key):
    """Pass in the stored training clock, never evaluation labels."""
    y = pd.read_parquet(rv/'study/learn'/key/'clock.parquet')
    n = len(y)
    require(y.index.max().year == 2024 and y.index.equals(calendar.index[:n]) and
            calendar.index[n] >= FENCE, 'RV2_NO_TEST_Y')
    data = make_input(make_panel(tape, calendar), ext.loc[calendar.index], key)
    lvl, fit_info = fit(data, y, key, n, len(calendar), 0)
    oof = pd.read_parquet(dest/'learn'/key/'expanding/raw.parquet')
    prediction, info = distribution(oof, y, n, HORIZONS[key], lvl, data['ref'].iloc[n:])
    return prediction, dict(fit=fit_info, calibration=info)


def prefix(full, earlier):
    cells = 0
    for name in ('level', 'prob', 'q05', 'q50', 'q95'):
        a, b = full[name].iloc[:len(earlier[name])], earlier[name]
        require(a.index.equals(b.index) and list(a) == list(b) == IDS, 'RV2_PREFIX_DATES')
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1.e-7, atol=2.e-8, equal_nan=True,
                                   err_msg='RV2_PREFIX_'+name)
        if name == 'prob':
            np.testing.assert_array_equal(a.ge(.5), b.ge(.5))
        cells += int(b.size)
    return cells


def do_issue(inputs, rv, dest, key):
    tape = load_tape(rv/'tape', True)
    calendar = schedule(START, END)
    ext = external(inputs/'rv', True)
    data, fit_info = query(tape, calendar, ext, rv, dest, key)
    path = dest/'issued'/key
    first.save_group(path, data)
    save(path/'fit.json', fit_info)
    checks = []
    n = len(calendar)-len(data['prob'])
    for finish in (n+1, int((calendar.index.year <= 2025).sum())):
        seen = calendar.iloc[:finish]
        cut = seen.open.iloc[-1]+(60 if key == 'I60' else -5)*ONE
        previous, _ = query(tape.loc[tape.index < cut], seen, ext, rv, dest, key)
        checks.append(dict(end=str(seen.index[-1].date()), cut=cut, cells=prefix(data, previous), different=0))
    print('RV2_PREFIX_OK', key, flush=True)
    return key, checks


def issue(inputs, rv, dest, jobs=3):
    valid(inputs, rv, dest)
    save(dest/'opened.json', dict(utc=now(), frozen=digest(dest/'frozen.json')))
    checks = workers(do_issue, inputs, rv, dest, jobs)
    save(dest/'issued.json', dict(utc=now(), opened=digest(dest/'opened.json'), checks=checks,
                                  files=first.files(dest/'issued')))


def confirmed(inputs, rv, dest):
    choices = valid(inputs, rv, dest)
    f, o, i = [read(dest/(k+'.json')) for k in ('frozen', 'opened', 'issued')]
    require(f['utc'] < o['utc'] < i['utc'] and o['frozen'] == digest(dest/'frozen.json') and
            i['opened'] == digest(dest/'opened.json') and set(i['checks']) == set(HORIZONS) and
            all(len(a) == 2 and not any(v['different'] for v in a) for a in i['checks'].values()), 'RV2_ORDER')
    verify_files(dest/'issued', i['files'])
    return choices


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['train', 'freeze', 'predict'])
    for field in ('inputs', 'rv', 'dest'):
        cli.add_argument(field, type=Path)
    cli.add_argument('--jobs', type=int, default=3, choices=[1, 2, 3, 4])
    args = vars(cli.parse_args())
    {'train': train, 'freeze': freeze, 'predict': issue}[args.pop('stage')](**args)

