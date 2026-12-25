"""Train the MW extension on the original learning tape, then freeze all definitions before replay."""
from __future__ import annotations

import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import argparse
import gc
import numpy as np
import pandas as pd

from scripts.fixed_data import START, BOUNDARY, END, FENCE, train_sample
from scripts.fixed_experiment import (verify_freeze, full_tape, hashes,
                                      PANEL_MARKET)
from scripts.fixed_intraday import relabel, HORIZONS
from scripts.mw_features import endpoints, design
from scripts.mw_models import IDS, TITLES, GROUPS, statistics, build, issue
from us500.core import (now, digest, read, save, require, read_bars, schedule, ROOT, ONE, SEED)
from us500.lock import env, verify_files
from us500.metrics import hit, direction
from us500.economics import CASES

TARGETS = ['full', 't15', 't60', 't240']
CONTROL_IDS = ['UP', 'HIST', 'A5', 'A4', 'A6_GB', 'S14', 'PS14']
PROTOCOL = {
    'id': 'AF-MW-24-01',
    'previous_exposure': '2025 and 2026 are already known from earlier research. Exploratory only.',
    'train': '2020-2024. One scheduled day embargoed. Entire 2025-2026 query uses one frozen fit.',
    'unit': 'One forecast per scheduled NYSE session, issue 1ms before open. USA500IDXUSD CFD only.',
    'signal': '128 M5 returns between exact BID/ASK mid-closes ending at 09:25 ET, plus prior observations.',
    'missing': 'No price interpolation. Remove incomplete supports, break transitions. Missing prediction is a miss.',
    'fit': 'Train-only median for absent aggregate features, unknown labels excluded. Static coefficients.',
    'labels': 'Sign of open-to-exact-close midpoint change at 15m/60m/240m or regular close. No extension.',
    'selection': 'Expanding quarterly OOF predictions from 2022. Rank on 2023-24 by fixed utility, accuracy, ID.',
    'utility': '.60 accuracy + .20 worst year + .12 balanced + .08 (1-Brier) - .15 yearly standard deviation',
    'no_signal': 'Abstentions count as errors. Training utility charges .25 Brier units per missing signal.',
    'decision': 'UP if score >= 0.5, DOWN otherwise, abstain on missing. Scores are not calibrated forecasts.',
    'periods': ['2025', '2026 through 01 Dec', 'both'],
    'primary': 'full', 'target': .75, 'controls': CONTROL_IDS, 'hypotheses': TITLES,
    'technical': 'Check original time split, training-prefix equality, single-session replay and 2025 prefix.',
    'trials': len(IDS), 'horizons': TARGETS, 'alpha': .05, 'seed': int(SEED),
    'correction': 'Max one-sided paired p vs UP, HIST and A5 times 4*(3834+48). Both years are primary.',
    'family_size': 4*(3834+len(IDS)), 'block': 5, 'bootstrap': 5000, 'selected_bootstrap': 20000,
    'falsifier': 'Below ceil(.75*n) correct on the whole eligible sample rejects the directional target.',
    'rejection': 'No promotion without independent fresh data, risk checks and prospective paper.',
    'economy': dict(**PANEL_MARKET, prices={k: CASES[k] for k in ('base', 'stress')}),
    'risk': 'Identical per-model continuous account, no aggregate trading and no live orders.',
    'instrument': 'cash-settled research proxy on original owner prices. No VIX, no other features.',
}


def program():
    files = ['scripts/mw_'+tag+'.py' for tag in ('features', 'models', 'study')]
    return {f: digest(ROOT/f) for f in files}


def report_code():
    files = ['scripts/'+f+'.py' for f in ('mw_evaluate', 'fixed_verify')]
    return {f: digest(ROOT/f) for f in files}


def study_inputs(root):
    lock = verify_freeze(root, deep=False)
    first = read(root/'intake.json')
    keys = ['learn/M1.parquet', 'blind/M1.parquet', 'learn/calendar.csv', 'blind/calendar.csv']
    return dict(base=digest(root/'frozen.json'), data=lock['data'],
                tape={k: first['hashes'][k] for k in keys},
                train=digest(root/'train/provenance.json'), risk=digest(ROOT/'profiles/risk.json'))


def training_labels(root, tape):
    original = train_sample(root)
    require(tape.index.max() < FENCE and original.y.end_ts.max() < FENCE, 'CUTOFF')
    ob = {'full': original, **{k: relabel(original, tape, n) for k, n in HORIZONS.items()}}
    result = {}
    for key, sample in ob.items():
        v = sample.y
        require((v.loc[v.eligible, 'end_ts'] < FENCE).all() and
                v.index.max() < BOUNDARY, 'TRAINING_CLOCK')
        result[key] = v.y.where(v.eligible)
    frame = pd.DataFrame(result)
    frame.iloc[-1, :] = np.nan
    return frame


def select(y, p, years):
    """Same utility as the first experiment, with abstentions always in the denominator."""
    require(len(y) == len(p) == len(years) and set(years) == {2023, 2024}, 'SELECTION_YEARS')
    ok = np.isfinite(y)
    y, p, years = y[ok], p[ok], years[ok]
    correct = hit(y, p)
    acc = correct.mean(0)
    balanced = .5*(correct[y > 0].mean(0)+correct[y < 0].mean(0))
    yearly = np.array([correct[years == j].mean(0) for j in (2023, 2024)])
    brier = np.where(np.isfinite(p), (p-(y > 0).astype(float)[:, None])**2, .25)[y != 0].mean(0)
    value = .60*acc+.20*yearly.min(0)+.12*balanced+.08*(1.-brier)-.15*yearly.std(0)
    require(len(value) == len(IDS) and np.isfinite(value).all(), 'SELECTION_RANK')
    order = np.lexsort((np.asarray(IDS), -acc, -value))
    winners = {group: next(IDS[i] for i in order if IDS[i].startswith(group)) for group in GROUPS}
    return dict(choice=IDS[order[0]], by_family=winners)


def run_fold(data, stats, first, end, labels, oof):
    """Only mature targets are passed to issue(). Row first-1 is embargoed."""
    cut = first-1
    require(0 < cut < len(labels) and labels.index[cut-1] < BOUNDARY and
            data.index[cut-1] < data.index[first], 'LABEL_BOUNDARY')
    fold = build(data, stats, cut, end)
    values = {}
    clocks = []
    for key in TARGETS:
        train = labels[key].values[:cut].copy()
        lead = np.flatnonzero(np.isin(train, [-1., 1.]))
        output, n = issue(fold, train, oof[key][:cut, :32].copy())
        require(n == len(lead) and end-first == len(output), 'FOLD_DIMENSION')
        values[key] = output
        clocks.append(dict(horizon=key, n=n, first_label=str(data.index[lead[0]].date()),
                           last_label=str(data.index[lead[-1]].date()), embargo=str(data.index[cut].date()),
                           first_query=str(data.index[first].date()), last_query=str(data.index[end-1].date()),
                           fits=1, queries=end-first))
    return values, clocks


def train(root, dest):
    dest.mkdir(exist_ok=False, parents=True)
    inputs = study_inputs(root)
    save(dest/'plan.json', dict(utc=now(), inputs=inputs, protocol=PROTOCOL, code=program(),
                                environment=env(), phase='training_only'))
    verify_files(root, {k: v for k, v in inputs['tape'].items() if k.startswith('learn/')})
    tape = read_bars(root/'learn/M1.parquet')
    labels = training_labels(root, tape)
    clock = schedule(START, BOUNDARY-pd.Timedelta(days=1))
    require(clock.index.equals(labels.index) and labels.iloc[-1].isna().all(), 'TRAIN_DATES')
    data = design(endpoints(tape, clock))
    stats = statistics(data)
    path = dest/'learn'
    path.mkdir()
    data.quality.to_csv(path/'coverage.csv', index_label='date')
    oof = {key: np.full((len(labels), len(IDS)), np.nan) for key in TARGETS}
    clocks = []
    periods = clock.index.to_period('Q')
    for period in periods[clock.index.year >= 2022].unique():
        idx = np.flatnonzero(periods == period)
        first, end = idx[0], idx[-1]+1
        print(now(), 'CROSS_FIT', str(period), flush=True)
        p, times = run_fold(data, stats, first, end, labels, oof)
        for key in TARGETS:
            oof[key][first:end] = p[key]
        clocks.extend(times)
    review = (clock.index.year >= 2023) & (np.arange(len(clock)) < len(clock)-1)
    choices = {}
    for key in TARGETS:
        choices[key] = select(labels[key].to_numpy()[review], oof[key][review],
                              clock.index[review].year.to_numpy())
        pd.DataFrame(oof[key], columns=IDS, index=clock.index).to_parquet(path/(key+'.parquet'))
    pd.DataFrame(clocks).to_csv(path/'clock.csv', index=False)
    save(path/'selection.json', choices)
    save(dest/'training.json', dict(utc=now(), files=hashes(path), plan=digest(dest/'plan.json'),
                                     sessions=len(clock), train_through=str(labels.index[-2].date())))
    print('MW_TRAINED', len(IDS), len(TARGETS), choices, flush=True)



def checked_training(root, dest):
    plan = read(dest/'plan.json')
    trained = read(dest/'training.json')
    require(plan['inputs'] == study_inputs(root) and plan['code'] == program()
            and plan['protocol'] == PROTOCOL and plan['environment'] == env(), 'TRAIN_CONTRACT')
    require(trained['plan'] == digest(dest/'plan.json') and
            plan['utc'] < trained['utc'], 'TRAIN_RECEIPT')
    verify_files(dest/'learn', trained['files'])
    return read(dest/'learn/selection.json')


def freeze(root, dest):
    require(not (dest/'opened.json').exists(), 'TEST_EXISTS')
    choices = checked_training(root, dest)
    save(dest/'frozen.json', dict(utc=now(), plan=digest(dest/'plan.json'), models=program(),
                                  training=digest(dest/'training.json'), evaluation=report_code(),
                                  choices=choices, target=PROTOCOL['target']))
    with (dest/'frozen.sha256').open('x', encoding='ascii') as f:
        f.write(digest(dest/'frozen.json')+'\n')
    print('MW_FROZEN', digest(dest/'frozen.json'), choices, flush=True)


def validate(root, dest):
    choices = checked_training(root, dest)
    f = read(dest/'frozen.json')
    require(digest(dest/'frozen.json') == (dest/'frozen.sha256').read_text('ascii').strip()
            and f['models'] == program() and f['evaluation'] == report_code()
            and f['training'] == digest(dest/'training.json') and f['plan'] == digest(dest/'plan.json')
            and f['choices'] == choices and read(dest/'training.json')['utc'] < f['utc'], 'MW_LOCK')
    return choices


def compare_design(left, right):
    n = len(left.index)
    require(right.index[:n].equals(left.index), 'PREFIX_DATES')
    pd.testing.assert_frame_equal(left.quality, right.quality.iloc[:n])
    np.testing.assert_allclose(left.context, right.context[:n], rtol=0., atol=1e-10, equal_nan=True)
    for k in left.waves:
        np.testing.assert_allclose(left.waves[k], right.waves[k][:n], rtol=0., atol=1e-10, equal_nan=True)
    for k in left.symbols:
        np.testing.assert_array_equal(left.symbols[k], right.symbols[k][:n])
    return dict(observations=n, feature_columns=sum(a.shape[1] for a in left.waves.values())+
                left.context.shape[1], chains=len(left.symbols), discrepancies=0)


def predict(root, dest):
    validate(root, dest)
    verify_files(root, read(dest/'plan.json')['inputs']['tape'])
    require(not (dest/'scored.json').exists(), 'OUTCOMES_ALREADY_SCORED')
    save(dest/'opened.json', dict(utc=now(), frozen=digest(dest/'frozen.json')))
    path = dest/'predictions'
    path.mkdir(exist_ok=False)
    tape = read_bars(root/'learn/M1.parquet')
    labels = training_labels(root, tape)
    n = len(labels)
    cal = schedule(START, END)
    full = full_tape(root)
    data = design(endpoints(full, cal))
    check = compare_design(design(endpoints(tape, cal.iloc[:n])), data)
    require(data.index[:n].equals(labels.index) and (data.index[n:] >= BOUNDARY).all(), 'TEST_CALENDAR')
    oof = {}
    for key in TARGETS:
        frame = pd.read_parquet(dest/'learn'/(key+'.parquet'))
        require(frame.index.equals(labels.index) and list(frame) == IDS, 'OOF_ID')
        oof[key] = frame.to_numpy()
    values, times = run_fold(data, statistics(data), n, len(cal), labels, oof)
    for key in TARGETS:
        p = pd.DataFrame(values[key], index=cal.index[n:], columns=IDS)
        p.to_parquet(path/(key+'.parquet'), compression='zstd')
    pd.DataFrame(times).to_csv(path/'clock.csv', index=False)
    data.quality.iloc[n:].to_csv(path/'coverage.csv', index_label='date')
    save(dest/'issued.json', dict(utc=now(), files=hashes(path), opened=digest(dest/'opened.json'),
                                  n=len(cal)-n, model_count=len(IDS)))
    # Rebuild twice, once with only the first test morning and once with all of 2026 removed.
    checks = []
    for end in (n+1, int((cal.index.year <= 2025).sum())):
        when = cal.open.iloc[end-1]-5*ONE
        truncated = full.loc[full.index < when]
        partial = design(endpoints(truncated, cal.iloc[:end]))
        features = compare_design(partial, data)
        rerun, _ = run_fold(partial, statistics(partial), n, end, labels, oof)
        for key in TARGETS:
            a = values[key][:end-n]
            b = rerun[key]
            np.testing.assert_array_equal(direction(a), direction(b))
            np.testing.assert_allclose(a, b, atol=1.e-9, rtol=0., equal_nan=True)
        checks.append(dict(through=str(cal.index[end-1].date()), latest_input=truncated.index.max(),
                           forecast_cells=(end-n)*len(IDS)*len(TARGETS), different=0, **features))
        del partial
        gc.collect()
    save(dest/'replay.json', dict(utc=now(), issued=digest(dest/'issued.json'), training=check, checks=checks))
    print('MW_REPLAY_MATCH', checks, flush=True)


def confirm(root, dest):
    choices = validate(root, dest)
    f, o, i, r = [read(dest/(k+'.json')) for k in ('frozen', 'opened', 'issued', 'replay')]
    require(f['utc'] < o['utc'] < i['utc'] < r['utc'] and o['frozen'] == digest(dest/'frozen.json')
            and i['opened'] == digest(dest/'opened.json') and r['issued'] == digest(dest/'issued.json')
            and len(r['checks']) == 2 and not any(k['different'] for k in r['checks']), 'ISSUED_FIRST')
    verify_files(dest/'predictions', i['files'])
    return choices


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['train', 'freeze', 'predict'])
    cli.add_argument('base', type=Path)
    cli.add_argument('experiment', type=Path)
    args = cli.parse_args()
    {'train': train, 'freeze': freeze, 'predict': predict}[args.stage](args.base, args.experiment)

