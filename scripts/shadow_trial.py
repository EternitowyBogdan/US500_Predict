"""Preregister one frozen F6 study and replay six independent controls offline."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import platform
import numpy as np
import pandas as pd

from scripts import shadow_seed as seed, shadow_six as six, shadow_f6 as f6, shadow_guard as guard
from us500.core import ROOT, code_hashes, digest, now, read, require, save, schedule
from us500.history import example_labels
from us500.lock import verify_files

NBOOT = 20000
BLOCK = 10
SEED = 26001226
FILES = ('prices', 'i60', 'f6', 'update', 'truth')
TEST_START = '2026-01-01'


def recipe():
    return dict(name=f6.VERSION, scope='Retrospective. 2026 repeatedly seen during prior model selection. No lockbox.',
        price=list(seed.PRICES), variance=list(seed.RISKS),
        primary='Two independent issuance times Open-24h, Close-24h. ST19_1_0 Open retained. '
                'Use the sign of the ST19 pair. Latest scheduled XGB I60 issued by Close-24h. '
                'Missing input, missing label or stale open-market feed cannot be replaced.',
        update='Separate 10:30 ET conditional update using the observed open, first hour and same-day XGB. '
               'Compare against the carried price at 10:30. Never replace the two 24h levels.',
        fit='Expand daily from 2020, exclude last session and labels ending at or after issuance. '
            'I60 expanding monthly in 2026, historical OOF from 2022. No current-sample calibration.',
        training_start='2020-01-01', evaluation_start=TEST_START, instrument='Dukascopy USA500IDXUSD CFD',
        magnitude=dict(target='log1p(10000*abs(C-O)/O)', function='Huber IRLS with ridge and median shift',
                       penalty=f6.PENALTY, clip=f6.CLIP, iterations=f6.ITERATIONS, min_train=f6.MINIMUM,
                       xgb_block=f6.XGB_FEATURES),
        coverage='Report both all XNYS sessions and matched forecasts. Direction and OK counted separately. '
                 'Allow explicitly marked, stale last observed state outside XNYS hours. No new quotes inferred.',
        metrics=['sign', 'sign and |pred-real| <= 0.05 |pred|', 'coverage', 'balanced accuracy',
                 'MCC', 'MAE of change', 'MAE of size', 'min/max/mean/median/population SD of absolute error',
                 'O and C MAE', 'RV direction vs previous second hour only', 'SPX endpoint check separately'],
        inference=dict(method='paired circular block bootstrap over scheduled sessions on the same valid dates',
                       draws=NBOOT, block=BLOCK, seed=SEED, family=3,
                       primary=['F6 minus ST19 OK pp', 'ST19 minus F6 absolute size MAE in points',
                                'no-XGB minus F6 absolute size MAE in points'],
                       eligibility='All three simultaneous lower bounds above zero required to claim an improvement. '
                                   'Other comparisons diagnostic only, previous selection uncorrected.'),
        falsifier='No improvement claim if any primary bound includes zero, or if reconciliation or timing fails.',
        status='No promotion even if improvements are observed. No financial or profitability conclusion.',
        mode=guard.MODE, trade_decision=guard.DECISION, trials=1)


def source():
    acts = ('shadow_seed.py', 'shadow_six.py', 'shadow_f6.py', 'shadow_guard.py',
            'shadow_trial.py', 'shadow_metrics.py')
    files = [p for p in (ROOT/'scripts').glob('*.py') if not p.name.startswith('shadow') or p.name in acts]
    return {**code_hashes(), **{str(p.relative_to(ROOT).as_posix()): digest(p) for p in sorted(files)}}


def configuration(folder):
    m = seed.manifest(folder)
    return dict(protocol=recipe(), code=source(), seed=digest(folder/'seed.json'), data=m['inputs'],
                end=m['last_session'], platform=platform.system(), python=platform.python_version(),
                packages={p: str(import_module(p).__version__) for p in ('numpy', 'pandas', 'scipy', 'sklearn',
                          'xgboost', 'exchange_calendars', 'pyarrow', 'pywt')})


def seal(folder, dest):
    config = configuration(folder)
    dest.mkdir(exist_ok=False, parents=True)
    save(dest/'plan.json', dict(utc=now(), config=config))
    print('REGISTERED', dest.name, digest(dest/'plan.json'), flush=True)


def outputs(dest):
    mark = read(dest/'completed.json')
    require(mark['plan'] == digest(dest/'plan.json'), 'PLAN_CHANGED')
    verify_files(dest, mark['files'])
    return {k: pd.read_parquet(dest/(k+'.parquet')) for k in FILES}


def replay(folder, dest):
    params = configuration(folder)
    require(read(dest/'plan.json')['config'] == params, 'TRIAL_CHANGED')
    lock = digest(dest/'plan.json')
    save(dest/'started.json', dict(utc=now(), lock=lock))
    tape, ext, models = seed.tables(folder)
    cal = schedule(params['protocol']['training_start'], params['end'])
    print(now(), 'PRICE OPEN', flush=True)
    price = six.prices(tape, cal, models, 'open')
    print(now(), 'PRICE CLOSE', flush=True)
    price = price.join(six.prices(tape, cal, models, 'close'), validate='one_to_one')
    for side in ('open', 'close'):
        price['state_'+side] = [guard.quote_state(cal, a, b) for a, b in
            zip(price['origin_'+side], price['anchor_'+side], strict=True)]
    print(now(), 'RV I60', flush=True)
    panel = six.vol_panel(tape, cal)
    vol = six.volatility(panel, ext.loc[cal.index])
    truth = example_labels(tape, cal)
    require(price.index.equals(cal.loc[TEST_START:].index), 'TEST_SESSIONS')
    print(now(), 'F6', flush=True)
    main = f6.forecasts(panel, vol, truth, price, f6.PRIMARY)
    update = f6.forecasts(panel, vol, truth, price, f6.UPDATE)
    require((main.xgb_at <= price.origin_close).all() and (main.issued == price.origin_close).all()
            and (update.xgb_at == update.issued).all() and (update.issued > truth.open_ts.loc[price.index]).all(),
            'F6_ORIGIN')
    mark = seed.manifest(folder)
    verify_files(folder, mark['checks'])
    # The first read of the held reference files occurs after forecasting.
    registered = pd.read_parquet(folder/'control.parquet')
    diffs = six.reconcile(registered, price, vol)
    cash = pd.read_parquet(folder/'reference.parquet')
    target = truth.loc[price.index, ['open_ts', 'end_ts', 'o', 'c', 'eligible']]
    pd.testing.assert_frame_equal(cash[['o', 'c']], target[['o', 'c']], check_exact=True, check_freq=False)
    y = target.join(cash.drop(columns=['o', 'c']))
    for name, table in zip(FILES, [price, vol.loc[price.index], main, update, y], strict=True):
        require(table.index.equals(price.index), 'OUTPUT_AXIS')
        table.to_parquet(dest/(name+'.parquet'), compression='zstd')
    require(configuration(folder) == params and digest(dest/'plan.json') == lock, 'SOURCE_DRIFT')
    save(dest/'completed.json', dict(plan=lock, utc=now(), reconciliation=diffs, days=len(price),
             files={p.name: digest(p) for p in sorted(dest.iterdir()) if p.name != 'plan.json'}))
    print('REPLAYED', len(price), 'MAX DIFF', max(diffs.values()), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('action', choices=['seal', 'replay'])
    a.add_argument('folder', type=Path)
    a.add_argument('dest', type=Path)
    opts = a.parse_args()
    (seal if opts.action == 'seal' else replay)(opts.folder, opts.dest)
