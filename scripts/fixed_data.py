"""Fixed US500 split. Train from the two original sides. Keep the 2025+ tape separate."""
from pathlib import Path
import argparse
import gc
import numpy as np
import pandas as pd

from us500.core import (schedule, require, save, read, now, digest, ROOT, PLAN, code_hashes, read_bars)
from us500.ingest import read_side, check_quotes, audit_rth
from us500.prepare import assemble, store
from us500.lock import env, verify_files
from us500.walk import Sample
from scripts.laboratorium import find_sides

BOUNDARY = pd.Timestamp('2025-01-01')
FENCE = BOUNDARY.tz_localize('UTC')
START = pd.Timestamp('2020-01-01')
END = pd.Timestamp('2026-12-01')
PRIMARY = 'full'
PROTOCOL = dict(
    id='US500-FIXED-24-01', series='USA500IDXUSD BID and ASK M1 only',
    train=['2020-01-01', '2024-12-31'], test=['2025-01-01', '2026-12-01'],
    unit='one forecast per XNYS date, pre-open T-1ms, last closed minute at T-60s',
    label='sign of midpoint close minus midpoint open, rounded to six decimal places',
    denominator='all eligible sessions, abstention and flat score zero, missing endpoints excluded',
    primary='full', refit_in_test=False, embargo_sessions=1,
    lookback='all history through 2024 for final full readouts, cross-fitted training inputs for pools',
    comparisons=['full 2020-24, regenerate outcome-dependent GP batch proposals on training only',
                 'catalog: same long window with archived candidate IDs for comparability only',
                 'native: archived IDs and native trailing windows ending in training only'],
    selection='highest existing utility on cross-fitted 2023-2024 training predictions, ties by accuracy then ID',
    models_per_panel=3834, alpha=.05, seed=5002026, target=.75,
    statistics='paired 5-session blocks vs UP, HIST and A5, Bonferroni, block sign maximum, 10 and 20 sensitivity',
    historical_reuse='Prior research has already inspected these dates. No prospectively untouched period.',
    purpose='offline research only, no orders',
)


def split(raw):
    require(raw.index.is_monotonic_increasing and raw.index.is_unique and
            str(raw.index.tz) == 'UTC', 'UTC_MINUTES_REQUIRED')
    train, test = raw.loc[raw.index < FENCE], raw.loc[raw.index >= FENCE]
    require(len(train) and len(test) and train.index.max() < FENCE <= test.index.min(), 'SPLIT')
    require(train.index.min() >= START.tz_localize('UTC') and
            test.index.max() < (END + pd.Timedelta(days=1)).tz_localize('UTC'), 'DATE_RANGE')
    return train, test


def verify_train(d):
    require(d.ix.equals(schedule(START, BOUNDARY - pd.Timedelta(days=1)).index), 'TRAIN_CALENDAR')
    require(d.ix.max() < BOUNDARY and d.y.end_ts.max() < FENCE, 'TRAIN_CUTOFF')
    require(PLAN['embargo_sessions'] == PROTOCOL['embargo_sessions'] == 1, 'EMBARGO')
    return d


def train_sample(root):
    return verify_train(Sample.development(root/'train'))


def verify_inputs(root):
    rec = read(root/'intake.json')
    require(read(root/'design.json')['protocol'] == PROTOCOL, 'DIFFERENT_SPLIT')
    require(rec['design'] == digest(root/'design.json'), 'DESIGN_CHANGED')
    verify_files(root, rec['hashes'])
    return rec


def intake(inputs, root):
    root.mkdir(exist_ok=False, parents=True)
    b, a = find_sides(inputs/'quotes')
    require(len(a) == len(b) == 1, 'EXPECT_ONE_ARCHIVE_PER_SIDE')
    ids = {x.name: digest(x) for x in b+a}
    for path in ('spy.csv','spy.json','fx.csv','fx.json','legacy_slots.json'):
        ids[path] = digest(inputs/path)
    save(root/'design.json', dict(utc=now(), protocol=PROTOCOL, inputs=ids, env=env(),
                                  sources=code_hashes(), adapter=digest(Path(__file__))))
    bid, bi = read_side(b, 'bid')
    ask, ai = read_side(a, 'ask')
    require(bid.index.equals(ask.index) and not bi['duplicates'] and not ai['duplicates'], 'PAIRED_TIME')
    raw, qa, invalid = check_quotes(pd.concat([bid, ask], axis=1))
    require(len(invalid) == 0 and not qa['after_stop'] and not qa['before_start'], 'INVALID_OR_OUTSIDE')
    del bid, ask
    tr, te = split(raw)
    sessions = schedule(START, END)
    parts = {}
    files = ['design.json']
    for name, tape, dates in [('learn',tr,sessions.loc[:'2024']), ('blind',te,sessions.loc['2025':])]:
        folder = root/name
        parts[name] = audit_rth(tape, dates, folder)
        require(parts[name]['sessions_full'] == parts[name]['sessions_in_range'], 'INCOMPLETE_RANGE')
        tape.to_parquet(folder/'M1.parquet', compression='zstd')
        files.extend(str(x.relative_to(root).as_posix()) for x in folder.iterdir())
        print(name, len(tape), len(dates), parts[name]['eligible'], flush=True)
    del tr, te, raw
    gc.collect()
    # Read the isolated training tape back from disk. No previously fitted coefficients enter here.
    raw = read_bars(root/'learn/M1.parquet')
    require(raw.index.max() < FENCE, 'TRAINING_ONLY')
    d, daily = assemble(raw, sessions.loc[:'2024'])
    verify_train(d)
    store(root/'train', d, daily, digest(root/'learn/M1.parquet'), dict(split=PROTOCOL['id']))
    files += ['train/provenance.json']
    save(root/'intake.json', dict(utc=now(), sides={'bid':bi, 'ask':ai}, quality=qa,
                                 split=parts, design=digest(root/'design.json'),
                                 hashes={k:digest(root/k) for k in files}))
    print('TRAIN_TAPE_READY', d.x.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    intake(args.inputs, args.run)
