"""Replay the years before the OOF registry, separately from selection or validation.

The primary journey stays untouched. This optional diagnostic counts every eligible
warm-up date. It cannot consume the test directory or change any saved score.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from us500.core import PLAN, code_hashes, digest, now, read, require, save
from us500.walk import Sample
from us500.board import legacy
from us500.pools import apply_pools
from us500.transfer import verify_recipe

EARLY_END = '2021-12-31'
OOF_START = '2022-01-01'


class EarlySample(Sample):
    """Reuse the original fold and embargo rules with a restricted evaluation clock."""
    def folds(self, win, step, start=PLAN['first_day'], limit=EARLY_END):
        require(pd.Timestamp(start) <= pd.Timestamp(limit) < pd.Timestamp(OOF_START), 'WARMUP_ONLY')
        return super().folds(win, step, start, limit)


def prefix(path):
    d = Sample.development(path)
    mask = d.ix < OOF_START
    require(mask.sum() > 125 and d.ix[0].year == 2020, 'INSUFFICIENT_EARLY_HISTORY')
    return EarlySample(d.x.loc[mask], d.y.loc[mask], d.terminal[mask])


def initialize(stage):
    global HISTORY
    HISTORY = prefix(stage)


def run_spec(spec):
    key = spec['id']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('once')
        try:
            p = HISTORY.simulate(spec, start=PLAN['first_day'], limit=EARLY_END)
            if key in ('UP', 'DOWN'):
                # These directions require no learning observations.
                p[:] = float(key == 'UP')
            return key, p, sorted({x.category.__name__ for x in caught}), None
        except Exception as error:
            return key, None, [], type(error).__name__


def extend(d, base, reg, meta):
    require(d.ix.max() < pd.Timestamp(OOF_START), 'EARLY_WINDOW')
    require(base.index.equals(d.ix) and set(base.columns) == set(reg), 'FEATURE_ORDER')
    # Before the first OOF month no meta-fit is possible. Original code routes
    # blends and nested selectors to HIST, and calibrators to their parent.
    base, reg = legacy(d, base.copy(), dict(reg))
    probs, _, log = apply_pools(d, base, reg, meta, log=True)
    require(log.empty, 'NO_EARLY_INNER_SELECTION')
    for s in meta:
        source = s['group'] if s['family'] == 'Kalibracja' else 'HIST'
        finite = probs[s['id']].notna()
        require(probs.loc[finite, source].equals(probs.loc[finite, s['id']]), 'UNEXPECTED_META_FIT')
    return probs


def replay(lab, dest, workers=1):
    require(1 <= workers <= 4, 'JOBS')
    standard = read(lab / 'transfer.json')
    recipe = read(lab / 'recipe.json')
    require(standard['recipe'] == digest(lab / 'recipe.json'), 'DIFFERENT_RECIPE')
    require(standard['code'] == code_hashes() and verify_recipe(recipe), 'REGISTRY')
    stage = lab / 'stage'
    d = prefix(stage)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / 'plan.json', {
        'utc': now(), 'code': digest(Path(__file__)), 'stage': digest(stage / 'provenance.json'),
        'source': digest(lab / 'transfer.json'), 'until': EARLY_END,
        'role': 'WARMUP_DIAGNOSTIC_ONLY', 'models': recipe['number'],
        'rule': 'Use mature labels only, one day embargo. No forecasts before minimum history except UP, DOWN. '
                'Missing forecasts and flat days score zero. No fills across missing timestamps. '
                'Use original fallback before the first OOF record. Do not select or refit 2022 onward.'
    })
    reg = {s['id']: dict(s, series=c['group']) for c in recipe['cohorts'] for s in c['design']}
    for win, step in sorted({(s['window'], s['step']) for s in reg.values()}):
        d.folds(win, step)
    pd.DataFrame(d.fold_log()).to_csv(dest / 'folds.csv', index=False)
    values, audit = {}, []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(stage,)) as pool:
        for i, (k, p, notices, error) in enumerate(pool.map(run_spec, reg.values(), chunksize=3), start=1):
            audit.append(dict(id=k, warnings='|'.join(notices), error=error))
            if error is None:
                values[k] = p
            else:
                print('FAIL', k, error, flush=True)
            if i % 300 == 0:
                print(now(), 'prefix', i, 'of', len(reg), flush=True)
    pd.DataFrame(audit).to_csv(dest / 'attempts.csv', index=False)
    frame = pd.DataFrame(values, index=d.ix)
    frame.to_parquet(dest / 'base.parquet')
    require(len(values) == len(reg), 'EARLY_TRIAL_FAILURE')
    predictions = extend(d, frame, reg, recipe['meta'])
    require(len(predictions.columns) == len(set(predictions)) == recipe['number'], 'EARLY_COUNT')
    predictions.to_parquet(dest / 'early.parquet')
    info = dict(utc=now(), rows=len(predictions), columns=len(predictions.columns),
                files={x.name:digest(x) for x in sorted(dest.iterdir()) if x.is_file()})
    save(dest / 'receipt.json', info)
    print('EARLY REPLAY', predictions.shape, digest(dest / 'receipt.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    replay(args.run, args.out, args.jobs)
