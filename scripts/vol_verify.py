"""Independent test-label replay from the submitted archives, using scalar decimal midpoints."""
from __future__ import annotations

from decimal import Decimal
import csv
import io
import math
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from us500.core import require, schedule, save, digest, ONE, read
from scripts.laboratorium import find_sides
from scripts.vol_sources import START, FENCE, END
from scripts.vol_measure import HORIZONS


def read_prices(path, wanted):
    out = {}
    with zipfile.ZipFile(path) as z:
        members = [p for p in z.namelist() if p.endswith('.csv')]
        require(len(members) == 1, 'ARCHIVE_CSV')
        with z.open(members[0]) as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding='utf-8-sig', newline=''))
            head = next(reader)
            stamp, op, cl = (head.index(k) for k in ('timestamp', 'open', 'close'))
            for row in reader:
                t = int(row[stamp])
                if t in wanted:
                    require(t not in out, 'DUPLICATE_ENDPOINT')
                    out[t] = (Decimal(row[op]), Decimal(row[cl]))
    return out


def scalar_rv(values):
    if any(v is None or v <= 0 for v in values):
        return math.nan
    total = math.fsum((100*math.log(float(b/a)))**2 for a, b in zip(values[:-1], values[1:], strict=True))
    return total if total > 0 else math.nan


def replay_one(clock, bid, ask):
    def quote(t, col):
        if t not in bid or t not in ask:
            return None
        a, b = ask[t][col], bid[t][col]
        require(a >= b > 0, 'CROSSED_ENDPOINT')
        return (a+b)/2
    day, hour = [], []
    for _, row in clock.iterrows():
        op, cl = int(row.open.timestamp())*1000, int(row.close.timestamp())*1000
        n = int((cl-op)/60000)
        require(n in (390, 210), 'XNYS_LENGTH')
        path = [quote(op, 0)]+[quote(op+(i-1)*60000, 1) for i in range(5, n+1, 5)]
        day.append(scalar_rv(path))
        hour.append(scalar_rv(path[12:25]))
    frames = {}
    for key, width in HORIZONS.items():
        rv = hour if key == 'I60' else day
        rows = []
        for j, stamp in enumerate(clock.index):
            if stamp < FENCE:
                continue
            before, after = rv[j-width:j], rv[j:j+width]
            past = math.fsum(before)/width if len(before) == width else math.nan
            y = math.fsum(after)/width if len(after) == width else math.nan
            active = math.isfinite(past) and math.isfinite(y)
            rows.append(dict(date=stamp, target=y, previous=past, eligible=active,
                             actual=float(y > past) if active else math.nan))
        frames[key] = pd.DataFrame(rows).set_index('date')
    return frames


def verify(inputs, target_frames, out):
    bids, asks = find_sides(inputs/'quotes')
    clock = schedule(START, END)
    begin = int((clock.index < FENCE).sum())
    clock = clock.iloc[begin-max(HORIZONS.values()):]
    wanted = set()
    for _, item in clock.iterrows():
        left, right = int(item.open.timestamp())*1000, int(item.close.timestamp())*1000
        wanted.add(left)
        wanted.update(range(left+240000, right, 300000))
    bid, ask = read_prices(bids[0], wanted), read_prices(asks[0], wanted)
    require(bid.keys() == ask.keys(), 'ARCHIVE_CLOCKS')
    direct = replay_one(clock, bid, ask)
    checks = {}
    for key, truth in target_frames.items():
        d = direct[key]
        require(d.index.equals(truth.index), 'REPLAY_INDEX')
        for k in ('actual', 'eligible'):
            np.testing.assert_array_equal(d[k].to_numpy(), truth[k].to_numpy(), err_msg=key+' '+k)
        for k in ('target', 'previous'):
            np.testing.assert_allclose(d[k], truth[k], atol=2.e-10, rtol=2.e-11, equal_nan=True)
        checks[key] = dict(origins=len(d), n=int(d.eligible.sum()), unavailable=int((~d.eligible).sum()),
            biggest_delta=float((truth.target-d.target).abs().max()), disagreements=0)
        d.to_parquet(out/('replay_'+key+'.parquet'))
    save(out/'label_audit.json', dict(checks=checks, endpoints=len(wanted), pairs=len(bid),
         sources={p.name: digest(p) for p in [bids[0], asks[0]]}, result='MATCH'))
    return checks


def audit_folds(train, key):
    """Ensure training horizons, calibration and inner validation stopped before each origin."""
    clock = pd.read_parquet(train/key/'clock.parquet')
    require(clock.index.max() < FENCE, 'LABEL_AFTER_TRAIN')
    summaries = []
    for f in sorted(list((train/key).glob('expanding_*.json'))+list((train/key).glob('rolling_*.json'))):
        info = read(f)
        row = info['base']
        t = row['start']
        cutoff = pd.Timestamp(row['outcome_max'])
        require(cutoff < clock.issue.iloc[t-1] and row['last_train']+HORIZONS[key] < t, 'HORIZON_LEAK')
        for val in row['nested']['folds']:
            require(val['train_end']+1 < val['valid_start'] and val['valid_last']+HORIZONS[key] < t,
                    'INNER_PURGE')
        if info['pool']:
            require(pd.Timestamp(info['pool']['calibration_end']) < clock.issue.iloc[t-1], 'POOL_PURGE')
        summaries.append(dict(horizon=key, fold=f.stem, train_n=row['train_n'], first=t,
            last_training_label=cutoff, decision=clock.issue.iloc[t], embargo=clock.index[t-1],
            inner=len(row['nested']['folds']), choice=row['nested']['ridge'],
            warnings=len(row['warnings'])))
    require(len(summaries) == 12, 'INCOMPLETE_WALKS')
    return summaries
