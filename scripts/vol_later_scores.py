"""Independent replay and common-date scores for the separate historical archive. No model selection."""
from __future__ import annotations

import argparse
from decimal import Decimal
import lzma
from pathlib import Path
import struct

import numpy as np
import pandas as pd

from scripts.vol_extension import (HISTORY, FIRST, LAST, THROUGH, confirmed_later, expanded, source, mw)
from scripts.vol_measure import make_panel, HORIZONS, labels
from scripts.vol_scores import score
from scripts.vol_spec import SIGN, LEVEL
from scripts.vol_study import files, limited
from scripts.vol_verify import replay_one
from us500.core import digest, now, require, save, schedule, ONE
from us500.metrics import stats, hit

SUFFIX = {'full': None, 't15': 15, 't60': 60, 't240': 240}


def scalar_file(path, day):
    """Second decoder with independent timestamp, field layout and price arithmetic."""
    raw = lzma.decompress(path.read_bytes(), format=lzma.FORMAT_ALONE, memlimit=64*1024**2)
    require(len(raw) == 24*1440, 'SECOND_LENGTH')
    out = {}
    midnight = int(pd.Timestamp(day, tz='UTC').timestamp())*1000
    for j, (sec, op, cl, lo, hi, volume) in enumerate(struct.iter_unpack('>5If', raw)):
        require(sec == 60*j and np.isfinite(volume) and volume >= 0., 'SECOND_TIME')
        if volume > 0:
            require(0 < lo <= min(op, cl) <= max(op, cl) <= hi, 'SECOND_OHLC')
            out[midnight+sec*1000] = (Decimal(op)/1000, Decimal(cl)/1000)
    return out


def replay(folder, inventory):
    clock = schedule(HISTORY, LAST)
    bid, ask = {}, {}
    after = {d['session'] for d in inventory if d['available']}
    fresh = 0
    for day in clock.index:
        if day > THROUGH and str(day.date()) not in after:
            continue
        for side, quotes in [('BID', bid), ('ASK', ask)]:
            data = scalar_file(folder/f'{day.date()}-{side}.bi5', day)
            require(data and data.keys().isdisjoint(quotes), 'SECOND_DUPLICATE')
            quotes.update(data)
        require(bid.keys() == ask.keys(), 'SECOND_SIDES')
        fresh += len(data) if day > THROUGH else 0
    return bid, ask, replay_one(clock, bid, ask), fresh


def price_labels(clock, bid, ask, minutes):
    values = []
    for _, row in clock.iterrows():
        end = row.close if minutes is None else row.open+minutes*ONE
        t0, t1 = [int(x.timestamp())*1000 for x in (row.open, end-ONE)]
        if end > row.close or t0 not in bid or t1 not in bid or t0 not in ask or t1 not in ask:
            values.append(np.nan)
            continue
        a, b = bid[t0][0]+ask[t0][0], bid[t1][1]+ask[t1][1]
        values.append(float((b > a)-(b < a)))
    return pd.Series(values, index=clock.index)


def price_tables(root, raw, bid, ask, choices):
    clock = schedule(FIRST, LAST)
    require(list(SUFFIX) == mw.TARGETS, 'PRICE_KEYS')
    dates, rows = [], []
    def mid(stamps, col):
        f = raw.reindex(pd.DatetimeIndex(stamps))
        return .5*(f['b_'+col]+f['a_'+col]).to_numpy()
    start = mid(clock.open, 'open')
    for key, minutes in SUFFIX.items():
        path = root/'issued'/'PRICE'/(key+'.parquet')
        probs = pd.read_parquet(path)
        require(list(probs) == mw.IDS and probs.index.equals(clock.index), 'PRICE_ROSTER')
        truth = price_labels(clock, bid, ask, minutes)
        end = clock.close if minutes is None else clock.open+minutes*ONE
        line = (mid(end-ONE, 'close')-start).round(6)
        np.testing.assert_array_equal(np.where(end <= clock.close, np.sign(line), np.nan), truth)
        good = truth.notna()
        probs['UP'] = 1.
        for model in probs:
            p = probs[model]
            row = stats(truth[good], p[good]) if good.any() else dict(n=0, hits=0, acc=np.nan)
            rows.append(dict(horizon=key, id=model, selected=model == choices[key]['choice'],
                             family_selected=model in choices[key]['by_family'].values(),
                             scheduled=len(clock), calendar_coverage=good.mean(), **row))
            dates.append(pd.DataFrame(dict(horizon=key, id=model, date=clock.index, eligible=good,
                      actual=truth, score=p, correct=np.where(good, hit(truth, p), np.nan))))
    return pd.DataFrame(rows), pd.concat(dates, ignore_index=True)


def controls(pred, truth):
    """OPEN_RATIO is a binary prediction, not a calibrated probability."""
    values = pred['control']
    ref = pred['prob']['XGB']
    frames, comparisons = [], []
    for name in values:
        q = values[name]
        use = truth.eligible & q.notna() & ref.notna()
        left = (ref >= .5).eq(truth.actual)
        right = (q >= .5).eq(truth.actual)
        x, y = left[use], right[use]
        comparisons.append(dict(id=name, n=int(use.sum()), xgb_hits=x.sum(), other_hits=y.sum(),
            both=(x & y).sum(), xgb_only=(x & ~y).sum(), other_only=(~x & y).sum(),
            neither=(~x & ~y).sum(), xgb_accuracy=x.mean(), other_accuracy=y.mean(),
            advantage=x.mean()-y.mean()))
        frames.append(pd.DataFrame(dict(date=truth.index, horizon='I60', id=name, eligible=use,
          score=q, binary=name == 'OPEN_RATIO', actual=truth.actual, correct=right.where(use).astype(float))))
    return pd.DataFrame(comparisons), pd.concat(frames, ignore_index=True)


def check_truth(target, direct, pred):
    require(target.index.equals(direct.index) and target.index.equals(schedule(FIRST, LAST).index),
            'SECOND_CALENDAR')
    for col in ('actual', 'eligible'):
        np.testing.assert_array_equal(target[col], direct[col])
    for col in ('previous', 'target'):
        np.testing.assert_allclose(target[col], direct[col], rtol=2.e-11, atol=2.e-10, equal_nan=True)
    valid = target.previous.notna()
    for name in ('level', 'prob', 'q05', 'q50', 'q95', 'interval'):
        f = pred[name]
        require(f.index.equals(target.index) and np.isfinite(f.loc[valid]).all().all()
                and f.loc[~valid].isna().all().all(), 'UNIFORM_SUPPORT')
    require(list(pred['prob']) == SIGN and list(pred['level']) == LEVEL, 'ROSTER')
    np.testing.assert_allclose(target.previous, pred['level'].PERSIST, rtol=1.e-10, atol=1.e-10)
    require((target.previous_end < target.issue).all() and (target.end.isna() |
            (target.end > target.issue)).all(), 'EXTRA_CLOCK')


def common(target, pred, choice, prior):
    use = target.eligible
    if use.any():
        trimmed = {k: v.loc[use] for k, v in pred.items()}
        return score(target.loc[use], trimmed, choice, prior, len(target))[:2]
    base = dict(n=0, scheduled=len(target), calendar_coverage=0.)
    return (pd.DataFrame(dict(id=LEVEL, selected=np.array(LEVEL) == choice['level'], qlike=np.nan, **base)),
            pd.DataFrame(dict(id=SIGN, selected=np.array(SIGN) == choice['direction'], accuracy=np.nan,
                              hits=0, **base)))


def volatility_tables(root, panel, direct, study, choices):
    items = {name: [] for name in ('dates', 'levels', 'directions', 'forecasts')}
    tables = {}
    for key, h in HORIZONS.items():
        pred = {f.stem: pd.read_parquet(f) for f in sorted((root/'issued'/key).glob('*.parquet'))}
        target = labels(panel, key).loc[FIRST:]
        check_truth(target, direct[key].loc[FIRST:], pred)
        train = pd.read_parquet(study/'learn'/key/'clock.parquet')
        tr = limited(train, len(train), h)
        prior = float(.5*np.log(tr.loc[tr.eligible & (np.arange(len(tr)) >= 22), 'target']).mean())
        level, direction = common(target, pred, choices[key], prior)
        items['levels'].append(level.assign(horizon=key))
        items['directions'].append(direction.assign(horizon=key))
        items['dates'].append(target.rename_axis('date').reset_index().assign(horizon=key))
        y = target.actual
        for name in SIGN:
            p = pred['prob'][name]
            items['forecasts'].append(pd.DataFrame(dict(horizon=key, id=name, date=target.index,
              eligible=target.eligible, actual=y, previous=target.previous, target=target.target,
              score=p, correct=p.ge(.5).eq(y).where(target.eligible).astype(float),
              level=pred['level'].get(name, np.nan))))
        if key == 'I60':
            tables['paired'], tables['control_dates'] = controls(pred, target)
    tables.update({name: pd.concat(vals, ignore_index=True) for name, vals in items.items()})
    return tables


def audit(tables):
    for rows, summary in [('price_dates', 'price'), ('forecasts', 'directions')]:
        f, scores = tables[rows], tables[summary].set_index(['horizon', 'id'])
        require(len(f) == 17*len(scores) and not f.duplicated(['horizon', 'date', 'id']).any(), 'DATE_GRID')
        require(f.eligible.equals(f.correct.notna()), 'HIT_MASK')
        g = f.groupby(['horizon', 'id']).correct
        np.testing.assert_array_equal(g.count().reindex(scores.index), scores.n)
        np.testing.assert_array_equal(g.sum().reindex(scores.index), scores.hits)
    pair = tables['paired']
    require((pair.both+pair.xgb_only+pair.other_only+pair.neither == pair.n).all(), 'PAIRED_TOTAL')
    require(len(tables['directions']) == len(SIGN)*4 and len(tables['levels']) == len(LEVEL)*4 and
            len(tables['price']) == (len(mw.IDS)+1)*4, 'SUPPORTED_MODELS')


def evaluate(inputs, base, price, rv, dest):
    state = confirmed_later(inputs, base, price, rv, dest)
    raw = expanded(inputs, rv, dest)
    panel = make_panel(raw, schedule(source.START, LAST))
    bid, ask, direct, n = replay(inputs/'later'/'duka', state['inventory'])
    results = volatility_tables(dest, panel, direct, rv/'study', state['selection'])
    results['price'], results['price_dates'] = price_tables(dest, raw, bid, ask, state['price'])
    results['inventory'] = pd.DataFrame(state['inventory'])
    results['overlap'] = pd.DataFrame(state['overlap'])
    audit(results)
    out = dest/'results'
    out.mkdir(exist_ok=False)
    for name, table in results.items():
        table.to_parquet(out/(name+'.parquet'), index=False)
    save(dest/'scored.json', dict(utc=now(), issued=digest(dest/'issued.json'), files=files(out),
         status='INSUFFICIENT_DATA', fresh_pairs=n, verdict='NO_PROMOTION', replay='MATCH'))
    print('LATER_REPLAY_OK', n, 'pairs, decisions unchanged. INSUFFICIENT_DATA', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'base', 'price', 'rv', 'dest'):
        cli.add_argument(name, type=Path)
    evaluate(**vars(cli.parse_args()))

