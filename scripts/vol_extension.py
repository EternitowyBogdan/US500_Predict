"""Separate later-2026 historical check on a matched archive. Offline, no new model selection."""
from __future__ import annotations

import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import lzma
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import vol_sources as source, mw_study as mw
from scripts.vol_study import confirmed, files, query_run
from scripts.vol_features import design
from scripts.vol_models import column_set
from scripts.vol_spec import CORE, RV_BLOCKS, SPECTRA, SIGN, LEVEL
from scripts.vol_diag import open_rules, replay_xgb, check_scores
from scripts.vol_measure import make_panel, HORIZONS
from us500.core import ROOT, ONE, require, now, digest, read, save, schedule, read_bars
from us500.lock import verify_files
from us500.ingest import check_quotes

HISTORY = pd.Timestamp('2026-11-02')
THROUGH = pd.Timestamp('2026-12-01')
FIRST = pd.Timestamp('2026-12-02')
LAST = pd.Timestamp('2026-12-24')
STEPS = tuple(HORIZONS)+('PRICE',)
POLICY = {
    'design': 'AF-RV-EXT-01. Additional historical data. No refit on test targets, no selection, no promotion.',
    'provider': 'Dukascopy historical data, USA500IDXUSD M1, separate BID and ASK. No live interfaces.',
    'link': 'https://datafeed.dukascopy.com/datafeed/USA500IDXUSD/{year}/{month_zero_based}/{day}/{side}_candles_min_1.bi5',
    'continuity': 'Require every overlap session, identical active minutes and both OHLC paths, tolerating only volume precision.',
    'history': str(HISTORY.date()), 'original_end': str(THROUGH.date()),
    'start': str(FIRST.date()), 'stop': str(LAST.date()),
    'train': '2020 to 2024. Keep original training labels, model rosters, rules and calibration.',
    'scoring': 'Origins from the additional window only. No replacement of original outcomes. Report all missing cases.',
    'primary': 'XGB I60 vs the opening ratio on identical dates. No significance claim for short series.',
    'decision': 'No promotion, no trading, no pooled accuracy with earlier runs.'
}
CANDLE = np.dtype([('seconds', '>u4'), ('open', '>u4'), ('close', '>u4'), ('low', '>u4'),
                   ('high', '>u4'), ('volume', '>f4')])
PRICE_COLUMNS = [k+'_'+v for k in ('b', 'a') for v in ('open', 'high', 'low', 'close')]
VOLUME_COLUMNS = ['b_volume', 'a_volume']


def bi5(path, day, side):
    """Minute opens in UTC seconds. Quote scale is instrument-specific."""
    require(path.is_file() and 0 < path.stat().st_size <= 160000 and side in ('b', 'a'), 'BI5_FILE')
    z = lzma.LZMADecompressor(format=lzma.FORMAT_ALONE, memlimit=64*1024**2)
    raw = z.decompress(path.read_bytes(), max_length=1440*CANDLE.itemsize+1)
    require(z.eof and not z.unused_data and len(raw) == 1440*CANDLE.itemsize, 'BI5_LENGTH')
    arr = np.frombuffer(raw, dtype=CANDLE)
    require(np.array_equal(arr['seconds'], np.arange(1440)*60), 'BI5_TIME')
    require(np.isfinite(arr['volume']).all() and (arr['volume'] >= 0).all(), 'BI5_VOLUME')
    index = pd.date_range(day, periods=1440, freq='min', tz='UTC')
    frame = pd.DataFrame({side+'_'+k: arr[k].astype(float)/1000.
                          for k in ('open', 'high', 'low', 'close')}, index=index)
    frame[side+'_volume'] = arr['volume'].astype(float)
    frame.index.name = 'ts'
    # Vendor candles of zero volume are empty placeholders. Never forward fill them.
    return frame.loc[arr['volume'] > 0.]


def read_pair(folder, day):
    group = []
    for side in ('BID', 'ASK'):
        path = folder/(str(day.date())+'-'+side+'.bi5')
        group.append(bi5(path, day, side[0].lower()))
    b, a = group
    require(b.index.equals(a.index) and len(b) > 0, 'BI5_SIDE_MATCH')
    clean, _, bad = check_quotes(pd.concat(group, axis=1), stop=LAST.tz_localize('UTC')+pd.Timedelta(days=1))
    require(len(clean) == len(b) and bad.empty, 'BI5_QUOTES')
    return clean


def overlap(current, original):
    require(len(current) > 0 and current.index.equals(original.index), 'SOURCE_MINUTES')
    require(np.array_equal(current[PRICE_COLUMNS].to_numpy(), original[PRICE_COLUMNS].to_numpy()), 'SOURCE_PRICES')
    v = np.max(np.abs(current[VOLUME_COLUMNS].to_numpy()-original[VOLUME_COLUMNS].to_numpy()))
    require(np.isfinite(v) and v < 1.e-6, 'SOURCE_VOLUME')
    return dict(pairs=len(current), prices=8*len(current), volume_error=v)


def verify_feed(folder, prior):
    dates = schedule(HISTORY, THROUGH).index
    require(len(dates) == 21 and prior.index.max().date() == THROUGH.date(), 'SOURCE_PERIOD')
    extra = {pd.Timestamp(p.name[:10]) for p in folder.glob('????-??-??-BID.bi5')
             if (folder/(p.name[:10]+'-ASK.bi5')).is_file() and pd.Timestamp(p.name[:10]) < HISTORY}
    rows = []
    for d in sorted(set(dates) | extra):
        current = read_pair(folder, d)
        t = d.tz_localize('UTC')
        original = prior.loc[t:t+1439*ONE]
        rows.append(dict(session=str(d.date()), required=d in dates, **overlap(current, original)))
    return rows


@contextmanager
def archive_dates():
    """Only for this standalone offline loader. Restore the main experiment boundary on exit."""
    bound = source.END
    require(bound == THROUGH, 'ORIGINAL_FENCE')
    try:
        source.END = LAST
        yield
    finally:
        source.END = bound


def normalize(raw, output):
    with archive_dates():
        source.build_external(raw, output)


def read_external(inputs):
    before = source.external(inputs/'rv', True)
    with archive_dates():
        extra = source.external(inputs/'later'/'rv', True)
    pd.testing.assert_frame_equal(before, extra.loc[:THROUGH], check_exact=True)
    require(extra.index.max() == LAST and extra.index.is_unique, 'EXTERNAL_EXTENSION')
    return extra


def list_quotes(folder):
    rows = []
    for day in schedule(FIRST, LAST).index:
        present = {s: (folder/f'{day.date()}-{s}.bi5').is_file() for s in ('BID', 'ASK')}
        rows.append(dict(session=str(day.date()), **present, available=all(present.values())))
    require(len(rows) == 17 and any(z['available'] for z in rows), 'EXTRA_COVERAGE')
    return rows


def additional_tape(folder, inventory):
    parts = [read_pair(folder, pd.Timestamp(d['session'])) for d in inventory if d['available']]
    data = pd.concat(parts)
    require(data.index.is_unique and data.index.is_monotonic_increasing and data.index.min().date() >= FIRST.date()
            and data.index.max().date() <= LAST.date(), 'SOURCE_EXTENSION_CLOCK')
    return data


def contract(inputs, base, price, rv):
    study = rv/'study'
    confirm = confirmed(inputs, rv/'tape', study)
    require(check_scores(study) == confirm and confirm['I60']['direction'] == 'XGB', 'ORIGINAL_MODELS')
    choices = mw.confirm(base, price)
    old = source.load_tape(rv/'tape', True)
    checked = verify_feed(inputs/'later'/'duka', old)
    inventory = list_quotes(inputs/'later'/'duka')
    read_external(inputs)
    return dict(rules=POLICY, overlap=checked, inventory=inventory, selection=confirm, price=choices,
                provenance=files(inputs/'later'), seals={'price': digest(price/'frozen.json'),
                'rv': digest(study/'frozen.json'), 'base': digest(base/'frozen.json')},
                programs={f.name: digest(f) for f in (ROOT/'scripts').glob('vol_*.py')})


def seal(inputs, base, price, rv, dest):
    require(not dest.exists(), 'NEW_DIRECTORY_ONLY')
    frozen = contract(inputs, base, price, rv)
    save(dest/'frozen.json', dict(utc=now(), **frozen))
    (dest/'frozen.sha256').write_text(digest(dest/'frozen.json')+'\n', encoding='ascii')


def validate(inputs, base, price, rv, dest):
    require(digest(dest/'frozen.json') == (dest/'frozen.sha256').read_text('ascii').strip(), 'LATER_HASH')
    frozen = read(dest/'frozen.json')
    frozen.pop('utc')
    require(frozen == contract(inputs, base, price, rv), 'LATER_CHANGED')
    return frozen


def expanded(inputs, rv, dest):
    # Old quotes feed the immutable historical state. All observations in the new
    # window are from a single verified archive. The overlap is never appended.
    prior = source.load_tape(rv/'tape', True)
    folder = inputs/'later'/'duka'
    meta = read(dest/'frozen.json')
    require(verify_feed(folder, prior) == meta['overlap'], 'OVERLAP_CHANGED')
    fresh = additional_tape(folder, meta['inventory'])
    require(prior.index.max() < fresh.index.min(), 'SOURCE_BOUNDARY')
    return pd.concat([prior, fresh])


def verify_prefix(current, earlier, kind):
    require(current.index[:len(earlier)].equals(earlier.index) and list(current) == list(earlier),
            'PREFIX_DATES_'+kind)
    actual = current.iloc[:len(earlier)]
    np.testing.assert_allclose(actual, earlier, rtol=1.e-7, atol=2.e-8, equal_nan=True, err_msg=kind)
    if kind in ('prob', 'price', 'control'):
        np.testing.assert_array_equal(actual.ge(.5), earlier.ge(.5))
    return int(earlier.size)


def rv_predictions(raw, calendar, ext, study, key):
    panel = make_panel(raw, calendar)
    records, _ = query_run(panel, ext, study/'learn'/key, key)
    if key == 'I60':
        data = design(panel, ext, key)
        labels = pd.read_parquet(study/'learn'/key/'clock.parquet')
        previous = records['level'].PERSIST
        controls, _ = open_rules(data.x.clock_now_rv, labels, previous)
        columns = column_set(data, CORE+RV_BLOCKS+SPECTRA)
        _, controls['XGB_NO_EOD'] = replay_xgb(data.x[columns], labels, previous)
        records['control'] = controls
    return records


def price_predictions(raw, calendar, base, price):
    learn = mw.training_labels(base, read_bars(base/'learn/M1.parquet'))
    oof = {key: pd.read_parquet(price/'learn'/(key+'.parquet')).to_numpy() for key in mw.TARGETS}
    data = mw.design(mw.endpoints(raw, calendar))
    values, _ = mw.run_fold(data, mw.statistics(data), len(learn), len(calendar), learn, oof)
    return {key: pd.DataFrame(a, index=calendar.index[len(learn):], columns=mw.IDS) for key, a in values.items()}


def compute(inputs, base, price, rv, dest, key):
    raw = expanded(inputs, rv, dest)
    calendar = schedule(source.START, LAST)
    ext = read_external(inputs)
    study = rv/'study'
    def run(stamps, bars):
        if key == 'PRICE':
            return price_predictions(bars, stamps, base, price)
        return rv_predictions(bars, stamps, ext.loc[stamps.index], study, key)
    results = run(calendar, raw)
    folder = dest/'issued'/key
    folder.mkdir(parents=True, exist_ok=False)
    previous = 0
    for name, result in results.items():
        if key == 'PRICE':
            prior = pd.read_parquet(price/'predictions'/(name+'.parquet'))
        elif name == 'control':
            history = pd.read_parquet(rv/'diagnostic/paths.parquet')
            prior = history[history.horizon == key].set_index('date')[result.columns]
        else:
            prior = pd.read_parquet(study/'predictions'/key/(name+'.parquet'))
        previous += verify_prefix(result, prior, 'price' if key == 'PRICE' else name)
        later = result.loc[FIRST:]
        require(len(later) == 17, 'LATER_DATES')
        later.to_parquet(folder/(name+'.parquet'))
    # Future quote removal at the first new decision and a later one catches accidental look-ahead.
    prefixes = []
    for stop in (FIRST, pd.Timestamp('2026-12-18')):
        limit = calendar.at[stop, 'open']+(60 if key == 'I60' else -5)*ONE
        test = run(calendar.loc[:stop], raw[raw.index < limit])
        cells = sum(verify_prefix(results[k], t, 'price' if key == 'PRICE' else k) for k, t in test.items())
        prefixes.append(dict(through=str(stop.date()), cut=limit, cells=cells))
    print('LATER_MATCH', key, previous, flush=True)
    return key, dict(comparisons=previous, truncated=prefixes)


def issue(inputs, base, price, rv, dest, jobs=3):
    validate(inputs, base, price, rv, dest)
    save(dest/'opened.json', dict(utc=now(), frozen=digest(dest/'frozen.json')))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(compute, inputs, base, price, rv, dest, key) for key in STEPS]
        checks = dict(t.result() for t in tasks)
    save(dest/'issued.json', dict(utc=now(), opened=digest(dest/'opened.json'), checks=checks,
                                  files=files(dest/'issued')))


def confirmed_later(inputs, base, price, rv, dest):
    state = validate(inputs, base, price, rv, dest)
    f, o, i = (read(dest/(k+'.json')) for k in ('frozen', 'opened', 'issued'))
    require(f['utc'] < o['utc'] < i['utc'] and o['frozen'] == digest(dest/'frozen.json') and
            i['opened'] == digest(dest/'opened.json') and set(i['checks']) == set(STEPS), 'LATER_SEAL')
    verify_files(dest/'issued', i['files'])
    return state


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['freeze', 'predict'])
    for name in ('inputs', 'base', 'price', 'rv', 'dest'):
        cli.add_argument(name, type=Path)
    args = vars(cli.parse_args())
    fn = seal if args.pop('stage') == 'freeze' else issue
    fn(**args)
