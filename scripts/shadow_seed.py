"""Build the private, portable seed from the verified D24 research release.

The old six-model results and cash-index marks are independent controls only.
No learner opens these files. No credentials, account state or orders.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from scripts import d24_core, d24_levels, d24_pool, d24_reference, d24_roll, d24_vol
from scripts import vol_sources as vendor
from scripts.d24_source import minute_history
from scripts.vol_extension import read_external, LAST
from us500.core import digest, now, read, require, save, schedule
from us500.lock import verify_files

PRICES = ('ST19_1_0', 'ST13_2_1', 'A5')
RISKS = ('XGB', 'R2_BASE', 'OPEN_RATIO')
ROSTER = (*PRICES, *RISKS, 'F6')
DATA = ('m1.parquet', 'external.parquet', 'models.json')
VERSION = 'AF-SHADOW-01'


def manifest(folder):
    m = read(folder/'seed.json')
    require(m['protocol'] == VERSION and set(m['inputs']) == set(DATA), 'SHADOW_RECIPE')
    verify_files(folder, m['inputs'])
    return m


def tables(folder):
    manifest(folder)
    tape = pd.read_parquet(folder/'m1.parquet')
    ext = pd.read_parquet(folder/'external.parquet')
    specs = read(folder/'models.json')
    require(tape.index.is_monotonic_increasing and tape.index.is_unique and
            str(tape.index.tz) == 'UTC' and tuple(specs) == PRICES, 'SEED_ORDER')
    vendor.validate_external(ext, ext.index)
    return tape, ext, specs


def prior_marks(base):
    """Previous readouts for regression testing only, never training data."""
    t, p, l, ratio = d24_roll.load(base, 'I60', 'monthly')
    z = d24_vol.control_table(t, p, ratio)
    for k in RISKS[:2]:
        z[k+'_variance'] = l[k]
    pos = [d24_pool.ids(base).index(k) for k in PRICES]
    for side in ('open', 'close'):
        clock, scores, op, cl = d24_levels.values(base, side, 'daily')
        require(clock.index.equals(z.index) and (clock.mature < clock.issued).all(), 'OLD_ISSUE')
        z['origin_'+side] = clock.issued
        z['trained_'+side] = clock.mature
        for name, j in zip(PRICES, pos, strict=True):
            z[name+'_'+side] = (op if side == 'open' else cl)[:, j]
            z[name+'_score_'+side] = scores[:, j]
    return z


def build(inputs, base, raw, folder):
    folder.mkdir(exist_ok=False, parents=True)
    tape = minute_history(inputs, base/'source')
    src = read(base/'source/source.json')
    require(len(tape) == src['records'] and str(tape.index[-1]) == src['last'], 'REFERENCE_TAPE')
    ext = read_external(inputs)
    info = read(inputs/'later/rv/provenance.json')
    # An additional strictly lagged row for the next XNYS date, from the very
    # same public EOD snapshots. Keep the earlier release boundary unchanged.
    verify_files(raw, info['source_hashes'])
    extra = schedule(LAST + pd.Timedelta(days=1), LAST + pd.Timedelta(days=10)).index[0]
    with tempfile.TemporaryDirectory(dir=folder) as td:
        old = vendor.END
        try:
            vendor.END = extra
            vendor.build_external(raw, Path(td)/'eod')
            bigger = vendor.external(Path(td)/'eod', True)
        finally:
            vendor.END = old
    pd.testing.assert_frame_equal(ext, bigger.loc[:LAST], check_exact=True)
    require(bigger.asof_cboe.iloc[-1] == LAST, 'LAGGED_EOD')
    catalog = d24_core.catalogue(base)['base']
    save(folder/'models.json', {k: catalog[k] for k in PRICES})
    tape.to_parquet(folder/'m1.parquet', compression='zstd', compression_level=5)
    bigger.to_parquet(folder/'external.parquet', compression='zstd')
    pd.testing.assert_frame_equal(tape, pd.read_parquet(folder/'m1.parquet'), check_exact=True)
    ref = prior_marks(base)
    ref.to_parquet(folder/'control.parquet', compression='zstd')
    cash = d24_reference.endpoint_table(base)
    cash[['o', 'c', 'spx_o', 'spx_c', 'spx_available', 'clean']].to_parquet(
        folder/'reference.parquet', compression='zstd')
    save(folder/'seed.json', dict(protocol=VERSION, created=now(), instrument='USA500IDXUSD',
        feed='Dukascopy CFD M1 BID + ASK, midpoint', bars=len(tape), first=tape.index[0],
        last_start=tape.index[-1], last_session=str(LAST.date()), eod_for=str(extra.date()),
        source=digest(base/'source/source.json'), quotes=src['sources'], eod=info['source_hashes'],
        assumptions=info['notes'], previous_recipe=d24_core.REG_HASH, spx=d24_reference.SPX_SHA,
        inputs={k: digest(folder/k) for k in DATA},
        checks={k: digest(folder/k) for k in ['reference.parquet', 'control.parquet']}))
    print(VERSION, len(tape), len(bigger), len(ref), digest(folder/'seed.json'), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs', 'base', 'raw', 'folder'):
        a.add_argument(key, type=Path)
    build(**vars(a.parse_args()))
