"""Re-score the previous fixed daily archive on the dates covered by F6.

No additional training or selection. These rows are NOT SHADOW registrations.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import d24_pool, d24_score, shadow_trial as trial
from scripts.shadow_metrics import daily
from scripts.shadow_seed import PRICES
from us500.core import digest, now, require, save, read
from us500.lock import verify_files


def catalogue(old, run):
    data = trial.outputs(run)
    f = data['f6']
    price = d24_score.fetch(old, 'dual', 'daily')
    pd.testing.assert_frame_equal(data['truth'][['o', 'c']], price.days[['o', 'c']],
                                  check_exact=True, check_freq=False)
    keep = f.status.eq('OK') & data['truth'].eligible
    op = np.column_stack([f.opened, price.opening])[keep]
    cl = np.column_stack([f.closing, price.closing])[keep]
    d = data['truth'].loc[keep]
    delta = (d.c-d.o).to_numpy()[:, None]
    fc = cl-op
    fc[:, 0] = f.forecast.loc[keep]
    columns = ['F6', *price.ids]
    info = d24_pool.catalogue_frame(old)
    if 'id' in info:
        info = info.set_index('id')
    family = ['F6'] + info.loc[price.ids, 'family'].tolist()
    z = daily(delta, fc)
    n = np.isfinite(z['green']).sum(axis=0)
    out = pd.DataFrame(dict(model=columns, family=family, n=n, complete=n == len(d),
        sign=np.nansum(z['correct'], axis=0).astype(int), sign_pct=100*np.nanmean(z['correct'], axis=0),
        green=np.nansum(z['green'], axis=0).astype(int), green_pct=100*np.nanmean(z['green'], axis=0),
        mae=np.nanmean(z['error'], axis=0), size_mae=np.nanmean(z['size_error'], axis=0),
        median=np.nanmedian(z['error'], axis=0), std=np.nanstd(z['error'], axis=0),
        min=np.nanmin(z['error'], axis=0), max=np.nanmax(z['error'], axis=0),
        open_mae=np.nanmean(abs(op-d.o.to_numpy()[:, None]), axis=0),
        close_mae=np.nanmean(abs(cl-d.c.to_numpy()[:, None]), axis=0)))
    require(out.model.is_unique and len(out) == 3883, 'ARCHIVE_ROSTER')
    reports = run/'reports'
    verify_files(reports, read(reports/'audit.json')['files'])
    known = pd.read_csv(reports/'prices.csv').query("scope=='matched'").set_index('model')
    for key in ['F6', *PRICES]:
        for col in set(known).intersection(out):
            np.testing.assert_allclose(known.loc[key, col], out.set_index('model').loc[key, col],
                                       rtol=2e-10, atol=1e-10, err_msg=key+' '+col)
    return out, list(d.index.strftime('%Y-%m-%d'))


def run_archive(old, run, dest):
    out, dates = catalogue(old, run)
    dest.mkdir(parents=True, exist_ok=False)
    out.to_parquet(dest/'archive.parquet', compression='zstd')
    out.to_csv(dest/'archive.csv', index=False, lineterminator='\n', encoding='utf-8-sig')
    save(dest/'proof.json', dict(utc=now(), dates=dates, code=digest(Path(__file__)),
        trial=digest(run/'completed.json'), roster=len(out), full=int(out.complete.sum()),
        source={side: digest(old/('levels_'+side)/'daily/issued.json') for side in ('open', 'close')},
        files={p.name: digest(p) for p in sorted(dest.iterdir())}))
    print('MATCHED ARCHIVE', len(out), len(dates), int(out.complete.sum()), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    for n in ('old', 'run', 'dest'):
        a.add_argument(n, type=Path)
    run_archive(**vars(a.parse_args()))
