"""Independent cash-index endpoint check. No SPX row enters any CFD feature or fit."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from us500.core import ONE, now, digest, require, save
from scripts import d24_score as score

SPX_SHA = '669a1649607355cfbc1c11aef33271fcfae1da005a4377a2a4041c55b48eade4'


def endpoint_table(base):
    source = base/'contract/spx.zip'
    require(digest(source)==SPX_SHA,'REFERENCE_ARCHIVE')
    with zipfile.ZipFile(source) as z:
        with z.open('SPX_M1.csv') as file:
            px = pd.read_csv(file,parse_dates=['utc_start']).set_index('utc_start')
        with z.open('discrepancies.csv') as file:
            contested = pd.read_csv(file,parse_dates=['utc_start']).utc_start
        with z.open('missing_minutes.csv') as file:
            gaps = pd.read_csv(file,parse_dates=['utc_start']).utc_start
    require(px.index.is_unique and px.index.is_monotonic_increasing and
            (px[['open','close']]>0).all().all(),'SPX_SOURCE')
    frame = pd.read_parquet(base/'source/truth.parquet').loc['2026'].copy()
    frame['spx_o'] = px.open.reindex(frame.open_ts).to_numpy()
    frame['spx_c'] = px.close.reindex(frame.end_ts-ONE).to_numpy()
    frame['spx_available'] = frame.spx_o.notna() & frame.spx_c.notna()
    frame['spx_disputed_endpoint'] = (frame.open_ts.isin(contested) |
                                       (frame.end_ts-15*ONE).isin(contested))
    frame['spx_gap_session'] = [bool(((gaps>=a)&(gaps<b)).any()) for a,b in
                                zip(frame.open_ts,frame.end_ts,strict=True)]
    frame['spx_y'] = np.sign(frame.spx_c-frame.spx_o)
    frame['same_sign'] = (frame.spx_y==frame.y).where(frame.spx_available).astype('boolean')
    frame['clean'] = frame.spx_available & ~frame.spx_disputed_endpoint & ~frame.spx_gap_session
    return frame


def joint(panel,reference):
    day = panel.days
    require(reference.index.equals(day.index),'REFERENCE_DATES')
    keep = reference.spx_available.to_numpy()
    clean = reference.clean.to_numpy()
    o,c = reference.spx_o.to_numpy()[:,None],reference.spx_c.to_numpy()[:,None]
    p,q = panel.opening,panel.closing
    correct = np.sign(q-p)==np.sign(c-o)
    bounds = score.inside(o,p)&score.inside(c,q)
    green = correct&bounds
    main = score.indicators(panel)
    return pd.DataFrame(dict(id=panel.ids,common_n=keep.sum(),
        cfd_direction=main['direction'][keep].sum(0),spx_direction=correct[keep].sum(0),
        cfd_ok=main['green'][keep].sum(0),spx_ok=green[keep].sum(0),
        spx_pct=100.*green[keep].mean(0),cfd_pct=100.*main['green'][keep].mean(0),
        spx_open_mae=np.nanmean(abs(p[keep]-o[keep]),axis=0),
        spx_close_mae=np.nanmean(abs(q[keep]-c[keep]),axis=0),
        clean_n=clean.sum(),clean_cfd_ok=main['green'][clean].sum(0),
        clean_spx_ok=green[clean].sum(0)))


def run(base):
    dest = base/'reference'
    dest.mkdir(exist_ok=True,parents=True)
    ref = endpoint_table(base)
    ref.to_parquet(dest/'spx.parquet')
    tables = []
    for method,stage in score.EXPERIMENTS:
        if method!='close':
            continue
        data = score.fetch(base,method,stage)
        tables.append(joint(data,ref).assign(stage=stage))
    df = pd.concat(tables,ignore_index=True)
    df.to_parquet(dest/'comparison.parquet',index=False)
    save(dest/'issued.json',dict(utc=now(),code=digest(Path(__file__)),archive=SPX_SHA,
         source=digest(base/'source/source.json'),common=int(ref.spx_available.sum()),
         clean=int(ref.clean.sum()),matching=int(ref.same_sign.sum()),
         files={x.name:digest(x) for x in dest.glob('*.parquet')}))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    run(**vars(a.parse_args()))
