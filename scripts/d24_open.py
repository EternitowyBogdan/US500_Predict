"""Adapt the short UTC window of the legacy extractor to actual Open−24h endpoints."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from scripts import d24_features as features
from scripts.d24_source import minute_history, clock
from scripts.d24_prefix import CUTS, subset
from scripts.mw_study import compare_design
from scripts.fixed_guard import compare_features
from us500.core import digest, now, require, save, read, ONE
from us500.lock import verify_files


def align_morning(raw,cal,times,frame):
    """Keep the original overnight window for morning endpoints, translate late ones only."""
    edge = times.m5.fillna(times.issue.dt.floor('5min'))
    eligible = (edge.dt.hour>=10) & (edge.dt.hour<=14)
    shifted = raw.copy(deep=False)
    shifted.index = raw.index-ONE
    s = cal.copy()
    s['open'] = edge
    z = frame.copy()
    for part in [features.overnight_legacy(shifted,s),features.aligned(shifted,s)]:
        require(part.index.equals(z.index) and set(part)<=set(z) and len(part.columns),'OPEN_GRID')
        z.loc[eligible,part.columns] = part.loc[eligible].to_numpy()
    require(z.loc[eligible,'PD19_0'].notna().mean()>.65,'MORNING_SUPPORT')
    return z.replace([np.inf,-np.inf],np.nan)


def build(inputs,base):
    parent = base/'open_raw'
    if not parent.exists():
        features.create(inputs,base/'source',parent,'open',base/'pre')
    plan = read(parent/'ready.json')
    verify_files(parent,plan['files'])
    require(plan['method']=='open' and plan['data']==digest(base/'source/source.json'),'OPEN_INPUT')
    dest = base/'open'
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'request.json',dict(utc=now(),source=digest(parent/'ready.json'),program=digest(Path(__file__))))
    raw = minute_history(inputs,base/'source')
    cal = pd.read_parquet(base/'source/calendar.parquet')
    times = pd.read_parquet(parent/'time.parquet')
    x = align_morning(raw,cal,times,pd.read_parquet(parent/'x.parquet'))
    x.to_parquet(dest/'x.parquet',compression='zstd')
    for f in ('mw.npz','mw.parquet','terminal.parquet','time.parquet'):
        shutil.copyfile(parent/f,dest/f)
    files = {f.name:digest(f) for f in dest.iterdir() if f.is_file()}
    save(dest/'ready.json',dict(method='open',data=plan['data'],utc=now(),files=files,
                                features=len(x.columns),sessions=len(x)))
    print('OPEN READY',x.shape,x.PD19_0.count(),flush=True)


def check(inputs,base,cuts=CUTS):
    folder = base/'open'
    raw = minute_history(inputs,base/'source')
    cal = pd.read_parquet(base/'source/calendar.parquet')
    x = pd.read_parquet(folder/'x.parquet')
    t = pd.read_parquet(folder/'time.parquet')
    full = features.read_wave(folder)
    for day in cuts:
        edge = clock(cal,'open').loc[day].floor('min')
        tape = raw.iloc[:raw.index.searchsorted(edge,side='left')]
        print(now(),'OPEN',day,'START',flush=True)
        a,b,wave,sample,_ = features.generate(tape,cal,'open')
        piece = align_morning(tape,cal,b,a)
        n = cal.index.get_loc(day)+1
        require(sample.y[['o','c']].iloc[n-1:].isna().all().all() and
                tape.index[-1]+ONE<=edge,'FUTURE_PRICE')
        pd.testing.assert_frame_equal(t.iloc[:n],b.iloc[:n])
        comparison = compare_features(x.iloc[:n],piece.iloc[:n])
        mw = compare_design(subset(features.wf.design(wave),n),full)
        record = dict(day=day,edge=edge,latest_end=tape.index[-1]+ONE,
                      history=comparison,chains_and_wavelets=mw)
        save(base/'checks/open'/(day+'.json'),dict(utc=now(),source=digest(folder/'ready.json'),
             audit=digest(Path(__file__)),result=record))
        print(now(),day,'PASS',comparison,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('action',choices=['build','check'])
    a = p.parse_args()
    (build if a.action=='build' else check)(a.inputs,a.base)
