"""Replay features from physically truncated M1 prefixes at the contractual issue times."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.d24_source import minute_history, clock
from scripts.d24_features import generate, read_wave, wf
from scripts.fixed_guard import compare_features, verify_calendar
from scripts.mw_study import compare_design
from us500.core import digest, now, require, save, ONE

CUTS = ['2026-01-02','2026-03-09','2026-04-15','2026-11-02','2026-11-27','2026-12-24']


def subset(design,n):
    select = lambda arrays:{k:v[:n] for k,v in arrays.items()}
    return wf.Design(design.index[:n],design.context[:n],select(design.symbols),
                     select(design.waves),design.quality.iloc[:n])


def replay(raw, cal, method, day, x, times, full):
    edge = clock(cal,method).loc[day].floor('min')
    tape = raw.iloc[:raw.index.searchsorted(edge,side='left')]
    require(tape.index[-1]+ONE <= edge,'BAR_AVAILABILITY')
    # The calendar remains public, but every quote ending after issuance is removed.
    check, ts, wave, sample, _ = generate(tape,cal,method)
    n = cal.index.get_loc(day)+1
    require(sample.y[['o','c']].iloc[n-1:].isna().all().all(), 'UNOBSERVED_TARGETS')
    pd.testing.assert_frame_equal(times.iloc[:n],ts.iloc[:n])
    comparison = compare_features(x.iloc[:n],check.iloc[:n])
    calendar = verify_calendar(x.iloc[:n])
    mw = compare_design(subset(wf.design(wave),n),full)
    return dict(day=day,edge=edge,latest_end=tape.index[-1]+ONE,calendar=calendar,
                history=comparison,chains_and_wavelets=mw)


def run(inputs,base,method='close',cuts=CUTS):
    f = base/method
    dest = base/'checks'/method
    dest.mkdir(exist_ok=True,parents=True)
    raw = minute_history(inputs,base/'source')
    cal = pd.read_parquet(base/'source/calendar.parquet')
    x = pd.read_parquet(f/'x.parquet')
    ts = pd.read_parquet(f/'time.parquet')
    full = read_wave(f)
    for day in cuts:
        print(now(),method,day,'START',flush=True)
        record = replay(raw,cal,method,day,x,ts,full)
        save(dest/(day+'.json'),dict(utc=now(),source=digest(f/'ready.json'),
             audit=digest(Path(__file__)),result=record))
        print(now(),day,'PASS',record['history'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('--method',choices=['pre','close','open'],default='close')
    p.add_argument('--cuts',nargs='+',default=CUTS)
    run(**vars(p.parse_args()))
