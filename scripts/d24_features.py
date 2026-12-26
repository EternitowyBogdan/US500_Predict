"""Price inputs observed as of the decision. Retain the original 1,907-field interface."""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from scripts import mw_features as wf
from scripts.d24_source import anchors, minute_history
from scripts.fixed_guard import compare_features
from us500.alignment import aligned
from us500.legacy import overnight_legacy
from us500.sequence import path_statistics
from us500.feature import premkt, safe
from us500.history import calendar_features
from us500.prepare import assemble
from us500.core import ONE, require, save, digest, read, now
from us500.lock import verify_files


def store_wave(folder, z):
    out = {'r': z.r, 'spread': z.spread, 'pre': z.pre, 'previous': z.previous, 'rolls': z.rolls}
    np.savez_compressed(folder/'mw.npz', **out)
    z.quality.to_parquet(folder/'mw.parquet')


def read_wave(folder):
    quality = pd.read_parquet(folder/'mw.parquet')
    with np.load(folder/'mw.npz', allow_pickle=False) as data:
        raw = wf.Inputs(quality.index, **dict(data), quality=quality)
    return wf.design(raw)


def wave_at_cut(raw, cal, times):
    """Use trailing M5 until the real bar boundary, and a disjoint past RTH segment."""
    edge = times.m5.fillna(times.issue.dt.floor('5min'))
    price, spread, _ = wf.at_ends(raw, edge, 128)
    h = cal.close.searchsorted(edge-640*ONE, side='left')-1
    prev = pd.DatetimeIndex(cal.close.iloc[h.clip(min=0)])
    earlier, _, stamps = wf.at_ends(raw, prev, 64)
    first = pd.DatetimeIndex(cal.open.iloc[h.clip(min=0)]).as_unit('ns').asi8
    earlier[stamps < first[:, None]] = np.nan
    earlier[h<0] = np.nan
    require((edge <= times.issue).all() and (prev[h>=0] < edge.iloc[h>=0]-640*ONE).all(),
            'WAVELET_LOOKAHEAD')
    r = np.diff(np.log(price), axis=1)*1.e4
    previous = np.diff(np.log(earlier), axis=1)*1.e4
    hourly = (np.log(price[:, -1])-np.log(price[:, -13]))*1.e4
    rolls = wf.lagged(hourly, 64)
    q = pd.DataFrame(dict(observed_128=np.isfinite(r).sum(1), previous_64=np.isfinite(previous).sum(1),
                          issue_utc=times.issue, last_m5_end_utc=times.m5,
                          previous_end_utc=pd.Series(prev, index=cal.index).where(h>=0)), index=cal.index)
    return wf.Inputs(cal.index, r, spread[:, 1:], price, previous, rolls, q)


def fill_mix(z):
    """Rebuild the original interactions, retaining prior-session state features."""
    z['mix_gap_ret'] = z.pre_gap*z.pa_oc
    z['mix_gap_trend'] = z.pre_gap*z.trend_t20
    z['mix_sign'] = np.sign(z.pa_oc)*np.sign(z.pre_gap)
    z['mix_shock'] = z.pre_gapscale*z.vol_squeeze
    z['mix_impulse'] = safe(z.pre_gap, z.vol_rv20)
    z['mix_break'] = np.sign(z.pre_pd_high)+np.sign(z.pre_pd_low)
    z['mix_recoil'] = z.pre_gap*z.tec_rsi
    z['mix_mom'] = z.mom_z30*z.trend_t20
    z['mix_bear'] = z.pre_gap*(z.trend_t63<-.5).astype(int)
    z['mix_tail'] = z.vol_tail20*z.pre_gapscale
    z['mix_pos'] = z.tec_bb20*z.mom_z60
    z['mix_overnight'] = safe(z.vpre_rv240, z.vol_rv20)
    z['mix_spread'] = safe(z.micro_mean30, z.micro_sp)
    z['mix_range'] = safe(z.vpre_range120, z.pa_width)
    z['mix_opex'] = z.pre_gap*z.cal_expiry_proxy
    z['mix_tom'] = z.pre_gap*z.cal_tom
    z['mix_reversal'] = z.tec_bb5*z.mom_eff60
    z['mix_session'] = z.pa_eff*z.time_data_drift
    z['mix_jump'] = z.vol_jumps*z.pre_gap
    z['mix_age'] = z.pre_gap*z.cal_since_break
    z['mix_crowd'] = np.sign(z.trend_t5)+np.sign(z.trend_t20)+np.sign(z.pre_gap)+np.sign(z.mom_r60)
    z['state_overnight_momentum'] = z.mom_r240
    return z


def remap(raw, cal, times, previous, daily):
    """Retain completed RTH features only, rebuild all right-aligned inputs at their new clock.

    The legacy code filters UTC hours for a morning window. A constant translation of
    *both* coordinates maps the actual M5 close to that window. It does not move a
    single observation relative to its endpoint. The original source index is immutable.
    """
    s = times.finished.to_numpy(int)
    require((s <= np.arange(len(cal))).all() and (s >= 0).all(), 'RTH_FUTURE')
    x = previous.iloc[s].set_axis(cal.index).copy()
    past = daily.shift().iloc[s].set_axis(cal.index)
    edge = times.anchor.fillna(times.issue.dt.floor('min'))
    # The existing routines accept the next minute after the end-exclusive slice.
    right = cal.copy()
    right['open'] = edge+ONE
    current = premkt(raw, right, past)
    paths = path_statistics(raw, right).filter(regex='^on')
    # 08:xx to 14:xx UTC relative times span the entire pre-cutoff window of
    # every eligible snapshot, with endpoints aligned to the original 5-min phase.
    m5 = times.m5.fillna(times.issue.dt.floor('5min'))
    offset = 481*ONE
    clock = cal.copy()
    clock['open'] = m5-offset+ONE
    shifted = raw.copy(deep=False)
    shifted.index = raw.index-offset
    night = overnight_legacy(shifted, clock)
    phase = aligned(shifted, clock)
    require(len(night.columns) and len(phase.columns), 'SNAPSHOT_SUPPORT')
    for frame in [current, paths, calendar_features(cal), night, phase]:
        require(frame.index.equals(x.index) and set(frame) <= set(x), 'ASOF_COLUMNS')
        x[frame.columns] = frame
    return fill_mix(x).replace([np.inf,-np.inf],np.nan).astype(float)


def generate(raw, cal, method):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
        native, daily = assemble(raw, cal)
        times = anchors(raw, cal, method)
        if method == 'pre':
            x = native.x
            wave = wf.endpoints(raw, cal)
        else:
            x = remap(raw, cal, times, native.x, daily)
            wave = wave_at_cut(raw, cal, times)
    return x, times, wave, native, daily


def create(inputs, source, folder, method='close', previous=None):
    raw = minute_history(inputs, source)
    calendar = pd.read_parquet(source/'calendar.parquet')
    folder.mkdir(exist_ok=False, parents=True)
    save(folder/'request.json', dict(utc=now(), data=digest(source/'source.json'),
         program=digest(Path(__file__)), method=method))
    print('FEATURES', method, flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
        if previous is not None:
            require(method != 'pre', 'REQUIRE_REBUILD')
            md = read(previous/'ready.json')
            verify_files(previous, md['files'])
            require(md['method']=='pre' and md['data']==digest(source/'source.json'), 'PARENT')
            earlier = pd.read_parquet(previous/'x.parquet')
            old = pd.read_parquet(previous/'daily.parquet')
            times = anchors(raw, calendar, method)
            x = remap(raw, calendar, times, earlier, old)
            wave = wave_at_cut(raw, calendar, times)
            terminal = pd.read_parquet(previous/'terminal.parquet')
        else:
            x, times, wave, native, old = generate(raw, calendar, method)
            terminal = pd.DataFrame(dict(terminal=native.terminal), index=calendar.index)
        if method == 'pre':
            old.to_parquet(folder/'daily.parquet')
        terminal.to_parquet(folder/'terminal.parquet')
        store_wave(folder, wave)
        times.to_parquet(folder/'time.parquet')
        x.to_parquet(folder/'x.parquet', compression='zstd')
    require(x.index.equals(calendar.index) and x.columns.is_unique and
            times.loc['2026','ref'].notna().all(), 'FEATURE_OUTPUT')
    files = {f.name:digest(f) for f in folder.iterdir() if f.is_file()}
    save(folder/'ready.json', dict(method=method, data=digest(source/'source.json'),
         utc=now(), files=files, features=len(x.columns), sessions=len(x)))
    print('READY', x.shape, method, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','source','folder'):
        p.add_argument(key, type=Path)
    p.add_argument('--method',choices=['pre','close','open'],default='close')
    p.add_argument('--previous', type=Path)
    a = p.parse_args()
    create(**vars(a))
