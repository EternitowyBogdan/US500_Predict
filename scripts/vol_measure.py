"""Realized variance from exact observed CFD midquotes, no quote interpolation."""
from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from scipy.special import gamma
from us500.core import require, ONE, schedule
from scripts.vol_sources import START, END, FENCE

HORIZONS = {'I60': 1, 'D1': 1, 'D5': 5, 'D20': 20}


@dataclass
class Panel:
    calendar: pd.DataFrame
    daily: pd.DataFrame
    hour: pd.DataFrame
    opening: pd.DataFrame
    pre: pd.DataFrame
    bars: np.ndarray
    spreads: np.ndarray


def aligned(tape, keys):
    ns = tape.index.as_unit('ns').asi8
    require(tape.index.is_unique and tape.index.is_monotonic_increasing and
            str(tape.index.tz) == 'UTC', 'MINUTE_TIME')
    pos = np.searchsorted(ns, keys)
    good = (pos < len(ns)) & (ns[np.minimum(pos, len(ns)-1)] == keys)
    pos = np.where(good, pos, 0)
    def quote(k):
        a = tape['a_'+k].to_numpy()[pos]
        b = tape['b_'+k].to_numpy()[pos]
        require(not (good & ((a < b) | (b <= 0))).any(), 'CROSSED_SIDE')
        mid = (a+b)*.5
        return np.where(good, mid, np.nan), np.where(good, (a-b)*1.e4/mid, np.nan)
    return quote


def parzen(z):
    x = abs(z)
    return 1-6*x*x+6*x**3 if x <= .5 else (2*(1-x)**3 if x <= 1 else 0.)


def kernel(r, lag=6):
    """Parzen kernel with all minute autocovariances through lag. No boundary extension."""
    out = (r*r).sum(1)
    for h in range(1, lag+1):
        out += 2*parzen(h/(lag+1))*(r[:, h:]*r[:, :-h]).sum(1)
    return out


def grid_rv(logp, k):
    return np.sum((logp[:, k:]-logp[:, :-k])**2, axis=1)/k


def scales(logp, count=10):
    """Overlapping grids, finite-sample two-scale and minimum-noise linear multiscale RV."""
    n = logp.shape[1]-1
    require(n >= 2*count and count >= 5, 'MSRV_COUNT')
    k = np.arange(1, count+1, dtype=float)
    cols = np.column_stack([grid_rv(logp, int(h)) for h in k])
    # Cancel iid quote noise: expected noise is proportional to (n-k+1)/k, while
    # expected signal is proportional to (n-k+1)/n. Negative estimates stay missing.
    noise, signal = (n-k+1)/k, (n-k+1)/n
    w = noise[4]/noise[0]
    ts = (cols[:, 4]-w*cols[:, 0])/(signal[4]-w*signal[0])
    A = np.stack([signal, noise])
    W = np.diag(k*k/(n-k+1))
    coef = W @ A.T @ np.linalg.solve(A @ W @ A.T, np.array([1., 0.]))
    ms = cols@coef
    return cols[:, 4], np.where(ts > 0, ts, np.nan), np.where(ms > 0, ms, np.nan)


def preaverage(r, k=8):
    """Triangular pre-average with discrete iid-noise correction (feature only)."""
    t = np.arange(k+1)/k
    g = np.minimum(t, 1-t)
    c = np.lib.stride_tricks.sliding_window_view(r, k-1, axis=1)@g[1:-1]
    n = r.shape[1]
    v = n*((c*c).mean(1)-.5*(np.diff(g)**2).sum()*(r*r).mean(1))/(g*g).sum()
    return np.where(v > 0, v, np.nan)


def measure(px, width):
    """Rows are equal-length individual sessions. px includes the opening boundary."""
    require(px.shape == width.shape and px.ndim == 2 and
            (px.shape[1]-1) % 5 == 0 and px.shape[1] >= 61, 'PANEL_SHAPE')
    u = 100.*np.log(px)
    r = np.diff(u, axis=1)
    q = np.diff(u[:, ::5], axis=1)
    n = q.shape[1]
    rv = (q*q).sum(1)
    rv = np.where(rv > 0, rv, np.nan)
    a = np.abs(q)
    bipower = .5*np.pi*n/(n-1)*(a[:, 1:]*a[:, :-1]).sum(1)
    mu = 2**(2/3)*gamma(7/6)/np.sqrt(np.pi)
    tripower = n*n/(n-2)*((a[:, :-2]*a[:, 1:-1]*a[:, 2:])**(4/3)).sum(1)/mu**3
    med = np.median(np.lib.stride_tricks.sliding_window_view(a, 3, axis=1), axis=-1)
    mrv = np.pi/(6-4*np.sqrt(3)+np.pi)*n/(n-2)*(med**2).sum(1)
    minrv = np.pi/(np.pi-2)*n/(n-1)*(np.minimum(a[:, :-1], a[:, 1:])**2).sum(1)
    sub, ts, ms = scales(u)
    # Ranges use a synchronous path sampled at minute boundaries, never a sum of
    # bid/ask intraminute extrema that need not have occurred simultaneously.
    hi, lo, op, cl = u.max(1), u.min(1), u[:, 0], u[:, -1]
    middle = np.lib.stride_tricks.sliding_window_view(u, 6, axis=1)[:, ::5, :]
    spread = width[:, 1:]
    neg = (np.minimum(q, 0.)**2).sum(1)
    pos = (np.maximum(q, 0.)**2).sum(1)
    rq = n*(q**4).sum(1)/3.
    rv1 = (r*r).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        values = dict(rv=rv, sigma=np.sqrt(rv), rv1=rv1, subrv=sub, tsrv=ts, msrv=ms,
                      kernel=kernel(r), preavg=preaverage(r), bpv=bipower, tpq=tripower,
                      jump=np.maximum(0., rv-bipower), continuous=np.minimum(rv, bipower),
                      medrv=mrv, minrv=minrv, quart=rq, down=neg, up=pos,
                      variation_ratio=neg/rv, rqroot=np.sqrt(rq), quart_ratio=rq/rv**2,
                      rr=(np.ptp(middle, axis=-1)**2).sum(1)/(4*np.log(2)),
                      park=(hi-lo)**2/(4*np.log(2)), gk=.5*(hi-lo)**2-(2*np.log(2)-1)*(cl-op)**2,
                      rs=(hi-op)*(hi-cl)+(lo-op)*(lo-cl), ret=cl-op, overnight_start=op, close=cl,
                      intrarange=hi-lo, last_hour=(q[:, -12:]**2).sum(1),
                      first_hour=(q[:, :12]**2).sum(1), lastret=q[:, -12:].sum(1),
                      extreme=a.max(1), signed3=(q**3).sum(1)/rv**1.5,
                      roll=2*np.sqrt(np.maximum(0., -((r[:, 1:]-r[:, 1:].mean(1, keepdims=True))*
                            (r[:, :-1]-r[:, :-1].mean(1, keepdims=True))).mean(1))),
                      spread=np.median(spread, axis=1), end_spread=spread[:, -1],
                      p90=np.quantile(spread, .9, axis=1), points=np.isfinite(r).sum(1),
                      endpoint_ok=np.isfinite(q).all(1), m1_ok=np.isfinite(r).all(1))
    return pd.DataFrame(values).replace([np.inf, -np.inf], np.nan), q


def make_panel(tape, calendar):
    require(calendar.index.is_unique and calendar.index.is_monotonic_increasing, 'CALENDAR_ORDER')
    op = pd.DatetimeIndex(calendar.open).as_unit('ns').asi8
    length = ((calendar.close-calendar.open)//ONE).to_numpy(int)
    require(np.isin(length, [210, 390]).all(), 'RTH_HOURS')
    times = op[:, None] + np.arange(390)[None, :]*ONE.value
    at = aligned(tape, times)
    start, start_width = at('open')
    px, width = at('close')
    px = np.column_stack([start[:, 0], px])
    width = np.column_stack([start_width[:, 0], width])
    px[np.arange(391)[None, :] > length[:, None]] = np.nan
    width[np.isnan(px)] = np.nan
    full = []
    bars = np.full((len(length), 78), np.nan)
    for n in np.unique(length):
        take = length == n
        d, q = measure(px[take, :n+1], width[take, :n+1])
        d.index = calendar.index[take]
        bars[take, :n//5] = q
        full.append(d)
    daily = pd.concat(full).sort_index()
    daily['minutes'] = length
    daily['missing'] = length-np.isfinite(px[:, 1:]).sum(axis=1)
    daily['gap'] = daily.overnight_start-daily.close.shift()
    k = .34/(1.34+21/19)
    daily['yz'] = (daily.gap.rolling(20).var()+k*daily.ret.rolling(20).var()+
                   (1-k)*daily.rs.rolling(20).mean())
    hr = measure(px[:, 60:121], width[:, 60:121])[0].set_axis(calendar.index)
    opening = measure(px[:, :61], width[:, :61])[0].set_axis(calendar.index)
    pre_keys = op[:, None]-ONE.value*(6+5*np.arange(72, -1, -1))[None, :]
    pre, pre_width = aligned(tape, pre_keys)('close')
    rp = 100.*np.diff(np.log(pre), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        before = pd.DataFrame(dict(
            pre_60=np.sum(rp[:, -12:]**2, 1), pre_ret=np.sum(rp[:, -12:], 1),
            pre_360=np.sum(rp**2, 1), pre_available=np.isfinite(rp).sum(1),
            pre_spread=pre_width[:, -1], pre_spread_p90=np.nanquantile(pre_width, .90, axis=1),
            gap_before=100*np.log(pre[:, -1])-daily.close.shift().to_numpy()), index=calendar.index)
    # The final premarket close came from [09:24,09:25) ET.
    return Panel(calendar, daily, hr, opening, before, bars, width[:, 5::5])


def labels(panel, key):
    """Previous H full observations vs next H full observations, with no gaps or extrapolation."""
    h = HORIZONS[key]
    part = panel.hour if key == 'I60' else panel.daily
    base = part.rv.where(part.rv.gt(0))
    observed = part.m1_ok.astype(int).rolling(h).sum().eq(h)
    prior = base.rolling(h).mean().shift()
    target = base.rolling(h).mean().shift(1-h)
    ready = prior.notna() & target.notna()
    clock = panel.calendar
    intraday = key == 'I60'
    issue = clock.open+60*ONE if intraday else clock.open-pd.Timedelta(milliseconds=1)
    end = clock.open+120*ONE if intraday else clock.close.shift(1-h)
    prev_end = (clock.open+120*ONE if intraday else clock.close).shift()
    require((prev_end.dropna() < issue.loc[prev_end.notna()]).all() and
            ((end > issue) | end.isna()).all(), 'LABEL_CLOCK')
    return pd.DataFrame(dict(issue=issue, previous_end=prev_end, end=end, previous=prior,
        target=target, actual=(target > prior).astype(float).where(ready), eligible=ready,
        complete=ready & observed.shift(fill_value=False) & observed.shift(1-h, fill_value=False),
        source_ok=part.endpoint_ok, observed=base), index=clock.index)


def production_panel(tape, test=False):
    end = END if test else FENCE-pd.Timedelta(days=1)
    require(test or tape.index.max() < FENCE.tz_localize('UTC'), 'TRAIN_TAPE_CUTOFF')
    return make_panel(tape, schedule(START, end))
