"""F6 is a price magnitude experiment, not a directional volatility bet.

1. The already issued ST19 Open is preserved. The sign of the ST19 pair is
   frozen as soon as the Close prediction is available.
2. Fit a new robust absolute move regression. XGB is an *input*, never used as
   a price sign. Compare with the same regression omitting just the XGB block.
3. An optional 10:30 ET update has a different information set and benchmark.
4. Missing or stale evidence is recorded, never silently replaced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.shadow_six import DAY
from scripts.shadow_guard import forecast_gate
from us500.core import ONE, require
from us500.models import scale

SIGN_SOURCE = 'ST19_1_0'
PRIMARY = 'D24'
UPDATE = 'I60'
MINIMUM = 252
PENALTY = .12
CLIP = .85
ITERATIONS = 8
XGB_FEATURES = ['xgb_level', 'xgb_up', 'xgb_vs_previous', 'xgb_present']
VERSION = 'F6.1'


def take(frame, pos, ix):
    """Last scheduled row, never the last convenient non-null result."""
    out = frame.iloc[np.maximum(pos, 0)].copy()
    out.index = ix
    out = out.where(pd.Series(pos >= 0, index=ix), np.nan, axis=0)
    return out


def inputs(panel, vol, mode):
    """Produce a causal magnitude design for every session, including warm-up."""
    require(mode in (PRIMARY, UPDATE), 'F6_CLOCK')
    cal = panel.calendar
    ix = cal.index
    require(ix.equals(vol.index) and (vol.issue == cal.open+60*ONE).all(), 'F6_I60_CLOCK')
    when = cal.close-DAY if mode == PRIMARY else vol.issue
    pos = np.searchsorted(pd.DatetimeIndex(vol.issue), pd.DatetimeIndex(when), side='right')-1
    # The latest complete RTH may end exactly at the origin. A still-open
    # session never contributes its full-session statistics.
    past = cal.close.searchsorted(when, side='right')-1
    require((past < np.arange(len(cal))).all() and
            (pos <= np.arange(len(cal)) - int(mode == PRIMARY)).all(), 'F6_TIME_TRAVEL')
    data = panel.daily
    lag = pd.DataFrame(index=ix)
    for n in (1, 5, 22):
        lag['rv'+str(n)] = np.log(data.rv.rolling(n, min_periods=max(1, n//2)).mean())
        lag['size'+str(n)] = np.log1p(data.ret.abs().rolling(n, min_periods=max(1, n//2)).mean()*100.)
    lag['jump'] = data.jump/data.rv
    lag['down'] = data.down/data.rv
    lag['last_ret'] = data.ret
    lag['range'] = data.intrarange
    lag['last_spread'] = data.spread
    lag['early'] = (data.minutes < 390).astype(float)
    lag['completed'] = cal.close
    x = take(lag, past, ix)
    history_end = x.pop('completed')
    x['weekday_sin'] = np.sin(2*np.pi*ix.weekday/5)
    x['weekday_cos'] = np.cos(2*np.pi*ix.weekday/5)
    x['calendar_gap'] = ix.to_series().diff().dt.days
    x['duration'] = (cal.close-cal.open)/ONE
    x['history_age'] = (when-history_end)/DAY
    # The I60 forecast and its first-hour information are indexed by *issue*,
    # never by the end, result or eligibility of the second hour.
    z = take(vol[['issue', 'first_return', 'first_rv', 'previous', 'first_spread',
                  'XGB_variance', 'XGB', 'input_ready', 'rv_trained']], pos, ix)
    valid = (z.input_ready.eq(True) & z.XGB.notna() & z.XGB_variance.gt(0) &
             z.previous.gt(0) & (z.rv_trained < z.issue))
    require((history_end.isna() | (history_end <= when)).all() and
            (z.issue.isna() | (z.issue <= when)).all(), 'F6_FUTURE_FEATURE')
    if mode == PRIMARY:
        require((z.issue.isna() | (z.issue < cal.open)).all(), 'F6_SAME_DAY')
    x['first_move'] = z.first_return.abs()
    x['first_return'] = z.first_return
    x['first_logrv'] = np.log(z.first_rv)
    x['prior_i60'] = np.log(z.previous)
    x['opening_spread'] = z.first_spread
    x['hours_since_i60'] = (when-z.issue)/(60*ONE)
    x['xgb_level'] = np.log(z.XGB_variance.where(valid))
    x['xgb_up'] = z.XGB.where(valid)
    x['xgb_vs_previous'] = np.log((z.XGB_variance/z.previous).where(valid))
    x['xgb_present'] = valid.astype(float)
    info = pd.DataFrame(dict(issued=when, xgb_at=z.issue, xgb_score=z.XGB, xgb_ready=valid,
                             xgb_level=z.XGB_variance, completed=history_end), index=ix)
    return x.replace([np.inf, -np.inf], np.nan).astype(float), info


def fit_size(a, b, y):
    """Penalized Huber IRLS on log1p absolute O→C basis points. Fixed recipe."""
    require(len(y) >= MINIMUM and len(a) == len(y) and np.isfinite(y).all() and
            (y >= 0).all(), 'F6_SIZE_SAMPLE')
    u, v = scale(a, b)
    u, v = np.c_[np.ones(len(u)), u], np.c_[np.ones(len(v)), v]
    t = np.log1p(y)
    reg = np.eye(u.shape[1])*PENALTY*len(t)
    reg[0, 0] = 0.
    beta = np.zeros(u.shape[1])
    beta[0] = np.median(t)
    for _ in range(ITERATIONS):
        weight = np.minimum(1., CLIP/(np.abs(t-u@beta)+1.e-10))
        beta = np.linalg.solve(u.T@(weight[:, None]*u)+reg, u.T@(weight*t))
    median_bias = np.median(t-u@beta)
    pred = np.expm1(v@beta+median_bias)
    require(np.isfinite(pred).all(), 'F6_REGRESSION_FAILED')
    return np.maximum(.01, pred)


def training(end, issue, target, i):
    index = np.arange(len(target))
    t = np.flatnonzero((index >= 22) & (index < i-1) & (end < issue) & np.isfinite(target))
    require(len(t) >= MINIMUM and t[-1]+1 < i and end[t].max() < issue, 'F6_UNMATURED_LABEL')
    return t


def forecasts(panel, vol, truth, price, mode):
    """Issue only using the opening estimate saved at Open−24 h.

    For the update, the actual open is already observable and the remaining
    horizon is explicitly shown. The day-ahead forecast is never overwritten.
    """
    ix = panel.calendar.index
    require(ix.equals(truth.index) and ix.equals(vol.index) and
            price.index.is_unique and price.index.isin(ix).all(), 'F6_ALIGNMENT')
    design, log = inputs(panel, vol, mode)
    target = (1.e4*(truth.c-truth.o).abs()/truth.o).where(truth.eligible).to_numpy()
    end = pd.DatetimeIndex(truth.end_ts)
    use = [design.to_numpy(), design.drop(columns=XGB_FEATURES).to_numpy()]
    out = []
    by_time = vol.set_index('issue', drop=False)
    require(by_time.index.is_unique, 'F6_DUPLICATE_ORIGIN')
    for day, p in price.iterrows():
        i = ix.get_loc(day)
        info = log.iloc[i]
        sign = np.sign(p[SIGN_SOURCE+'_close']-p[SIGN_SOURCE+'_open'])
        require(p.origin_open == truth.open_ts.iloc[i]-DAY and
                p.origin_close == truth.end_ts.iloc[i]-DAY and
                p.origin_open < p.origin_close <= info.issued < truth.end_ts.iloc[i], 'F6_DUAL_ORIGIN')
        t = training(end, info.issued, target, i)
        base = p[SIGN_SOURCE+'_open'] if mode == PRIMARY else vol.first_open.iloc[i]
        record_at_origin = by_time.loc[info.xgb_at] if info.xgb_at in by_time.index else None
        status = forecast_gate(panel.calendar, p, record_at_origin)
        if not (np.isfinite(base) and base > 0 and np.isfinite(sign) and sign != 0):
            status = 'NO_DIRECTION_OR_OPEN'
        elif not info.xgb_ready:
            status = 'MISSING_I60_INPUT'
        record = dict(**info.to_dict(), n=len(t), last_label=end[t[-1]], sign=sign,
                      opened=base, status=status, size_bp=np.nan, magnitude=np.nan,
                      forecast=np.nan, closing=np.nan, no_xgb=np.nan, naive=np.nan)
        if status == 'OK':
            full, ablated = [fit_size(mat[t], mat[[i]], target[t])[0] for mat in use]
            delta = sign*base*full/1.e4
            ctrl = sign*base*ablated/1.e4
            typical = base*np.median(target[t[-63:]])/1.e4
            record.update(size_bp=full, magnitude=abs(delta), forecast=delta,
                          closing=base+delta, no_xgb=ctrl, naive=typical)
            require(record['closing'] > 0 and np.sign(delta) == sign, 'F6_DIRECTION')
        out.append(record)
    return pd.DataFrame(out, index=price.index)
