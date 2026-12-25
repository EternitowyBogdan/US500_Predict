"""Causal feature blocks. Index t contains entries observable at the decision for t."""
from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
import pywt
from scipy.signal import hilbert
from scripts.vol_sources import validate_external, EVENTS
from scripts.vol_measure import HORIZONS
from us500.core import require


@dataclass
class Design:
    key: str
    x: pd.DataFrame
    cols: dict[str, list[str]]
    r: np.ndarray
    rv: np.ndarray
    vix: np.ndarray


def previous_windows(a, n):
    """Lag the right boundary. Missing data are never backfilled."""
    v = np.r_[np.full(n, np.nan), np.asarray(a, float)]
    return np.lib.stride_tricks.sliding_window_view(v, n)[:-1]


def spectra(panel, key):
    """Computed independently within each historical window. No wavelet sees the query day."""
    # The hour uses the previous hour path. Daily features use 64 intervals before
    # yesterday's close. A short session cannot provide a full daily history.
    hr = key == 'I60'
    n = 12 if hr else 64
    a = panel.bars[:, 12:24] if hr else panel.bars[:, -64:]
    a = np.vstack([np.full((1, n), np.nan), a[:-1]])
    fast = {'dwt': {}, 'packet': {}, 'cwt': {}, 'fourier': {}, 'rough': {}, 'recurrence': {}, 'ssa': {}}
    valid = np.isfinite(a).all(1)
    x = a[valid]
    def capture(g, k, v):
        row = np.full(len(a), np.nan)
        row[valid] = v
        fast[g][k] = row
    if len(x):
        for i, d in enumerate(pywt.wavedec(x, 'haar', mode='periodization', level=2 if hr else 4, axis=-1)):
            capture('dwt', 'haar'+str(i), (d*d).sum(1))
        # Non-overlapping level-two Haar packets
        for hi in [np.add, np.subtract]:
            z = hi(x[:, ::2], x[:, 1::2])/np.sqrt(2.)
            for lo in [np.add, np.subtract]:
                y = lo(z[:, ::2], z[:, 1::2])/np.sqrt(2.)
                capture('packet', 'bp'+str(len(fast['packet'])), (y*y).sum(1))
        wav, _ = pywt.cwt(x, [1., 2., 3.] if hr else [2., 4., 8.], 'cmor1.5-1.0', axis=1)
        for i, band in enumerate(wav):
            capture('cwt', 'morlet'+str(i), (abs(band)**2).mean(1))
        power = np.abs(np.fft.rfft(x, axis=1))**2/n
        for j, col in enumerate(np.array_split(power[:, 1:], 3, axis=1)):
            capture('fourier', 'freq'+str(j), col.sum(1))
        stft = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, n//2, axis=1)[:, ::n//4]*
                           np.hanning(n//2), axis=-1)
        capture('fourier', 'spectral_end', (abs(stft[:, -1])**2).sum(1))
        capture('fourier', 'spectral_shift', (abs(stft[:, -1])-abs(stft[:, 0])).mean(1))
        capture('fourier', 'envelope', abs(hilbert(x, axis=-1))[:, -(n//4):].mean(1))
        k = 4 if hr else 12
        h = np.lib.stride_tricks.sliding_window_view(np.cumsum(x, axis=1), k, axis=1)
        spec = np.linalg.svd(h, compute_uv=False)**2
        w = spec/(1.e-10+spec.sum(1, keepdims=True))
        capture('ssa', 'first', w[:, 0])
        capture('ssa', 'entropy', -(w*np.log(1.e-10+w)).sum(1))
        capture('ssa', 'residual', spec[:, 2:].sum(1))
        u = np.log(1.e-3+np.abs(x))
        sd = u.std(1, keepdims=True)
        y = (u-u.mean(1, keepdims=True))/(sd+.01)
        ix = np.triu_indices(n, k=1)
        for threshold, tag in [(.25, 'tight'), (.75, 'wide')]:
            rec = np.abs(y[:, :, None]-y[:, None, :]) <= threshold
            relations = rec[:, ix[0], ix[1]]
            nxt = rec[:, 1:, 1:] & rec[:, :-1, :-1]
            den = np.triu(rec[:, :-1, :-1], k=1).sum((1, 2))
            capture('recurrence', 'rate_'+tag, relations.mean(1))
            capture('recurrence', 'pairs_'+tag, np.triu(nxt, k=1).sum((1, 2))/(den+1.))
        for q in (1, 2):
            steps = (1, 2, 4) if hr else (1, 2, 4, 8, 16)
            grid = np.log(steps)
            structure = np.column_stack([(abs(u[:, lag:]-u[:, :-lag])**q).mean(1) for lag in steps])
            slope = (np.log(1.e-6+structure)@(grid-grid.mean()))/(len(grid)*grid.var())
            capture('rough', 'hurst'+str(q), slope/q)
        if not hr:
            profile = (x-x.mean(1, keepdims=True)).cumsum(1)
            exponents = {}
            sizes = [4, 8, 16]
            for q in (-2., 2., 4.):
                curve = []
                for size in sizes:
                    u = profile.reshape(len(x), -1, size)
                    f = np.column_stack([np.ones(size), np.arange(size)])
                    e = u-u@(f@np.linalg.pinv(f))
                    curve.append(np.log(((e*e).mean(2)+1.e-9)**(q/2)).copy())
                    curve[-1] = np.log(np.exp(curve[-1]).mean(1))/q
                g = np.log(sizes)
                exponents[q] = (np.column_stack(curve)@(g-g.mean()))/(len(g)*g.var())
            capture('rough', 'dfa', exponents[2.])
            capture('rough', 'width', exponents[-2.]-exponents[4.])
    return fast


def context(panel, key):
    """Short vs long histories, downside, discontinuities and predetermined calendar."""
    d = panel.hour if key == 'I60' else panel.daily
    v = d.rv
    r = d.ret
    index = panel.calendar.index
    prior = v.shift()
    lag = r.shift()
    short = prior.rolling(5, min_periods=3).mean()
    long = prior.rolling(22, min_periods=10).mean()
    h = HORIZONS[key]
    base = dict(day=prior, week=short, month=long)
    aux = {'block': prior.rolling(h).mean(), 'ewma': prior.ewm(alpha=.06, adjust=False, min_periods=5).mean()}
    for j in (2, 3, 5, 10, 22):
        aux['rv_lag'+str(j)] = v.shift(j)
    aux.update(dispersion=prior.rolling(22, min_periods=10).std(),
               high=prior.rolling(22, min_periods=10).max(),
               slow=prior.rolling(66, min_periods=25).mean(),
               ratio=short/long, short_ratio=prior/short, signed=lag)
    jump = dict(jump=d.jump.shift(), bpv=d.bpv.shift(), gap5=d.jump.shift().rolling(5, min_periods=3).mean(),
                jump_intensity=(d.jump/d.rv).shift(), max_abs=d.extreme.shift(),
                plus=d.up.shift(), minus=d.down.shift(), leverage=lag.clip(upper=0))
    micro = d[['spread', 'p90', 'roll', 'end_spread', 'points']].shift().to_dict('series')
    session = dict(open_var=d.first_hour.shift(), close_var=d.last_hour.shift(),
                   close_ret=d.lastret.shift(), open_ratio=(d.first_hour/d.rv).shift(),
                   close_ratio=(d.last_hour/d.rv).shift(), short=(panel.calendar.close-panel.calendar.open
                   < pd.Timedelta(hours=6)).astype(float), weekday=index.dayofweek.to_numpy(float),
                   month=np.asarray(index.month, dtype=float))
    for j in (1, 2):
        session['w'+str(j)] = np.cos(2*np.pi*index.dayofweek*j/5.)
        session['m'+str(j)] = np.sin(2*np.pi*index.month*j/12.)
    if key == 'I60':
        o = panel.opening
        session.update(now_rv=o.rv, now_ret=o.ret, now_roll=o.roll, now_kernel=o.kernel,
                       now_jump=o.jump, now_negative=o.down, now_spread=o.spread,
                       previous_day=panel.daily.rv.shift(), typical_ratio=(d.rv/o.rv).shift().rolling(20, min_periods=8).median())
    z = np.log(prior.clip(lower=1.e-10))
    def history(series, days):
        return series.rolling(days, min_periods=days//2)
    normalized = (z-history(z, 22).mean())/(history(z, 22).std()+.1)
    tails = dict(negative=(lag.clip(upper=0)**2), neg5=history(lag.clip(upper=0)**2, 5).mean(),
                 neg22=history(d.down.shift(), 22).mean(), signed3=d.signed3.shift(),
                 state=normalized, spike=(normalized.clip(lower=0)**2), change5=history(z, 5).mean()-history(z, 22).mean(),
                 change22=history(z, 22).mean()-history(z, 66).mean(), level99=history(prior, 125).quantile(.95))
    event = normalized.gt(1.5).astype(float).where(normalized.notna())
    tails['event'] = event
    tails['cluster'] = event.ewm(alpha=.3, adjust=False).mean()
    tails['jump_cluster'] = ((d.jump/d.rv).shift()>.3).where(prior.notna()).astype(float).ewm(alpha=.15, adjust=False).mean()
    return dict(har=base, history=aux, jumps=jump, micro=micro, clock=session, regimes=tails,
                pre=panel.pre.to_dict('series'))


def indicators(ext, d, intraday):
    # All columns are already available with a conservative date lag.
    v = ext.VIX
    implied = v**2/(252.*(6.5 if intraday else 1.))
    past = d.rv.shift().rolling(20, min_periods=12).mean()
    iv = dict(vix=v, var=implied, vix_change=np.log(v).diff(),
              slope_short=np.log(v/ext.VIX9D), slope_mid=np.log(ext.VIX3M/v),
              slope_long=np.log(ext.VIX1Y/ext.VIX3M), curve=np.log(ext.VIX9D*ext.VIX3M/(v*v)),
              curve3=np.log(v*ext.VIX6M/ext.VIX3M**2), curve6=np.log(ext.VIX3M*ext.VIX1Y/ext.VIX6M**2))
    basis = dict(gap=implied-past, relative=implied/past, short_gap=(ext.VIX9D/v)**2*implied-
                 d.rv.shift().rolling(5, min_periods=3).mean(), vvix=ext.VVIX, skew=ext.SKEW,
                 vvix_ratio=ext.VVIX/v, change_skew=ext.SKEW.diff())
    short = dict(value=ext.VIX1D, rel=ext.VIX1D/v)
    cross = {}
    factors = ['VXN', 'RVX', 'GVZ', 'OVX', 'VXEEM', 'VXD', 'VXTLT']
    for col in factors:
        cross[col] = np.log(ext[col])
        cross['chg_'+col] = cross[col].diff()
        cross['rel_'+col] = cross[col]-np.log(v)
    # Contemporaneous changes here refer to lagged EOD changes, never the current day.
    a = np.log(ext[factors]).diff()
    cross.update(market=a.mean(1), dispersion=a.std(1))
    corr = {}
    for c in factors:
        corr[c] = np.log(v).diff().rolling(44, min_periods=22).corr(a[c])
    curve = dict(short=ext.Y3MONTH, front=ext.Y2YEAR, long=ext.Y10YEAR,
                 slope=ext.Y10YEAR-ext.Y2YEAR, steep=ext.Y30YEAR-ext.Y3MONTH,
                 curve=ext.Y10YEAR+ext.Y3MONTH-2.*ext.Y2YEAR,
                 change=ext.Y10YEAR.diff(), risk=ext.Y10YEAR.diff().rolling(22, min_periods=8).std())
    flags = {}
    for event in EVENTS:
        release = ext['asof_'+event]
        flags['since_'+event] = (ext.index.to_series()-release).dt.days.clip(upper=65)
        flags['after_'+event] = ((release != release.shift()) & release.notna()).astype(float)
    return dict(term=iv, implied=basis, short=short, cross=cross, correlations=corr, rates=curve, event=flags)


def design(panel, ext, key):
    idx = panel.calendar.index
    validate_external(ext, idx)
    daily = panel.hour if key == 'I60' else panel.daily
    blocks = context(panel, key)
    range_names = ['rr', 'park', 'gk', 'rs', 'intrarange']+([] if key == 'I60' else ['yz'])
    blocks.update(noise={k: daily[k].shift() for k in ('rv1', 'subrv', 'tsrv', 'msrv', 'kernel',
                                                       'preavg', 'minrv', 'medrv')},
                  ranges={k: daily[k].shift() for k in range_names},
                  quality={k: daily[k].shift() for k in ('tpq', 'quart', 'rqroot', 'quart_ratio')})
    blocks.update(spectra(panel, key))
    blocks.update(indicators(ext, daily, key == 'I60'))
    blocks['network'] = network(ext)
    frames = {name: pd.DataFrame(parts, index=idx).astype(float).add_prefix(name+'_') for name, parts in blocks.items()}
    f = pd.concat(frames.values(), axis=1).replace([np.inf, -np.inf], np.nan)
    require(f.index.equals(idx) and f.columns.is_unique and f.shape[1] > 100, 'FEATURE_AXES')
    return Design(key, f, {k: list(v.columns) for k, v in frames.items()},
                  daily.ret.to_numpy(), daily.rv.to_numpy(), ext.VIX.to_numpy())


def network(ext, size=66, steps=5):
    """Lagged implied-index panel. Generalized VAR(1) FEVD and spectral concentration.

    Input is daily log changes in four implied-volatility indices, not underlying returns.
    The calculation uses only the last size *available* EOD rows ending at the forecast.
    """
    series = np.log(ext[['VIX', 'VXN', 'GVZ', 'OVX']]).diff().to_numpy()
    cols = ('connected', 'received', 'sent', 'pca_share', 'common', 'dispersion', 'outliers',
            'pca_second', 'var1', 'propagation', 'predictive_gain')
    rows = np.full((len(series), len(cols)), np.nan)
    for t in range(size-1, len(series)):
        a = series[t-size+1:t+1]
        ok = np.isfinite(a).all(1)
        if ok.sum() < size*.85:
            continue
        mu, scale = a[ok].mean(0), a[ok].std(0)
        if np.any(scale < 1.e-7):
            continue
        x = (a-mu)/scale
        pairs = ok[1:] & ok[:-1]
        lag, now_x = x[:-1][pairs], x[1:][pairs]
        ar = np.linalg.solve(lag.T@lag+.2*np.eye(4), lag.T@now_x).T
        residuals = now_x-lag@ar.T
        cov = residuals.T@residuals/len(lag)+1.e-8*np.eye(4)
        matrix = np.eye(4)
        contributions = np.zeros_like(matrix)
        for _ in range(steps):
            contributions += (matrix@cov)**2/np.diag(cov)[None, :]
            matrix = matrix@ar
        ratio = contributions/contributions.sum(1, keepdims=True)
        cross = ratio-np.diag(np.diag(ratio))
        eigen, vectors = np.linalg.eigh(x[ok].T@x[ok]/ok.sum())
        v = vectors[:, -1]
        g = x[ok][-1]@(v if v.sum() >= 0. else -v)
        single = lag[:, 0]
        self_error = now_x[:, 0]-single*(single@now_x[:, 0])/(single@single+.2)
        mp_edge = (1+np.sqrt(len(eigen)/ok.sum()))**2
        rows[t] = (cross.sum()/len(cross), cross[0].sum(), cross[:, 0].sum(),
                   eigen[-1]/eigen.sum(), g, eigen.std(), (eigen > mp_edge).sum(), eigen[-2],
                   (ar@x[ok][-1])[0], np.linalg.norm(matrix, ord='fro'),
                   np.log((self_error@self_error+1.e-8)/(residuals[:, 0]@residuals[:, 0]+1.e-8)))
    return {col: rows[:, j] for j, col in enumerate(cols)}
