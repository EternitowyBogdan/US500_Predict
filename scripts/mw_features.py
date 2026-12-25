"""Causal Markov and wavelet inputs from exact, observed M5 endpoints of a BID/ASK M1 tape."""
from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
import pywt
from numpy.lib.stride_tricks import sliding_window_view

from us500.core import ONE, require


@dataclass
class Inputs:
    index: pd.DatetimeIndex
    r: np.ndarray
    spread: np.ndarray
    pre: np.ndarray
    previous: np.ndarray
    rolls: np.ndarray
    quality: pd.DataFrame


@dataclass
class Design:
    index: pd.DatetimeIndex
    context: np.ndarray
    symbols: dict
    waves: dict
    quality: pd.DataFrame


def avg(x):
    count = np.isfinite(x).sum(axis=1)
    return np.divide(np.nansum(x, axis=1), count, out=np.full(len(x), np.nan), where=count > 0)


def rms(x):
    return np.sqrt(avg(x*x))


def quant(x, p=.5):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanquantile(x, p, axis=1)


def lagged(x, width):
    """Previous width session measurements. No repetition to fill leading gaps."""
    return sliding_window_view(np.r_[np.full(width, np.nan), x], width)[:-1].copy()


def at_ends(raw, ends, length):
    """For each M5 boundary take only the M1 close stamped one minute earlier."""
    n = len(ends)
    last = pd.DatetimeIndex(ends).as_unit('ns').asi8
    stamp = last[:, None] - ONE.value*(1 + 5*np.arange(length, -1, -1))
    ix = pd.to_datetime(stamp.ravel(), utc=True)
    loc = raw.index.get_indexer(ix).reshape(n, length+1)
    bid = raw.b_close.to_numpy()[loc]
    ask = raw.a_close.to_numpy()[loc]
    valid = (loc >= 0) & np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)
    mid = np.where(valid, (bid+ask)*.5, np.nan)
    return mid, 10000*(ask-bid)/mid, stamp


def endpoints(raw, sessions):
    require(str(raw.index.tz) == 'UTC' and raw.index.is_unique and
            raw.index.is_monotonic_increasing, 'TAPE_ORDER')
    require(sessions.index.is_unique and sessions.index.is_monotonic_increasing, 'DATE_ORDER')
    latest = sessions.open - 5*ONE
    price, spread, stamps = at_ends(raw, latest, 128)
    require((pd.DatetimeIndex(latest).minute % 5 == 0).all(), 'M5_ALIGNMENT')
    prev_end = sessions.close.shift(1)
    # First day has no prior session. Do not select any bars before the first calendar date.
    prev_end.iloc[0] = latest.iloc[0]
    prior, _, prev_stamps = at_ends(raw, prev_end, 64)
    first_ns = pd.DatetimeIndex(sessions.open.shift(1)).as_unit('ns').asi8[:, None]
    prior[prev_stamps < first_ns] = np.nan
    prior[0, :] = np.nan
    require((stamps[:, -1] < pd.DatetimeIndex(sessions.open).as_unit('ns').asi8 - ONE.value).all()
            and (prev_stamps[1:, -1] < stamps[1:, 0]).all(), 'FUTURE_BAR')
    r = np.diff(np.log(price), axis=1)*1.e4
    previous = np.diff(np.log(prior), axis=1)*1.e4
    hourly = (np.log(price[:, -1])-np.log(price[:, -13]))*1.e4
    rolls = lagged(hourly, 64)
    quality = pd.DataFrame(dict(
        observed_128=np.isfinite(r).sum(1), observed_64=np.isfinite(r[:, -64:]).sum(1),
        previous_64=np.isfinite(previous).sum(1), daily_64=np.isfinite(rolls).sum(1),
        last_exact=np.isfinite(price[:, -1]), last_pair=np.isfinite(r[:, -1]),
        issue_utc=sessions.open-pd.Timedelta(milliseconds=1), last_m5_end_utc=latest,
        latest_allowed_stamp_utc=latest-ONE), index=sessions.index)
    return Inputs(sessions.index, r, spread[:, 1:], price, previous, rolls, quality)


def convolve(x, kernel, dilation=1, decimate=False):
    """Right-aligned FIR with valid support. No wrap, padding or gap interpolation."""
    h = np.asarray(kernel)
    require(h.ndim == 1 and len(h) >= 2 and dilation >= 1, 'FILTER_SHAPE')
    width = 1+(len(h)-1)*dilation
    require(width <= x.shape[1], 'SHORT_WINDOW')
    windows = sliding_window_view(x, width, axis=1)[..., ::dilation]
    # IEEE NaN propagation deliberately excludes incompletely observed filter supports.
    out = windows @ h[::-1]
    return out[:, (out.shape[1]-1) % 2::2] if decimate else out


def pyramid(x, wave, depth=3, decimate=False):
    w = pywt.Wavelet(wave)
    base = x
    bands = []
    for scale in range(depth):
        step = 1 if decimate else 2**scale
        detail = convolve(base, w.dec_hi, step, decimate)
        base = convolve(base, w.dec_lo, step, decimate)
        bands.append(detail)
    return bands + [base]


def packet(x, wave='db2'):
    w = pywt.Wavelet(wave)
    nodes = [x]
    for _ in range(3):
        nodes = [convolve(v, filt, decimate=True) for v in nodes for filt in (w.dec_lo, w.dec_hi)]
    return nodes


def cwt(x, name):
    """Finite, zero-mean continuous wavelet filters. Each sample has full support in the past."""
    wave = pywt.ContinuousWavelet(name)
    psi, grid = wave.wavefun(level=11)
    result = []
    for scale in (2, 4, 8, 12):
        t = np.arange(-3*scale, 3*scale+1, dtype=float)/scale
        weight = np.interp(t, grid, psi).conj()
        weight -= weight.mean()
        result.append(convolve(x, weight/np.linalg.norm(weight)))
    return result


def summarize(bands, signed=True, phase=False):
    features = []
    for c in bands:
        power = np.abs(c)
        magnitude = rms(power)
        last = c[:, -max(2, c.shape[1]//5):]
        recent = rms(np.abs(last))
        features.extend([np.log1p(magnitude), np.log((.01+recent)/(.01+magnitude)),
                         np.log1p(quant(power, .90))])
        if signed:
            features.extend([avg(c.real)/(.01+magnitude), avg(last.real)/(.01+magnitude),
                             c[:, -1].real/(.01+magnitude)])
        if phase:
            features.extend([avg(last.imag)/(.01+magnitude), c[:, -1].imag/(.01+magnitude)])
    return np.column_stack(features)


def discrete(x, breaks):
    return np.where(np.isfinite(x), np.digitize(x, breaks), -1).astype('int16')


def normalize(x):
    scale = rms(x)
    return x/(.01+scale[:, None])


def activity(x):
    return np.log1p(rms(x))


def context(raw):
    r, p = raw.r, raw.previous
    z = normalize(r)
    def drift(x):
        return avg(x)*np.sqrt(np.isfinite(x).sum(1))/(.01+rms(x))
    return np.column_stack([
        drift(r[:, -12:]), drift(r[:, -48:]), drift(r), drift(p), activity(r[:, -12:]),
        activity(r), activity(p), np.log1p(avg(raw.spread)), avg(np.sign(z)),
        avg(np.abs(z[:, -12:])), np.sign(z[:, -1]), drift(raw.rolls[:, -8:])
    ])


def duration_code(symbols):
    """Binary state and number of consecutive observations, censored at three."""
    run = np.zeros(len(symbols), int)
    code = np.full_like(symbols, -1)
    for j in range(symbols.shape[1]):
        v = symbols[:, j]
        repeat = v == symbols[:, j-1] if j else np.zeros(len(v), bool)
        run = np.where(v < 0, 0, np.where(repeat, np.minimum(run+1, 3), 1))
        code[:, j] = np.where(v < 0, -1, 3*v+run-1)
    return code



def design(raw):
    r, spread, prior = raw.r, raw.spread, raw.previous
    z = normalize(r)
    haar = pyramid(r, 'haar', 4)
    d2 = pyramid(r, 'db2', 3)
    s4 = pyramid(r, 'sym4', 3)
    spread_bands = pyramid(np.log1p(spread), 'db2', 3)
    soft = []
    for c in d2[:-1]:
        sigma = quant(np.abs(c))/.67449
        limit = sigma*np.sqrt(2*np.log(c.shape[1]))
        soft.append(np.sign(c)*np.maximum(0., np.abs(c)-limit[:, None]))
    coherence = []
    for a, b in zip(d2, spread_bands, strict=True):
        aa, bb = normalize(a), normalize(b)
        coherence.extend([avg(aa*bb), avg(np.abs(aa*bb)), avg(aa[:, 1:]*bb[:, :-1]),
                          avg(aa[:, :-1]*bb[:, 1:]), avg((aa*bb)[:, -12:])])
    complex_wave = cwt(r, 'cmor1.5-1.0')
    waves = {
        'W01': summarize(pyramid(r, 'haar', 4, True)),
        'W02': summarize(pyramid(prior, 'haar', 3)),
        'W03': summarize(pyramid(r, 'db2', 4, True)),
        'W04': summarize(pyramid(r, 'db4', 3)),
        'W05': summarize(s4),
        'W06': summarize(pyramid(r, 'coif1', 4)),
        'W07': summarize(pyramid(r, 'bior2.2', 3)),
        'W08': summarize(packet(r), signed=False),
        'W09': summarize(cwt(r, 'mexh')),
        'W10': summarize(complex_wave, phase=True),
        'W11': summarize(cwt(r, 'gaus1')),
        'W12': summarize(pyramid(np.log1p(np.abs(r)), 'haar', 4)),
        'W13': summarize(spread_bands),
        'W14': summarize(soft+[d2[-1]]),
        'W15': np.column_stack(coherence),
        'W16': summarize(pyramid(raw.rolls, 'db2', 3))
    }
    sign = discrete(r, [0.])
    volatility = discrete(np.abs(z), [.45, 1.25])
    # Spread is measured in basis points relative to midquote.
    change = discrete(np.diff(np.log1p(spread), axis=1), [-.008, .008])
    a, b = haar[0][:, -121:], haar[2][:, -121:]
    phase = np.angle(complex_wave[1])
    phase[~np.isfinite(complex_wave[1])] = np.nan
    agreement = np.where(np.isfinite(a+b), 2*(a >= 0).astype(int)+(b >= 0), -1)
    symbols = {
        'sign': sign,
        'ternary': discrete(z, [-.50, .50]),
        'size': discrete(z, [-1.40, -.35, .35, 1.40]),
        'vol': volatility, 'spread': change, 'age': duration_code(sign),
        'haar': discrete(normalize(haar[1]), [-.50, .50]),
        'db2': discrete(normalize(d2[1]), [-1., 0., 1.]),
        'phase': discrete(phase, [-np.pi/2, 0., np.pi/2]), 'cross': agreement
    }
    return Design(raw.index, context(raw), symbols, waves, raw.quality)

