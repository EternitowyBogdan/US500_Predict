"""Paired forecast comparison on a session calendar with missing observations preserved."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import stdtr
from scipy.stats import chi2
from us500.core import require, SEED
from scripts.vol_pool import qlike
from scripts.vol_spec import LEVEL, SIGN, LEVEL_REFS, SIGN_REFS, PARAMS


def stationary_weights(mask, mean_block, draws=5000, seed=SEED):
    """Politis–Romano circular stationary bootstrap, resampling scheduled sessions first."""
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    require(n >= 5 and mask.sum() >= 5 and 1 <= mean_block < n and draws >= 50, 'BOOT_SUPPORT')
    rng = np.random.default_rng(seed)
    v = rng.integers(0, n, size=draws)
    w = np.zeros((draws, n), dtype=np.int16)
    row = np.arange(draws)
    for i in range(n):
        if i:
            fresh = rng.random(draws) < 1./mean_block
            v = np.where(fresh, rng.integers(0, n, size=draws), (v+1) % n)
        np.add.at(w, (row, v), 1)
    w = w[:, mask].astype(float)
    ok = w.sum(1) > 0
    return w[ok]/w[ok].sum(1, keepdims=True)


def hac(a, b, lag):
    """Bartlett HAC covariance of calendar sums across matched columns."""
    out = (a*b).sum(0)
    for i in range(1, lag+1):
        out += (1.-i/(lag+1.))*((a[i:]*b[:-i]).sum(0)+(a[:-i]*b[i:]).sum(0))
    return out


def dm_gw(gaps, state, mask, h, lag):
    """Positive gap is improvement. DM is one-sided, GW uses two predetermined instruments."""
    require(gaps.shape[0] == mask.sum() == len(state), 'PAIRED_TIMES')
    n = len(gaps)
    moments = [gaps, gaps*state[:, None]]
    centered = []
    for z in moments:
        m = np.zeros((len(mask), gaps.shape[1]))
        m[mask] = z-z.mean(0)
        centered.append(m)
    a, b = centered
    v, w, c = hac(a, a, lag), hac(b, b, lag), hac(a, b, lag)
    se = np.sqrt(np.maximum(0., v))/n
    active = se > 1.e-11
    dm = np.divide(gaps.mean(0), se, out=np.zeros_like(se), where=active)
    dm *= np.sqrt(max(.0, (n+1-2*h+h*(h-1)/n)/n))
    p = np.where(active, stdtr(n-1, -dm), 1.)
    det = v*w-c*c
    d1, d2 = moments[0].sum(0), moments[1].sum(0)
    valid = active & (det > np.maximum(1.e-20, v*w*1.e-10))
    gw = np.divide(w*d1*d1-2*c*d1*d2+v*d2*d2, det, out=np.zeros_like(det), where=valid)
    return dm, p, gw, np.where(valid, chi2.sf(gw, df=2), 1.)


def reality(gap, draws):
    """White maximum and Hansen SPA with consistent recentering and bootstrap standard errors."""
    center = draws-gap[None, :]
    sd = draws.std(0, ddof=1)
    valid = sd > 1.e-11
    if not valid.any():
        return dict(rc_p=1., spa_p=1., effective=0)
    observed = max(0., float(gap[valid].max()))
    raw = np.maximum(0., center[:, valid].max(1))
    ratio = gap[valid]/sd[valid]
    return raw, center[:, valid], sd[valid], ratio, observed


def spa(gap, draws, n):
    result = reality(gap, draws)
    if isinstance(result, dict):
        return result
    raw, errors, scale, ratios, observed = result
    trim = -np.sqrt(2*np.log(np.log(max(4, n))))
    nulls = np.where(ratios < trim, ratios, 0.)
    samples = np.maximum(0., (errors/scale+nulls).max(1))
    return dict(rc_p=(1+np.sum(raw >= observed))/(len(raw)+1),
                spa_p=(1+np.sum(samples >= max(0., ratios.max())))/(len(samples)+1),
                effective=len(ratios))


def confidence_set(means, draws, alpha=.05):
    """MCS, Tmax statistic on loss relative to current set. Eliminate one worst model per step."""
    remaining = list(range(len(means)))
    pvals = np.ones(len(means))
    old = 0.
    while len(remaining) > 1:
        actual = means[remaining]
        actual = actual-actual.mean()
        trial = draws[:, remaining]
        trial = trial-trial.mean(1, keepdims=True)
        s = trial.std(0, ddof=1)
        if not (s > 1.e-11).any():
            break
        s = np.maximum(s, 1.e-11)
        stat = actual/s
        null = ((trial-actual)/s).max(1)
        p = (1+np.sum(null >= stat.max()))/(len(null)+1.)
        old = max(old, p)
        if old >= alpha:
            break
        worst = int(np.argmax(stat))
        pvals[remaining.pop(worst)] = old
    mask = np.zeros(len(means), dtype=bool)
    mask[remaining] = True
    return mask, pvals


def low_high(samples):
    return np.quantile(samples, [.025, .975], axis=0)


def multiple(p):
    """Holm FWER and Benjamini–Yekutieli FDR for a fixed family, including non-testable rows."""
    p = np.asarray(p, dtype=float)
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), 'P_VALUES')
    order = np.argsort(p, kind='stable')
    rank = np.arange(1, len(p)+1)
    stepp = np.maximum.accumulate((len(p)+1-rank)*p[order])
    by = np.minimum.accumulate((p[order]*(1./rank).sum()*len(p)/rank)[::-1])[::-1]
    return np.minimum(1., stepp[np.argsort(order)]), np.minimum(1., by[np.argsort(order)])


def compare(values, ids, controls, state, mask, h, name, key, w, blocks, independent, selected):
    """Use exactly the same origin set for every member, including baselines."""
    n = int(mask.sum())
    means = values.mean(0)
    estimates = w@values
    interval = low_high(estimates)
    supported = bool(independent >= 20 and n >= 10*blocks)
    keep, removal = confidence_set(means, estimates) if supported else (np.zeros(len(ids), bool),
                                                                        np.ones(len(ids)))
    summary = pd.DataFrame(dict(id=ids, horizon=key, metric=name, selected=np.asarray(ids) == selected,
        n=n, disjoint=independent, block=blocks, infer=supported, value=means, lo=interval[0], hi=interval[1],
        mcs=keep, p_elimination=removal))
    tests = []
    detail = []
    all_p = []
    for reference in controls:
        j = ids.index(reference)
        differences = values[:, j, None]-values
        gap = differences.mean(0)
        draws = estimates[:, j, None]-estimates
        lo, hi = low_high(draws)
        dm, p, gw, conditional = dm_gw(differences, state, mask, h, blocks-1)
        if not supported:
            dm, p, gw, conditional = (np.full(len(ids), np.nan) for _ in range(4))
        all_p.append(p)
        comparisons = pd.DataFrame(dict(id=ids, horizon=key, metric=name, reference=reference,
                    n=n, gain=gap, gain_lo=lo, gain_hi=hi, dm=dm, p_dm=p, gw=gw, p_gw=conditional,
                    block=blocks, infer=supported))
        detail.append(comparisons)
        global_test = spa(gap, draws, n) if supported else dict(rc_p=np.nan, spa_p=np.nan, effective=0)
        tests.append(dict(horizon=key, metric=name, reference=reference, n=n, block=blocks,
                          infer=supported, members=len(ids), mcs_size=int(keep.sum()), **global_test))
    summary['p_worst'] = np.max(np.array(all_p), axis=0)
    return summary, pd.concat(detail, ignore_index=True), pd.DataFrame(tests)


def experiment(y, data, key, h, choices, independent):
    mask = y.eligible.to_numpy()
    a = y.target.to_numpy()[mask]
    f = data['level'][LEVEL].to_numpy()[mask]
    p = data['prob'][SIGN].to_numpy()[mask]
    truth = y.actual.to_numpy()[mask]
    correct = ((p >= .5) == truth[:, None]).astype(float)
    state = np.clip(np.log(y.previous.to_numpy()[mask]/f[:, LEVEL.index('HAR')]), -3., 3.)
    block = max(10, h*2)
    w = stationary_weights(mask, block, draws=PARAMS['bootstrap'])
    out = []
    for losses, ids, refs, metric, winner in [(qlike(a[:, None], f), LEVEL, LEVEL_REFS, 'qlike', choices['level']),
                  (1.-correct, SIGN, SIGN_REFS, 'error', choices['direction'])]:
        out.append(compare(losses, ids, refs, state, mask, h, metric, key, w, block, independent, winner))
    return [pd.concat(parts, ignore_index=True) for parts in zip(*out, strict=True)]


def decisions(combined, details):
    s = combined.copy()
    p = s.p_worst.fillna(1.).to_numpy()
    s['holm'], s['fdr_by'] = multiple(p)
    evidence = details.groupby(['id', 'metric', 'horizon']).gain_lo.min().rename('min_ci').reset_index()
    s = s.merge(evidence, on=['id', 'metric', 'horizon'], validate='one_to_one')
    s['advantage'] = s.infer & (s.holm < .05) & (s.min_ci > 0.)
    s.loc[~s.infer, ['holm', 'fdr_by', 'p_elimination']] = np.nan
    return s
