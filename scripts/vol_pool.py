"""Training-only forecast combinations, empirical calibration and prediction intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import softmax, expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scripts.vol_spec import (BASES, CLASSES, LEVEL, RAW_LEVEL, RAW_SIGN, SIGN, PARAMS)
from us500.core import require, SEED


def qlike(y, forecast):
    ratio = y/forecast
    return ratio-np.log(ratio)-1


def simplex(x):
    """Euclidean projection onto nonnegative weights of unit sum."""
    u = -np.sort(-x)
    v = (np.cumsum(u)-1)/np.arange(1, len(u)+1)
    return np.maximum(x-v[np.flatnonzero(u > v)[-1]], 0.)


def weights(x, y, state):
    err = qlike(y[:, None], x)
    losses = np.minimum(8., err)
    m = x.shape[1]
    uniform = np.full(m, 1./m)
    inv = 1./(.005+err.mean(0))
    scale = np.maximum(.01, np.median(x, axis=1))
    # Regularized convex fit on out-of-fold predictions. No test feedback.
    raw = nnls(np.vstack([x/scale[:, None], 2.*np.eye(m)]),
               np.r_[y/scale, 2.*uniform], maxiter=500)[0]
    stack = raw/raw.sum() if raw.sum() else uniform
    z = uniform.copy()
    for i, (row, value) in enumerate(zip(x, y, strict=True)):
        forecast = row@z
        delta = (1.-value/forecast)*(row/forecast)
        z = simplex(z-.02*np.clip(delta, -5., 5.)/np.sqrt(1.+i/15.))
    discounted = .985**np.arange(len(y)-1, -1, -1)
    params = dict(INV=inv/inv.sum(), STACK=stack, HEDGE=softmax(-.25*losses.sum(0)),
                  DMA=softmax(-.45*(discounted@losses)), OGRAD=z)
    median = float(np.median(state))
    for j in (0, 1):
        mask = (state >= median) == j
        params['state'+str(j)] = softmax(-.3*losses[mask].sum(0))
    return params, median


def level_pool(train, query, y):
    x = train[list(BASES)].to_numpy()
    state = np.log(train.PERSIST/train.HAR).to_numpy()
    coefs, split = weights(x, y, state)
    def apply(data):
        z = data[list(BASES)].to_numpy()
        st = np.log(data.PERSIST/data.HAR).to_numpy()
        low, high = z@coefs['state0'], z@coefs['state1']
        a = expit(3.*(st-split))
        v = data.assign(AVG=z.mean(1), MED=np.median(z, axis=1), TRIM=np.sort(z, axis=1)[:, 2:-2].mean(1),
                        GATE=np.where(st >= split, high, low), MIX=a*high+(1.-a)*low)
        for k, w in coefs.items():
            if not k.startswith('state'):
                v[k] = z@w
        return v[LEVEL]
    return apply(train), apply(query), dict(weights=coefs, split=split)


def probability_pool(train, query, truth, x, z):
    a = train[list(CLASSES)].to_numpy()
    b = query[list(CLASSES)].to_numpy()
    def fit(u, v):
        reg = LogisticRegression(C=.25, solver='lbfgs', max_iter=5000, random_state=SEED)
        reg.fit(logit(np.clip(u, .02, .98)), truth)
        return reg.predict_proba(logit(np.clip(v, .02, .98)))[:, 1]
    mean = b.mean(1)
    cal = IsotonicRegression(y_min=.01, y_max=.99, out_of_bounds='clip')
    calibrated = cal.fit(a.mean(1), truth).predict(mean)
    state = np.log(x.PERSIST/x.HAR).to_numpy()
    test = np.log(z.PERSIST/z.HAR).to_numpy()
    high = state >= np.median(state)
    err = (truth[:, None]-a)**2
    w = np.stack([softmax(-.7*err[high == j].sum(0)) for j in (0, 1)])
    gate = (b*w[(test >= np.median(state)).astype(int)]).sum(1)
    return query.assign(P_AVG=mean, P_STACK=fit(a, b), PLATT=fit(a.mean(1)[:, None], mean[:, None]),
                        ISO=calibrated, P_GATE=gate)


def combine(hist, cls, train_targets, query, signs):
    """Inputs contain mature training outcomes only. Deliver even when the future outcome is unknown."""
    require(hist.index.equals(cls.index) and hist.index.equals(train_targets.index) and
            query.index.equals(signs.index) and train_targets.index.max().year <= 2024 and
            train_targets.end.max() < query.index[0].tz_localize('America/New_York').tz_convert('UTC') and
            train_targets.eligible.all() and len(hist) >= 30, 'POOL_CLOCK')
    require(list(hist) == list(query) == RAW_LEVEL and list(cls) == list(signs) == RAW_SIGN,
            'POOL_ROSTER')
    valid = query.PERSIST.notna()
    y = train_targets.target.to_numpy()
    for f in (hist, cls, query[valid], signs[valid]):
        require(np.isfinite(f).all().all(), 'POOL_INPUT')
    l, f, info = level_pool(hist, query[valid], y)
    raw = probability_pool(cls, signs[valid], train_targets.actual.to_numpy(int), hist, query[valid])
    cal = np.log(y[:, None])-np.log(l.to_numpy())
    bound = np.log((f.PERSIST.to_numpy()[:, None]/f.to_numpy()))
    # Finite-sample smoothed empirical residual distribution, frozen before the query.
    probability = np.empty_like(bound)
    for j, residual in enumerate(cal.T):
        above = len(y)-np.searchsorted(np.sort(residual), bound[:, j], side='right')
        probability[:, j] = (1.+above)/(len(y)+2.)
    p = pd.concat([pd.DataFrame(probability, index=f.index, columns=f.columns), raw], axis=1)[SIGN]
    require(((p >= 0.) & (p <= 1.)).all().all(), 'PROBABILITY_BOUNDS')
    logq = np.quantile(cal, [.05, .50, .95], axis=0)
    out = {'level': f, 'prob': p}
    for t, q in zip(('q05', 'q50', 'q95'), logq, strict=True):
        # Quantile expressed in log realized volatility, not log variance.
        out[t] = .5*(np.log(f)+q[None, :])
    for key in out:
        out[key] = out[key].reindex(query.index)
    info.update(calibration_n=len(y), calibration_end=train_targets.end.max(), log_quantiles=logq)
    return out, info


def conformal(calibration, observations, forecast, alpha=.10):
    """Separate fixed proper training and later calibration. No coverage guarantee for dependent data."""
    require(len(calibration) == len(observations) and len(observations) >= 25, 'CALIBRATION_ROWS')
    r = np.abs(.5*np.log(observations/calibration))
    def cutoff(errors, a):
        k = min(len(errors), int(np.ceil((len(errors)+1)*(1.-a))))
        return np.partition(errors, k-1)[k-1]
    s = cutoff(r, alpha)
    adapted = alpha
    for j in range(20, len(r)):
        missed = float(r[j] > cutoff(r[:j], adapted))
        adapted = np.clip(adapted+.015*(alpha-missed), .02, .25)
    u = cutoff(r, adapted)
    c = .5*np.log(forecast)
    return dict(lower=c-s, upper=c+s, adaptive_lower=c-u, adaptive_upper=c+u), dict(
        target=1.-alpha, q=s, gamma=.015, final_alpha=adapted, q_adaptive=u, n=len(r))
