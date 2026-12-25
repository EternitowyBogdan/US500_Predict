"""Conditional variance filters. Estimation uses only the supplied training prefix."""
from __future__ import annotations

import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit
from arch.univariate import (APARCH, ARCH, EGARCH, FIGARCH, GARCH, HARCH, MIDASHyperbolic,
                             GeneralizedError, Normal, SkewStudent, StudentsT, ZeroMean)
from us500.core import require, SEED

ARCH_FAMILY = {
    'ARCH5': (lambda: ARCH(5), Normal), 'G11': (GARCH, Normal),
    'G22': (lambda: GARCH(2, 0, 2), Normal),
    'GJR': (lambda: GARCH(1, 1, 1), Normal),
    'EGARCH': (lambda: EGARCH(1, 1, 1), Normal),
    'ZARCH': (lambda: GARCH(1, 1, 1, power=1.), Normal),
    'APARCH': (APARCH, Normal),
    'FIGARCH': (lambda: FIGARCH(truncation=100), Normal),
    'GT': (GARCH, StudentsT), 'GSKEW': (GARCH, SkewStudent), 'GGED': (GARCH, GeneralizedError),
    'GJRT': (lambda: GARCH(1, 1, 1), StudentsT),
    'HARCH': (lambda: HARCH([1, 5, 22]), Normal),
    'MIDAD': (lambda: MIDASHyperbolic(m=22, asym=True), Normal)
}
CONDITIONAL = [*ARCH_FAMILY, 'IGARCH', 'GAS', 'NAGARCH', 'HEAVY', 'REALG', 'GMIDAS', 'YMIDAS', 'RFSV', 'SV']


def fit_arch(r, cut, start, end, horizon, key):
    """Compress only missing observations, never form returns across closed sessions."""
    require(0 < cut <= start < end <= len(r) and horizon >= 1, 'ARCH_CUTOFF')
    seen = np.isfinite(r[:end])
    counts = np.r_[0, seen.cumsum()]
    n = counts[cut]
    require(n > 80, 'ARCH_HISTORY')
    s = r[:end][seen]
    scale = np.std(s[:n])
    require(np.isfinite(scale) and scale > 1.e-7, 'ARCH_SCALE')
    eps = np.ascontiguousarray(s/scale)
    vol_cls, dist_cls = ARCH_FAMILY[key]
    vol = vol_cls()
    model = ZeroMean(eps[:n], volatility=vol, distribution=dist_cls(seed=int(SEED)), rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        res = model.fit(disp='off', show_warning=False, tol=1.e-7, options={'maxiter': 700})
        if res.convergence_flag != 0:
            res = model.fit(disp='off', show_warning=False, tol=1.e-5, options={'maxiter': 1500, 'eps': 1.e-6})
    require(res.convergence_flag == 0 and np.isfinite(res.params).all(), 'ARCH_OPTIMIZATION_'+key)
    # Backcast and variance constraints are fixed from the training residuals.
    par = res.params.to_numpy()[:vol.num_params]
    bc = vol.backcast(eps[:n])
    bounds = np.tile([1.e-10, 1.e8], (len(eps), 1))
    # arch 8 slices the squared residuals but not the MIDAS sign array when start > 0.
    first = 0 if key == 'MIDAD' else counts[start]-1
    stochastic = horizon > 1 and key in ('EGARCH', 'ZARCH', 'APARCH')
    # Identical antithetic innovations at each origin eliminate changes due to query length.
    def gaussian(shape):
        z = np.random.default_rng(SEED).standard_normal((shape[0]//2, shape[1]))
        return np.vstack([z, -z])
    fc = vol.forecast(par, eps, bc, bounds, start=first, horizon=horizon,
                      method='simulation' if stochastic else 'analytic', simulations=384, rng=gaussian)
    raw = fc.forecasts[counts[start:end]-1-first]*scale**2
    require(raw.shape == (end-start, horizon) and np.isfinite(raw).all() and (raw > 0.).all(),
            'ARCH_FORECAST_'+key)
    return raw.mean(1), dict(n=int(n), ll=float(res.loglikelihood), coefficients=res.params.to_dict(),
                             stochastic=stochastic, scale=float(scale))


def recursion(shock, intercept, beta, initial):
    # y[0] is the prior at the first observation. y[j] uses innovations through j-1.
    v = lfilter([1.], [1., -beta], intercept+shock, zi=[beta*initial])[0]
    return np.r_[initial, v[:-1]]


def opt(fn, init, bounds):
    result = minimize(fn, np.asarray(init), bounds=bounds, method='L-BFGS-B',
                      options=dict(ftol=5.e-10, maxiter=300))
    if not result.success:
        result = minimize(fn, result.x, bounds=bounds, method='Powell',
                          options=dict(xtol=1.e-5, ftol=1.e-7, maxiter=500))
    require(result.success and np.isfinite(result.fun), 'VOL_OPTIMIZATION')
    return result.x


def loss(v, y):
    valid = np.isfinite(y)
    z = np.maximum(1.e-10, v[valid])
    return np.mean(np.log(z)+y[valid]/z)


def heavy(r, m, cut, horizon):
    """HEAVY-R and HEAVY-M, linear bivariate forecasts from lagged realized measures."""
    mu = np.nanmean(m[:cut])
    rvar = np.nanmean(r[:cut]**2)
    require(min(mu, rvar) > 0., 'HEAVY_SCALE')
    def parameter(x):
        b = .995*expit(x[2])
        return np.exp(x[0]), (.995-b)*expit(x[1]), b
    def forecast(x, v):
        w, a, b = parameter(x)
        return recursion(a*np.where(np.isfinite(v), v, 1.), w, b, 1.)
    def estimate(y):
        return opt(lambda x: loss(forecast(x, m[:cut]/mu), y[:cut]), [-3., .5, 1.],
                   [(-9., .5), (-7., 7.), (-7., 7.)])
    x, z = estimate(r*r/rvar), estimate(m/mu)
    w, a, b = parameter(x)
    w2, a2, b2 = parameter(z)
    h, state = forecast(x, m/mu), forecast(z, m/mu)
    series = []
    for _ in range(horizon):
        series.append(h)
        h, state = w+a*state+b*h, w2+(a2+b2)*state
    return np.mean(series, axis=0)*rvar, [w, a, b, w2, a2, b2]


def realized_garch(r, m, cut, horizon):
    """Log-linear Realized GARCH: Gaussian return and leverage-dependent measurement."""
    v0 = float(np.nanmean(np.log(m[:cut])))
    obs = np.log(m)
    filled = np.where(np.isfinite(obs), obs, v0)
    def latent(x, v):
        omega, beta, gamma = x
        return recursion(gamma*v, omega, beta, v0)
    def evaluate(x, detail=False):
        z = latent(x, filled[:cut])
        ok = np.isfinite(r[:cut]) & np.isfinite(obs[:cut])
        h = np.clip(z[ok], -20., 15.)
        eps = r[:cut][ok]*np.exp(-.5*h)
        A = np.column_stack([np.ones(len(h)), h, eps, eps**2-1.])
        c = np.linalg.lstsq(A, obs[:cut][ok], rcond=1.e-10)[0]
        u = obs[:cut][ok]-A@c
        penalty = 500.*max(0., abs(x[1]+x[2]*c[1])-.997)**2
        if detail:
            return c, np.log(np.mean(np.exp(np.clip(u, -15., 15.))))
        return np.mean(h+eps**2)+np.log(np.mean(u**2)+1.e-8)+penalty
    par = opt(evaluate, [0., .62, .25], [(-3., 3.), (.01, .98), (.001, .80)])
    c, correction = evaluate(par, True)
    omega, beta, gamma = par
    z = latent(par, filled)
    series = []
    for _ in range(horizon):
        x = c[0]+c[1]*z
        series.append(np.exp(np.clip(x+correction, -15., 10.)))
        z = omega+beta*z+gamma*x
    return np.mean(series, axis=0), [*par, *c, correction]


def asymmetric(r, cut, horizon, key):
    """Variance-targeted NAGARCH, integrated GARCH, or Student-score log variance."""
    from math import exp, isfinite, sqrt
    base = np.nanmean(r[:cut]**2)
    s = r/np.sqrt(base)
    def values(x, length):
        if key == 'IGARCH':
            return recursion(x[0]*np.where(np.isfinite(s[:length]), s[:length]**2, 1.),
                             x[1], 1.-x[0], 1.)
        out = np.empty(length)
        if key == 'NAGARCH':
            a, level, g = x
            b = level-a*(1.+g*g)
            if b <= 0.:
                return None
            v = 1.
            for j, t in enumerate(s[:length]):
                out[j] = v
                v = 1-level+(b*v+a*(t-g*sqrt(v))**2 if isfinite(t) else level*v)
        else:
            a, b, mu = x
            f = mu
            for j, t in enumerate(s[:length]):
                out[j] = exp(f)
                # Scaled log-variance score of a standardized Student with 8 degrees of freedom.
                score = 9.*t*t/(6.*out[j]+t*t)-1. if isfinite(t) else 0.
                f = min(12., max(-16., mu+b*(f-mu)+a*score))
        return out
    def objective(x):
        z = values(x, cut)
        if z is None:
            return 1000.
        if key == 'GAS':
            return np.nanmean(np.log(z)+9.*np.log1p(s[:cut]**2/(6.*z)))
        return loss(z, s[:cut]**2)
    if key == 'IGARCH':
        p = opt(objective, [.06, .001], [(.001, .5), (0., .2)])
    elif key == 'NAGARCH':
        p = opt(objective, [.08, .96, .4], [(.001, .4), (.3, .999), (-1.6, 1.6)])
    else:
        p = opt(objective, [.07, .95, -.25], [(.001, .7), (.1, .999), (-4., 1.)])
    v = values(p, len(s))
    series = []
    for _ in range(horizon):
        series.append(v)
        if key == 'IGARCH':
            v = v+p[1]
        elif key == 'NAGARCH':
            v = (1-p[1])+p[1]*v
        else:
            v = np.exp(p[2]+p[1]*(np.log(v)-p[2]))
    return np.mean(series, axis=0)*base, list(p)


def midas(r, predictor, cut, horizon):
    """Multiplicative monthly beta-MIDAS and unit-mean GARCH. Keep slow factor fixed across H."""
    import pandas as pd
    base = np.nanmean(r[:cut]**2)
    s = r*r/base
    slow = pd.Series(predictor).rolling(22, min_periods=12).mean().to_numpy()
    idx = np.arange(len(s))[:, None]-np.arange(6)[None, :]*22
    a = np.where(idx >= 0, slow[np.maximum(idx, 0)], np.nan)
    t = (a-np.nanmean(a[:cut]))/max(.01, np.nanstd(a[:cut]))
    z = np.where(np.isfinite(t), t, 0.)
    def components(x, length):
        mu, theta, k, persistence, mix = x
        w = (1.-np.arange(1, 7)/7.)**(k-1)
        tau = np.exp(np.clip(mu+theta*(z[:length]@(w/w.sum())), -6., 6.))
        e = np.where(np.isfinite(s[:length]), s[:length]/tau, 1.)
        g = recursion(mix*persistence*e, 1-persistence, persistence*(1-mix), 1.)
        return tau, g
    def objective(x):
        tau, g = components(x, cut)
        return loss(tau*g, s[:cut])
    p = opt(objective, [-.1, .1, 2., .9, .1],
            [(-4., 2.), (-2., 2.), (1., 12.), (.1, .999), (.005, .65)])
    tau, g = components(p, len(s))
    return base*tau*(1+(g-1)*np.mean(p[3]**np.arange(horizon))), list(p)


def rough(m, cut, horizon):
    """Truncated discrete rough fractional predictor on log RV. H comes from the training variogram."""
    z = np.log(m)
    steps = [1, 2, 4, 8, 12, 16]
    scale = np.array([np.nanmean((z[j:cut]-z[:cut-j])**2) for j in steps])
    slope = np.polyfit(np.log(steps), np.log(scale+1.e-10), 1)[0]
    h = np.clip(.5*slope, .025, .475)
    bags = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(64, np.nan), z], 64)[:-1, ::-1]
    obs = np.isfinite(bags).astype(float)
    tau = np.arange(64)+.5
    k = (tau[:, None]**(-h-.5))/(tau[:, None]+np.arange(1, horizon+1))
    mean = np.nanmean(z[:cut])
    exp_log = np.where(np.isfinite(bags), bags, 0.)@k
    den = obs@k
    values = np.divide(exp_log, den, out=np.full_like(den, mean), where=den > 0.)
    factors = [np.nanmean(m[j:cut]*np.exp(-values[:cut-j, j])) for j in range(horizon)]
    return (np.exp(values)*np.array(factors)[None, :]).mean(1), [h, *factors]


def sv(m, cut, horizon):
    """Latent Gaussian log-volatility with noisy log-RV observation and Kalman likelihood."""
    y = np.log(m)
    mean = np.nanmean(y[:cut])
    def states(x, n):
        rho, process, noise, level = x
        prior, variance = level, process/(1.-rho**2)
        vals = np.empty((n, 2))
        ll = 0.
        for j, v in enumerate(y[:n]):
            vals[j] = prior, variance
            if np.isfinite(v):
                u = v-prior
                s = variance+noise
                ll += np.log(s)+u*u/s
                prior += variance/s*u
                variance *= noise/s
            prior, variance = level+rho*(prior-level), rho*rho*variance+process
        return vals, ll/n
    p = opt(lambda x: states(x, cut)[1], [.9, .10, .25, mean],
            [(.02, .998), (.0001, 2.), (.001, 3.), (mean-2., mean+2.)])
    rho, process, noise, level = p
    (mu, var) = states(p, len(m))[0].T
    values = []
    for _ in range(horizon):
        values.append(np.exp(np.clip(mu+.5*(var+noise), -15., 10.)))
        mu, var = level+rho*(mu-level), rho*rho*var+process
    return np.mean(values, axis=0), list(p)


def filters(design, left, cut, start, end, horizon):
    """Filter current states without changing any fitted coefficient in the query window."""
    require(0 <= left < cut <= start < end <= len(design.r), 'FILTER_TIME')
    r = design.r[left:end]
    m = design.rv[left:end]
    x = design.x.iloc[left:end]
    n, t = cut-left, start-left
    data, receipts = {}, {}
    for key in CONDITIONAL:
        if key in ARCH_FAMILY:
            out, params = fit_arch(r, n, t, len(r), horizon, key)
            data[key], receipts[key] = out, params
            continue
        if key == 'HEAVY':
            vals, p = heavy(r, m, n, horizon)
        elif key == 'REALG':
            vals, p = realized_garch(r, m, n, horizon)
        elif key == 'RFSV':
            vals, p = rough(m, n, horizon)
        elif key == 'SV':
            vals, p = sv(m, n, horizon)
        elif key.endswith('MIDAS'):
            z = (np.log(x.har_day) if key == 'GMIDAS' else x.rates_slope).to_numpy()
            vals, p = midas(r, z, n, horizon)
        else:
            vals, p = asymmetric(r, n, horizon, key)
        data[key] = vals[t:]
        receipts[key] = dict(parameters=p)
    arr = np.column_stack(list(data.values()))
    require(np.isfinite(arr).all() and (arr > 0).all(), 'CONDITIONAL_VALUES')
    return data, receipts
