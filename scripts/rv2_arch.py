"""Restricted-likelihood GARCH filters. Rows are states *after* each observed return."""
from __future__ import annotations

import math
import numpy as np
from scipy.special import expit
from scipy.signal import lfilter
from scipy.stats import genhyperbolic
from us500.core import require
from scripts.rv2_contract import ARCH

EPS = 1.e-6
# Each tuple gives the only candidates. No search outside this support.
GRID = [
    (.05, .88, .22), (.09, .84, .40), (.13, .80, .62), (.18, .72, .40),
    (.06, .92, .35), (.10, .875, .54), (.16, .81, .25), (.25, .65, .68)
]


def frac(d, n, integrate=True):
    """Truncated coefficients of (1-L)^(-d) or (1-L)^d."""
    k = np.arange(1, n)
    return np.r_[1., np.cumprod((k-1+(d if integrate else -d))/k)]


def figarch_weights(d, beta, phi, n=80):
    """1-(1-phi L)(1-L)^d / (1-beta L), no contemporaneous coefficient."""
    coeff = frac(d, n+1, False)
    w = -lfilter([1., -phi], [1., -beta], coeff)[1:]
    require(np.min(w) >= -1.e-10 and w.sum() < 1., 'FRACTIONAL_VARIANCE')
    return w


def postfilter(x, h, cut, mean=None, density=None):
    """Compare by mean training NLL only, return the causal one-step states for every origin."""
    pre = np.vstack([np.ones((1, h.shape[1])), h[:-1]])
    pre = np.clip(pre[:cut], EPS, 1.e4)
    z = x[:cut, None]/np.sqrt(pre)
    if mean is not None:
        z = z-mean
    term = z*z*.5 if density is None else density(z)
    loss = np.mean(.5*np.log(pre)+term, axis=0)
    require(np.isfinite(loss).all(), 'FINITE_GARCH')
    j = int(loss.argmin())
    return np.log(np.clip(h[:, j], EPS, 1.e4)), dict(candidate=j, nll=float(loss[j]))


def integrated(x, a, b, d):
    vals = []
    for alpha, beta, power in zip(a, b, d, strict=True):
        # A stable fractional EGARCH kernel with a short-memory pole.
        kernel = lfilter([1.], [1., -.47], frac(power, 80))
        kernel = kernel/np.sqrt(np.dot(kernel, kernel))
        residual = np.zeros(80)
        outputs = np.empty(len(x))
        current = 0.
        for i, ret in enumerate(x):
            z = ret*math.exp(-.5*current)
            residual[1:] = residual[:-1]
            residual[0] = (abs(z)-math.sqrt(2/math.pi))-.24*z
            current = min(7., max(-7., -alpha+(alpha+.14)*float(kernel@residual)))
            outputs[i] = current
        vals.append(outputs)
    return np.exp(np.column_stack(vals))


def mixture_garch(x, a, b, d):
    # Gray-style collapse to a common conditional moment before propagation.
    stay0, stay1 = .91+.08*d, .75+.30*d
    prob = (1.-stay0)/(2.-stay0-stay1)
    summary = np.ones_like(a)
    out = np.empty((len(x), len(a), 2))
    for j, r in enumerate(x):
        low = (1.-a-b)*.42+summary*b+a*r*r
        high = (1.-a-b)*3.2+summary*(b-.16)+(a+.16)*r*r
        # The likelihood uses only moments predicted before this return.
        if j == 0:
            s0, s1 = np.full_like(a, .42), np.full_like(a, 3.2)
        logodds = np.log(prob/(1.-prob))+.5*(np.log(s0/s1)+r*r*(1./s0-1./s1))
        posterior = expit(logodds)
        prob = (1.-stay0)*(1.-posterior)+stay1*posterior
        summary = (1.-prob)*low+prob*high
        s0, s1 = low, high
        out[j, :, 0] = summary
        out[j, :, 1] = prob
    return out


def garch_bank(x, cut):
    x = np.asarray(x, dtype=float)
    require(80 <= cut <= len(x) and np.isfinite(x).all(), 'GARCH_TRAIN_N')
    scale = np.std(x[:cut])
    require(scale > EPS, 'GARCH_SCALE')
    x = x/scale
    a, b, d = np.array(GRID).T
    p = a+b
    v = x*x
    h = np.column_stack([lfilter([k], [1., -m], v-1.)+1. for k, m in zip(a, b, strict=True)])
    curves = {10: integrated(x, a, b, d), 19: h}
    fi = np.column_stack([lfilter(figarch_weights(power, .20, .12), [1.], v-1.)+1. for power in d])
    curves[11] = (1-d)*h+d*fi
    # Engle-Lee long component, nonlinear power, GARCH in mean, TVP and smooth transition.
    tv, cg, ng, gi, st, long = [np.ones_like(a) for _ in range(6)]
    aa = np.where(np.arange(len(a)) % 2, 1.4, 2.6)
    premium = np.linspace(-.15, .20, len(a))
    expectation = np.array([2**(u/2)*math.gamma((u+1)/2)/math.sqrt(math.pi) for u in aa])
    speed = .995
    paths = np.empty((len(x), len(a), 5))
    for j, r in enumerate(x):
        prev = cg
        old = long
        long = np.maximum(.01, 1.+speed*(old-1.)+.015*(r*r-prev))
        cg = np.maximum(.01, long+(p-.15)*(prev-old)+a*(r*r-prev))
        ng = (1.-p+a*abs(r)**aa/expectation+b*ng**(.5*aa))**(2./aa)
        gi = 1.-p+a*(r-premium*np.sqrt(gi))**2+b*gi
        shock = a*(.5+expit(2.*np.log(tv)))
        tv = 1.-p+shock*r*r+(p-shock)*tv
        shock = a*(.5+expit(-3.*r/np.sqrt(st)))
        st = 1.-p+shock*r*r+(p-shock)*st
        paths[j] = np.column_stack([cg, ng, gi, tv, st])
    for j, key in enumerate((12, 13, 15, 20, 75)):
        curves[key] = paths[:, :, j]
    ms = mixture_garch(x, a, b, d)
    curves[71] = ms[:, :, 0]
    # Lambda = 1, skew = 0. Scale each GH innovation law to variance one.
    shape = np.array([.6, 1., 1.5, 2., 2.8, 4., 7., 12.])
    unit = np.sqrt(genhyperbolic.var(1., shape, 0.))
    def nll(z):
        return -genhyperbolic.logpdf(z*unit, 1., shape, 0.)-np.log(unit)
    out, fit = {}, {}
    for key in ARCH:
        path, meta = postfilter(x, curves[key], cut, premium if key == 15 else None,
                                 nll if key == 19 else None)
        out[key] = path[:, None] if key != 71 else np.column_stack([path, ms[:, meta['candidate'], 1]])
        fit[str(key)] = meta
    return out, dict(scale=scale, models=fit)

