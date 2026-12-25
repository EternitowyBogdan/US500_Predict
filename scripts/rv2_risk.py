"""Training-calibrated changes, jump intensities, peaks and maxima. No event uses the current target."""
import math
import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.signal import lfilter
from scipy.stats import genextreme, genpareto
from us500.core import require
from scripts.rv2_contract import RISK


def breaks(z, min_length=40, max_breaks=3):
    """Minimum squared error for each allowed number of mean shifts. Penalty for means and dates."""
    n = len(z)
    cs = np.r_[0., z.cumsum()]
    sq = np.r_[0., (z*z).cumsum()]
    m = min(max_breaks+1, n//min_length)
    require(m > 0, 'BP_LENGTH')
    dp = np.full((m+1, n+1), np.inf)
    pos = np.full(dp.shape, -1, dtype=int)
    dp[0, 0] = 0.
    for i in range(1, m+1):
        for end in range(min_length*i, n+1):
            js = np.arange((i-1)*min_length, end-min_length+1) if i > 1 else np.array([0])
            val = dp[i-1, js]+sq[end]-sq[js]-(cs[end]-cs[js])**2/(end-js)
            k = int(val.argmin())
            dp[i, end], pos[i, end] = val[k], js[k]
    bic = n*np.log(np.maximum(1.e-10, dp[1:, n]/n))+(2*np.arange(1, m+1)-1)*np.log(n)
    groups = int(np.argmin(bic))+1
    idx = [n]
    for g in range(groups, 0, -1):
        idx.append(int(pos[g, idx[-1]]))
    return list(reversed(idx))


def bayes_change(z):
    """Run-length posterior with a normal prior for each segment mean and a forced restart after 100."""
    n = 100
    hazard = .025
    p = np.zeros(n)
    p[0] = 1.
    mean = np.zeros(n)
    var = np.ones(n)
    out = []
    for j, v in enumerate(z):
        prior = (1.-hazard)*p
        total = var+.55
        loglik = -.5*(np.log(total)+(v-mean)**2/total)
        probs = prior*np.exp(loglik)
        # Censored mass is assigned to a fresh segment with a fresh prior.
        shift = (hazard+prior[-1])*math.exp(-.5*v*v/1.55)/math.sqrt(1.55)
        new = np.r_[shift, probs[:-1]]
        post = (mean*.55+v*var)/total
        mean = np.r_[v/1.55, post[:-1]]
        var = np.r_[.55/1.55, (.55*var/total)[:-1]]
        if j == 0:
            new[1:] = 0.
        p = new/new.sum()
        out.append([p[0], p@np.arange(1, n+1), p@mean])
    return np.asarray(out)


def cumulative(z):
    positive = negative = 0.
    duration = 0
    out = []
    for x in z:
        positive = max(0., positive+x-.5)
        negative = min(0., negative+x+.5)
        duration += 1
        above = int(positive > 4.)
        below = int(negative < -4.)
        out.append([positive, negative, min(80, duration), above-below])
        if above or below:
            positive = negative = 0.
            duration = 0
    return np.asarray(out)


def merton(ret, cut):
    scale = max(1.e-6, np.std(ret[:cut]))
    z = ret/scale
    k = np.arange(6.)
    best = None
    for rate in (.025, .08, .20):
        for jump in (1., 1.8, 2.5):
            noise = max(.16, 1.-rate*jump**2)
            v = noise+k*jump**2
            pois = k*np.log(rate)-rate-gammaln(1.+k)
            log = pois[None, :]-.5*(np.log(v)[None, :]+z[:, None]**2/v[None, :])
            den = logsumexp(log, axis=1)
            quality = float(den[:cut].mean()-logsumexp(pois))
            if best is None or quality > best[0]:
                post = np.exp(log-den[:, None])
                best = (quality, rate, jump, post)
    _, rate, jump, p = best
    count = p@k
    intensity = lfilter([.15], [1., -.85], count)
    return np.column_stack([1.-p[:, 0], intensity]), dict(rate=rate, jump=jump, scale=scale)


def hawkes(event, cut):
    # Discrete excitations are normalized so the sum of offspring weights is strictly below one.
    best = None
    base = max(.01, np.mean(event[:cut]))
    for decay in (.25, .6, .9, .97):
        smooth = lfilter([1.-decay], [1., -decay], event)
        for strength in (.1, .3, .55, .8):
            mu = base*(1.-strength)
            intensity = mu+strength*smooth
            previous = np.r_[mu, intensity[:cut-1]]
            ll = np.sum(event[:cut]*np.log(previous)-previous)
            if best is None or ll > best[0]:
                best = (ll, intensity, decay, strength)
    return best[1][:, None], dict(decay=best[2], strength=best[3])


def extreme_lmom(maxima):
    x = np.sort(maxima)
    n = len(x)
    require(n >= 10, 'GEV_HISTORY')
    j = np.arange(n)
    b0, b1, b2 = x.mean(), np.mean(j*x)/(n-1), np.mean(j*(j-1)*x)/(n-1)/(n-2)
    l2 = max(1.e-8, 2.*b1-b0)
    t3 = np.clip((6.*b2-6.*b1+b0)/l2, -.8, .8)
    c = 2./(3.+t3)-math.log(2.)/math.log(3.)
    shape = float(np.clip(7.859*c+2.9554*c*c, -.45, .45))
    if abs(shape) < 1.e-6:
        scale = l2/math.log(2.)
        return 0., b0-np.euler_gamma*scale, scale
    g = math.gamma(1.+shape)
    scale = l2*shape/((1.-2.**(-shape))*g)
    loc = b0-scale*(1.-g)/shape
    return shape, loc, scale


def risk_bank(logrv, ret, cut):
    require(len(logrv) >= cut >= 100 and np.isfinite(logrv).all(), 'RISK_COUNT')
    rv = np.exp(logrv)
    mean, std = np.mean(logrv[:cut]), max(.05, np.std(logrv[:cut]))
    z = (logrv-mean)/std
    out = {79: bayes_change(z), 80: cumulative(z)}
    points = breaks(z[:cut], max(40, cut//10))
    start = points[-2]
    segment = z[start:cut]
    # Training-only final segment as reference. No new segmentation after the fit.
    offset = z-np.mean(segment)
    dev = np.maximum(0., np.abs(offset)-max(.1, segment.std()))
    out[81] = np.column_stack([lfilter([.20], [1., -.80], offset), dev, np.sign(offset)*dev])
    out[82], m = merton(ret, cut)
    threshold = np.quantile(rv[:cut], .90)
    exceeds = np.maximum(0., rv-threshold)
    event = (exceeds > 0).astype(float)
    out[83], h = hawkes(event, cut)
    out[85] = np.column_stack([lfilter([.08], [1., -.92], event),
                               lfilter([.2], [1., -.8], exceeds), event])
    positive = exceeds[:cut][exceeds[:cut] > 0]
    require(len(positive) >= 8, 'POT_SUPPORT')
    mu = positive.mean()
    shape = float(np.clip(.5*(1.-mu**2/max(1.e-12, positive.var())), -.25, .45))
    scale = mu*(1.-shape)
    survival = np.maximum(1.e-7, genpareto.sf(exceeds, shape, scale=scale))
    tail = -np.log(survival)
    out[86] = np.column_stack([tail, lfilter([.12], [1., -.88], tail)])
    block = rv[:5*(cut//5)].reshape(-1, 5).max(1)
    gev = extreme_lmom(block)
    trailing = np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(4), rv], 5).max(1)
    rarity = -np.log(np.maximum(1.e-7, genextreme.sf(trailing, *gev)))
    out[87] = np.column_stack([rarity, (rarity > -np.log(.05)).astype(float)])
    require(set(out) == set(RISK) and all(np.isfinite(u).all() for u in out.values()), 'EXTREME_STATE')
    return out, dict(segment=points, merton=m, hawkes=h, threshold=threshold, gp=(shape, scale),
                     exceedances=len(positive), gev=gev)

