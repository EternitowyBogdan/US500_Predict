"""Causal state estimates for log realized variance. Synthetic draws integrate uncertainty only."""
from __future__ import annotations

import math
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solve_banded
from scipy.signal import lfilter
from scipy.special import expit
from us500.core import require, SEED
from scripts.rv2_arch import frac
from scripts.rv2_contract import SV


def ratio_logposterior(obs, phi, odds, prior_q, prior_r):
    """Marginalized log posterior of log(q/r) and conditional scale, using a tridiagonal solve."""
    w = expit(odds)
    u = 1.-w
    n = len(obs)
    # Cov(y) / (q+r) = u I + w R^{-1}, R is the unit AR precision.
    precision = np.zeros((2, n))
    precision[0] = (1.+phi*phi)/w+1./u
    precision[0, [0, -1]] = 1./w+1./u
    precision[1, :-1] = -phi/w
    l = cholesky_banded(precision, lower=True, check_finite=False)
    m = cho_solve_banded((l, True), obs/u, check_finite=False)
    quad = obs@(obs-m)/u
    logdet = n*math.log(w*u)+2.*np.log(l[0]).sum()-math.log(1.-phi**2)
    beta = 2.*prior_q/w+2.*prior_r/u+.5*quad
    # Change of variables (q,r)->(log(q/r), q+r) includes the Jacobian (q+r)*w*u.
    density = -3.*math.log(w*u)-.5*logdet-(6.+.5*n)*math.log(beta)
    return density, beta


def mcmc(obs, phi, q, r, seed, burn=500, keep=1400):
    """Gaussian AR(1) conditional on phi. Draw all latent states jointly, then two inverse gammas."""
    x = np.asarray(obs, float)
    n = len(x)
    prior_q, prior_r = q, r
    results = []
    for c in range(2):
        rng = np.random.default_rng(seed+300+c)
        q = prior_q*(.6 if c else 1.5)
        r = prior_r*(1.5 if c else .6)
        chain = []
        for j in range(keep+burn):
            if j % 4 == 0:
                # A partially collapsed step improves mixing when the signal and noise variances compete.
                ratio = math.log(q/r)
                current, beta = ratio_logposterior(x, phi, ratio, prior_q, prior_r)
                trial = ratio+rng.normal(scale=.72)
                if -25. < trial < 25.:
                    candidate, scale = ratio_logposterior(x, phi, trial, prior_q, prior_r)
                    if math.log(max(rng.random(), 1.e-300)) < candidate-current:
                        ratio, beta = trial, scale
                total = beta/rng.gamma(6.+.5*n)
                q, r = total*expit(ratio), total*expit(-ratio)
            # Lower-banded precision for stationary initial state, AR(1) and noisy log measurement.
            block = np.zeros((2, n))
            block[0] = (1.+phi*phi)/q+1./r
            block[0, [0, -1]] = 1./q+1./r
            block[1, :-1] = -phi/q
            chol = cholesky_banded(block, lower=True, check_finite=False)
            mean = cho_solve_banded((chol, True), x/r, check_finite=False)
            tr = np.zeros_like(chol)
            tr[1] = chol[0]
            tr[0, 1:] = chol[1, :-1]
            state = mean+solve_banded((0, 1), tr, rng.normal(size=n), check_finite=False)
            trans = state[1:]-phi*state[:-1]
            errors = x-state
            q = (2.*prior_q+.5*(trans@trans+(1.-phi**2)*state[0]**2))/rng.gamma(3.+n*.5)
            r = (2.*prior_r+.5*(errors@errors))/rng.gamma(3.+n*.5)
            if j >= burn:
                chain.append([q, r])
        results.append(chain)
    z = np.array(results)
    w = z.var(1, ddof=1).mean(0)
    between = z.mean(1).var(0, ddof=1)
    rhat = np.sqrt((keep-1.)/keep+between/np.maximum(w, 1.e-14))
    return z.mean((0, 1)), rhat


def vector_state(y, transition, noise, loading, obs_var):
    """Observation at j, prediction for j+1. A fixed state transition is chosen on training only."""
    a, q, h = np.asarray(transition), np.asarray(noise), np.asarray(loading)
    x = np.zeros(len(a))
    cov = np.eye(len(x))
    projections = []
    for obs in y:
        gain = cov@h
        s = obs_var+h@gain
        z = x+(obs-x@h)*gain/s
        cov = a@(cov-np.outer(gain, gain)/s)@a.T+q
        x = a@z
        projections.append([x@h, h@cov@h])
    return np.asarray(projections)


def scalar(y, phi, q, r, key, eps):
    """Gaussian recursion, robust Student-t update, jump mixture, or signed shock in transition."""
    x = 0.
    p = q/(1.-phi**2)
    result = np.empty((len(y), 2))
    for j, v in enumerate(y):
        error = v-x
        s = p+r
        if key == 53:
            # One Gaussian scale-mixture update, Student-t with five degrees of freedom.
            weight = 6./(5.+error*error/s)
            s = p+r/weight
        gain = p/s
        m, var = x+gain*error, p*(1.-gain)
        extra = 0.
        if key == 54:
            # Rare positive innovation, posterior of the shifted state.
            lift, inc, chance = 2.*math.sqrt(r+q), 3.*q, .04
            sj = s+inc
            jump_weight = expit(math.log(chance/(1.-chance))+.5*(math.log(s/sj)
                                 +error**2/s-(error-lift)**2/sj))
            mg = x+lift+(p+inc)*(error-lift)/sj
            varj = (p+inc)*r/sj
            var = (1.-jump_weight)*var+jump_weight*varj+jump_weight*(1.-jump_weight)*(mg-m)**2
            m = (1.-jump_weight)*m+jump_weight*mg
            extra = jump_weight
        x = phi*m
        if key == 52:
            x -= .30*math.sqrt(q)*eps[j]
        p = phi*phi*var+q
        result[j] = (x, extra if key == 54 else p)
    return result


def dynamic_mean(y, ret, phi, q, r):
    # Latent drift and log variance jointly observed through return and realized variance.
    mu, var, z, p = 0., .05, 0., 1.
    out = []
    for v, a in zip(y, ret, strict=True):
        noise = math.exp(min(6., max(-6., z)))
        innovation = a-mu
        weight = var/(var+noise)
        mu = .94*(mu+weight*innovation)
        var = .94**2*var*(1.-weight)+.004
        g = p/(p+r)
        z += g*(v-z)
        p *= 1.-g
        # A log chi-square(1) moment approximation updates the scale from demeaned returns.
        g = p/(p+math.pi**2/2.)
        z = phi*(z+g*(math.log(innovation**2+1.e-9)+1.27036-z))
        p = phi**2*p*(1.-g)+q
        out.append([z, mu])
    return np.asarray(out)


def nonlinear(y, phi, q, r, unscented):
    z, p = 0., q/(1.-phi**2)
    out = []
    for logrv in y:
        z = min(7., max(z, -7.))
        if unscented:
            # alpha=1, beta=2, kappa=2 in one dimension.
            delta = math.sqrt(3.*p)
            m0, up, dn = math.exp(z), math.exp(z+delta), math.exp(z-delta)
            mean = (4.*m0+up+dn)/6.
            sx = delta*(up-dn)/6.
            sy = ((up-mean)**2+(dn-mean)**2+16.*(m0-mean)**2)/6.+r*mean**2
        else:
            mean = math.exp(z)
            sx = p*mean
            sy = (p+r)*mean**2
        change = min(3., max(-3., sx/sy*(math.exp(logrv)-mean)))
        z = phi*(z+change)
        p = max(1.e-6, phi**2*(p-sx*sx/sy)+q)
        out.append([z, p])
    return np.asarray(out)


def cir(y, eps, phi, r):
    """Moment discretization for a positive CIR variance, correlated return innovation."""
    v, p = 1., 1.
    rows = []
    strength = min(.45, math.sqrt(1.-phi))
    for logrv, e in zip(y, eps, strict=True):
        noise = max(.001, r*v*v)
        g = p/(p+noise)
        m = max(.01, v+g*(math.exp(logrv)-v))
        v = max(.005, 1.+phi*(m-1.)-.35*strength*math.sqrt(m)*e)
        p = max(.0001, phi**2*p*(1.-g)+strength**2*m*(1.-.35**2))
        rows.append([math.log(v), p])
    return np.asarray(rows)


def particles(y, phi, q, r, auxiliary, seed, count=128):
    """Fixed-seed bootstrap PF and a distinct auxiliary SMC with likelihood-ratio correction."""
    gen = np.random.default_rng(seed)
    cloud = gen.normal(0., math.sqrt(q/(1.-phi**2)), count)
    weights = np.full(count, 1./count)
    grid = np.arange(count, dtype=float)
    out = []
    def norm(log):
        a = np.exp(log-log.max())
        return a/a.sum()
    for j, v in enumerate(y):
        means = phi*cloud
        first = -.5*((v-means)**2)/(q+r) if auxiliary else np.zeros(count)
        pre = norm(np.log(np.maximum(1.e-250, weights))+first).cumsum()
        pre[-1] = 1.
        ix = np.searchsorted(pre, (grid+gen.random())/count)
        cloud = means[ix]+math.sqrt(q)*gen.standard_normal(count)
        weights = norm(-.5*(v-cloud)**2/r-first[ix])
        m = weights@cloud
        var = weights@((cloud-m)**2)
        out.append([phi*m, phi**2*var+q])
    return np.asarray(out)


def duration(y, cut):
    """Explicit duration recursion. Two states, empirical survival with beta smoothing."""
    maxage = 25
    sample = y[:cut]
    high = sample > np.median(sample)
    edges = np.r_[0, np.flatnonzero(high[1:] != high[:-1])+1, cut]
    exposure, ended = np.full((2, maxage), 4.), np.ones((2, maxage))
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        label = int(high[start])
        duration = min(maxage, stop-start)
        exposure[label, :duration] += 1.
        if stop < cut:
            ended[label, duration-1] += 1.
    hazard = ended/exposure
    hazard[:, -1] = 1.
    mean = np.array([sample[high == k].mean() for k in (0, 1)])
    var = np.array([sample[high == k].var() for k in (0, 1)])+.02
    mass = np.zeros((2, maxage))
    mass[:, 0] = .5
    output = []
    for o in y:
        ell = -.5*(np.log(var)+(o-mean)**2/var)
        mass *= np.exp(ell-ell.max())[:, None]
        mass /= mass.sum()
        leave = (mass*hazard).sum(1)
        mass[:, 1:] = mass[:, :-1]*(1.-hazard[:, :-1])
        mass[:, 0] = leave[::-1]
        output.append([mass[1].sum(), mass.sum(0)@np.arange(1, maxage+1)])
    return np.asarray(output)


def latent_bank(logrv, ret, cut, seed=int(SEED)):
    require(cut >= 100 and np.isfinite(logrv).all() and np.isfinite(ret).all() and
            len(ret) == len(logrv) >= cut, 'STATE_TRAIN')
    mean = logrv[:cut].mean()
    z = logrv-mean
    c0 = max(.02, z[:cut].var())
    c1 = np.mean(z[1:cut]*z[:cut-1])
    c2 = np.mean(z[2:cut]*z[:cut-2])
    phi = float(np.clip(c2/max(.02, c1), .50, .98))
    latent = float(np.clip(c1/phi, c0*.15, c0*.9))
    q, r = (1.-phi**2)*latent, c0-latent
    eps = np.clip(ret/np.exp(.5*logrv), -4., 4.)
    scaled = ret/np.exp(.5*mean)
    filters = {k: scalar(z, phi, q, r, k, eps) for k in (52, 53, 54)}
    filters[55] = dynamic_mean(z, scaled, phi, q, r)
    # The first block refers to the latest *observed* 22 values. Missing days never produce returns.
    midas = np.repeat((1.-np.arange(1, 7)/7.)**2, 22)
    level = lfilter(midas/midas.sum(), [1.], z)
    adjusted = scalar(z-np.r_[0., level[:-1]], phi, q, r, 58, eps)
    filters[58] = np.column_stack([adjusted[:, 0]+level, level])
    poles = np.array([.50, .90, .985])
    filters[59] = vector_state(z, np.diag(poles), np.diag((1.-poles**2)*latent/3.), np.ones(3), r)
    p = 14
    transition = np.eye(p, k=-1)
    transition[0] = -frac(.38, p+1, False)[1:]
    filters[60] = vector_state(z, transition, np.diag([q]+[0.]*(p-1)), np.eye(p)[0], r)
    memory = np.arange(1., 65.)**(-.40)
    memory /= np.linalg.norm(memory)
    shocks = np.diff(np.r_[0., z])
    innovations = shocks/max(.05, shocks[:cut].std())
    latent_rough = lfilter(memory, [1.], innovations)
    volterra = .7*latent_rough-.5*.7**2
    filters[62] = np.column_stack([np.exp(np.clip(volterra, -6., 6.)), latent_rough])
    filters[63] = cir(z, eps, phi, r)
    filters[66] = particles(z, phi, q, r, False, seed+66)
    filters[67] = nonlinear(z, phi, q, r, True)
    filters[68] = nonlinear(z, phi, q, r, False)
    (post_q, post_r), diagnostic = mcmc(z[:cut], phi, q, r, seed)
    filters[69] = scalar(z, phi, post_q, post_r, 69, eps)
    filters[70] = particles(z, phi, q, r, True, seed+70)
    filters[74] = duration(z, cut)
    require(set(filters) == set(SV) and all(np.isfinite(v).all() for v in filters.values()), 'LATENT_VALUES')
    return filters, dict(mean=mean, phi=phi, q=q, r=r, post_q=post_q, post_r=post_r,
                         rhat=diagnostic, diagnostic='two short chains, conditional on fitted persistence')

