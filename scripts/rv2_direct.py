"""Fixed regression, structural and multivariate challengers. Inputs are already lagged where required."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import softmax, logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scripts.rv2_flexible import mars, rules, bart, solve
from scripts.rv2_signal import NETWORK
from scripts.rv2_contract import DIRECT
from scripts.vol_models import standard, duan
from us500.core import require


def intercept(x):
    return np.column_stack([np.ones(len(x)), x])


def impute_fit(x, tr):
    x = np.asarray(x, dtype=float)
    means = np.nanmedian(x[tr], axis=0)
    dev = np.nanstd(x[tr], axis=0)
    require(np.isfinite(means).all() and (dev > 1.e-7).all(), 'INPUT_CONSTANT')
    return np.clip((np.where(np.isfinite(x), x, means)-means)/dev, -6., 6.), means, dev


def project(mat, y, tr, query):
    a, b = standard(mat, tr, query)
    a, b = intercept(a), intercept(b)
    coef = solve(a, y, .03*len(a))
    return duan(y, a@coef, b@coef), dict(features=len(coef)-1, coef=coef)


def expectile(a, b, y):
    model = solve(a, y, 1.)
    for j in range(120):
        resid = y-a@model
        w = np.where(resid >= 0., .80, .20)**.5
        nxt = solve(a*w[:, None], y*w, 1.)
        delta = np.max(np.abs(nxt-model))
        model = nxt
        if delta < 1.e-7:
            break
    require(delta < 1.e-6, 'EXPECTILE_CONVERGENCE')
    return duan(y, a@model, b@model), dict(steps=j+1, tau=.80)


def extreme_classifier(a, b, y):
    threshold = np.quantile(y, .90)
    high = y > threshold
    require(high.sum() >= 4, 'EVENT_CLASS_COUNT')
    reg = LogisticRegression(C=.25, max_iter=500).fit(a, high)
    require(reg.n_iter_[0] < 500, 'EVENT_LOGIT')
    p = reg.predict_proba(b)[:, 1]
    fits = []
    for group in (~high, high):
        x, v = intercept(a[group]), y[group]
        coef = solve(x, v, .12*len(x))
        raw = duan(v, x@coef, intercept(b)@coef)
        fits.append(np.clip(raw, np.exp(np.min(v)), np.exp(np.max(v))))
    return (1.-p)*fits[0]+p*fits[1], dict(log_threshold=threshold, n_extreme=int(high.sum()))


def bma(a, b, y):
    # Fixed model prior. BIC differences approximate marginal likelihood ratios.
    n, p = a.shape
    groups = [[], [0], [0, 1], [0, 1, 2], list(range(5)), list(range(p)),
              list(range(3))+list(range(p-3, p)), [0, 2, 4, p-1]]
    require(p >= 8, 'BMA_COLUMNS')
    paths, ic = [], []
    for group in groups:
        x = intercept(a[:, group])
        coeff = solve(x, y, 1.e-4)
        err = y-x@coeff
        ic.append(n*np.log(max(1.e-9, err@err/n))+(1+len(group))*np.log(n))
        paths.append(duan(y, x@coeff, intercept(b[:, group])@coeff))
    weights = softmax(-.5*np.asarray(ic))
    return weights@np.stack(paths), dict(prior='uniform', BIC=ic, posterior=weights)


def graph(base, net, lap, y, tr, query):
    graph_x = impute_fit(net, tr)[0]
    a, b = standard(base, tr, query)
    mat = intercept(np.column_stack([a, graph_x[tr]]))
    predict = intercept(np.column_stack([b, graph_x[query]]))
    prior = np.eye(mat.shape[1])*.03
    prior[0, 0] = 0.
    k = lap.shape[0]
    prior[-k:, -k:] += .10*lap
    beta = np.linalg.solve(mat.T@mat+len(mat)*prior, mat.T@y)
    return duan(y, mat@beta, predict@beta), dict(energy=beta[-k:]@lap@beta[-k:])


def arimax(obs, external, tr, query, y, h, start):
    """Conditional ARMA(1,1) innovations with lagged implied predictors. Exogenous paths held fixed."""
    x = impute_fit(external, tr)[0]
    mu = np.nanmedian(obs[tr])
    # A missing realized observation contributes no innovation and resets the MA term.
    lag = np.r_[np.nan, obs[:-1]]
    past = np.where(np.isfinite(lag), lag-mu, 0.)
    offset = int(tr[0])
    stop = int(tr[-1])+1
    data = slice(offset, stop)
    def errors(region, theta):
        z = obs[region]-mu
        diff = z-theta[0]-theta[1]*past[region]-x[region]@theta[3:]
        if np.isfinite(diff).all():
            return lfilter([1.], [1., theta[2]], diff)
        result = np.zeros(len(diff))
        for t, v in enumerate(diff):
            if np.isfinite(v):
                result[t] = v-theta[2]*result[t-1] if t else v
        return result
    def loss(theta):
        res = errors(data, theta)
        return (res@res)/len(res)
    x0 = np.r_[0., .65, -.10, np.zeros(x.shape[1])]
    fit = minimize(loss, x0, method='L-BFGS-B', bounds=[(-5., 5.), (-.98, .98), (-.92, .92)]+
                   [(-3., 3.)]*x.shape[1], options={'maxiter': 800, 'ftol': 1.e-11})
    require(fit.success and tr[-1] < start-h, 'ARIMAX_FIT')
    par = fit.x
    innovations = np.zeros(len(obs))
    innovations[offset:] = errors(slice(offset, None), par)
    eta = np.r_[0., innovations[:-1]]
    fitted = (par[0]+x@par[3:])
    first = fitted+par[1]*past+par[2]*eta
    values = [first]
    for _ in range(1, h):
        values.append(fitted+par[1]*values[-1])
    predicted = mu+logsumexp(np.stack(values), axis=0)-np.log(h)
    return duan(y, predicted[tr], predicted[query]), dict(order=[1, 0, 1], theta=fit.x, last=stop-1)


def vectorar(logrv, exog, tr, query, y, h, factor):
    # State X_t = (logRV_{t-1}, IV info available at the t decision).
    # Fit only pairs X_t -> X_{t+1} with t in the eligible, purged training sample.
    x = impute_fit(exog, tr)[0]
    if factor:
        p = PCA(n_components=2, svd_solver='full').fit(x[tr])
        x = p.transform(x)
    lag = np.r_[np.nan, logrv[:-1]]
    z, central, sigma = impute_fit(lag[:, None], tr)
    state = np.column_stack([z, x])
    before = np.vstack([np.zeros((1, state.shape[1])), state[:-1]])
    k = state.shape[1]
    # The target cannot be imputed. When a VAR lag/outcome is unavailable, skip its training row.
    valid = np.isfinite(lag) & np.isfinite(exog).all(1)
    keep = tr[valid[tr] & valid[tr-1] & valid[tr+1]]
    require(len(keep) >= 30, 'VAR_TRAIN')
    a = intercept(np.column_stack([state[keep], before[keep]]))
    response = state[keep+1]
    prior = np.zeros((1+2*k, k))
    prior[1:k+1] = (.0 if factor else .65)*np.eye(k)
    penalty = np.diag([0.]+[8. if factor else 16.]*k+[32. if factor else 64.]*k)
    coeff = np.linalg.solve(a.T@a+penalty, a.T@response+penalty@prior)
    s1, s2 = state, before
    paths = []
    for _ in range(h):
        next_state = intercept(np.column_stack([s1, s2]))@coeff
        s1, s2 = np.clip(next_state, -7., 7.), s1
        paths.append(s1[:, 0]*sigma[0]+central[0])
    estimate = logsumexp(np.stack(paths), axis=0)-np.log(h)
    return duan(y, estimate[tr], estimate[query]), dict(factor=factor, dimension=k, n=len(keep),
          loadings=(p.components_ if factor else []), last_response=int(keep[-1])+1)


def direct(base, other, logrv, ext, y, tr, query, h, lap, start):
    a, b = standard(np.column_stack([base, other]), tr, query)
    net = np.log(ext[NETWORK].to_numpy(dtype=float))
    vix, slope = np.log(ext.VIX.to_numpy()), np.log((ext.VIX3M/ext.VIX).to_numpy())
    extra = np.column_stack([vix, slope])
    fits = {89: expectile(intercept(a), intercept(b), y), 90: extreme_classifier(a, b, y),
            140: graph(base, net, lap, y, tr, query), 191: arimax(logrv, extra, tr, query, y, h, start),
            196: vectorar(logrv, extra, tr, query, y, h, False),
            197: vectorar(logrv, np.column_stack([extra, net]), tr, query, y, h, True), 226: bma(a, b, y)}
    for no, method in ((161, mars), (163, rules), (164, bart)):
        pred, info = method(a, b, y)
        fits[no] = (duan(y, pred[:len(y)], pred[len(y):]), info)
    # Direct local projection of a horizon-specific response on an observed shock and lagged controls.
    shock = base[:, 0]-base[:, 1]
    matrix = np.column_stack([base, shock, np.maximum(0., shock), other[:, 0], other[:, 0]*shock])
    left, right = standard(matrix, tr, query)
    coef = solve(intercept(left), y, 1.e-4)
    fits[194] = (duan(y, intercept(left)@coef, intercept(right)@coef), dict(coef=coef, h=h))
    require(set(fits) == set(DIRECT), 'ALL_REGRESSIONS')
    return fits

