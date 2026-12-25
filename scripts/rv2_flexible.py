"""Small non-neural alternatives with explicit finite budgets. Only the supplied train matrix is fitted."""
from __future__ import annotations

import numpy as np
from scipy.special import softmax
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from us500.core import require, SEED


def solve(x, y, penalty=1.e-6, intercept=True):
    """Direct penalized least squares, intercept not penalized."""
    g = x.T@x
    q = np.eye(len(g))*penalty
    if intercept:
        q[0, 0] = 0.
    return np.linalg.solve(g+q, x.T@y)


def mars(a, b, y):
    """Forward hinge pairs of order at most two. Backward pruning minimizes generalized CV."""
    z = np.vstack([a, b])
    n, p = a.shape
    terms = [np.ones(len(z))]
    depth = [0]
    split = []
    used = set()
    knots = np.quantile(a, [.20, .40, .60, .80], axis=0)
    # Impose a hard limit on both dictionary size and forward moves.
    for _ in range(5):
        old = np.column_stack(terms)[:n]
        q, singular, _ = np.linalg.svd(old, full_matrices=False)
        q = q[:, singular > 1.e-6]
        residual = y-q@(q.T@y)
        raw, spec = [], []
        for j, parent in enumerate(terms):
            if depth[j] >= 2:
                continue
            for col in range(p):
                for v in np.unique(knots[:, col]):
                    if (j, col, v) in used:
                        continue
                    left = parent[:n]*np.maximum(0., v-a[:, col])
                    right = parent[:n]*np.maximum(0., a[:, col]-v)
                    if min(np.count_nonzero(left), np.count_nonzero(right)) < 10:
                        continue
                    spec.append((j, col, v))
                    raw.extend([left, right])
        if not spec:
            break
        matrix = np.column_stack(raw)
        partial = matrix-q@(q.T@matrix)
        l, r = partial[:, ::2], partial[:, 1::2]
        ll, rr, lr = (l*l).sum(0)+1.e-7, (r*r).sum(0)+1.e-7, (l*r).sum(0)
        ly, ry = residual@l, residual@r
        gain = (rr*ly**2+ll*ry**2-2.*lr*ly*ry)/np.maximum(ll*rr-lr*lr, 1.e-14)
        k = int(gain.argmax())
        if gain[k] < 1.e-5:
            break
        j, col, v = spec[k]
        used.add(spec[k])
        u = z[:, col]-v
        terms.extend([terms[j]*np.maximum(0., -u), terms[j]*np.maximum(0., u)])
        depth.extend([depth[j]+1]*2)
        split.append([j, col, float(v)])
    all_terms = np.column_stack(terms)
    active = list(range(len(terms)))
    def fit(ix):
        w = all_terms[:n, ix]
        return solve(w, y)
    def ss(ix):
        v = (all_terms[:n, ix]@fit(ix)-y)
        return float(v@v)
    best = None
    while active:
        count = len(active)
        gcv = ss(active)/max(.10, 1.-(count+1.5*(count-1))/n)**2
        if best is None or gcv < best[0]:
            best = (gcv, list(active))
        if count == 1:
            break
        active = min(([k for k in active if k != j] for j in active[1:]), key=ss)
    linear = fit(best[1])
    return all_terms[:, best[1]]@linear, dict(pairs=split, keep=best[1], coefficients=linear)


def rules(a, b, y):
    """Tree-node directions are binary rules. Linear terms winsorized and rescaled to SD 0.4."""
    z = np.vstack([a, b])
    tree = GradientBoostingRegressor(random_state=int(SEED), n_estimators=28, learning_rate=.06,
                                     max_depth=3, min_samples_leaf=15, subsample=.7).fit(a, y)
    path = np.column_stack([t.decision_path(z).toarray()[:, 1:] for t in tree.estimators_.ravel()])
    _, unique = np.unique(path[:len(a)], axis=1, return_index=True)
    lo, hi = np.quantile(a, [.025, .975], axis=0)
    w = np.clip(z, lo, hi)
    linear = .4*(w-w[:len(a)].mean(0))/np.maximum(1.e-6, w[:len(a)].std(0))
    data = np.column_stack([linear, path[:, unique]])
    reg = Lasso(alpha=.009, max_iter=8000, tol=1.e-5).fit(data[:len(a)], y)
    require(reg.n_iter_ < reg.max_iter, 'RULEFIT_CONVERGENCE')
    return reg.predict(data), dict(available_rules=len(unique), active_rules=int(np.count_nonzero(
        reg.coef_[a.shape[1]:])), linear=int(np.count_nonzero(reg.coef_[:a.shape[1]])))


def dictionary(a, b, rng):
    """Finite prior support: root, univariate and two-level trees. Splits depend on X_train only."""
    z = np.vstack([a, b])
    features = np.flatnonzero(np.std(a, axis=0) > .05)
    require(len(features) > 0, 'TREE_COLUMNS')
    codes = [np.zeros(len(z), dtype=int)]
    sizes = [1]
    specs = []
    known = set()
    for _ in range(700):
        if len(codes) >= 81:
            break
        k = int(rng.choice(features))
        v = np.quantile(a[:, k], rng.choice([.2, .35, .50, .65, .80]))
        flag = (z[:, k] > v).astype(int)
        spec = [(k, float(v))]
        leaves = 2
        if rng.random() < .55:
            alt = flag.copy()*2
            feasible = True
            for label in (0, 1):
                subset = a[flag[:len(a)] == label]
                if len(subset) < 14:
                    feasible = False
                    break
                j = int(rng.choice(features))
                knot = np.median(subset[:, j])
                alt += ((flag == label) & (z[:, j] > knot))
                spec.append((j, float(knot)))
            if not feasible:
                continue
            leaves = 4
            flag = alt
        if np.min(np.bincount(flag[:len(a)], minlength=leaves)) < 6:
            continue
        key = flag[:len(a)].tobytes()
        if key in known:
            continue
        known.add(key)
        codes.append(flag)
        sizes.append(leaves)
        specs.append(spec)
    require(len(codes) >= 5, 'TREE_SUPPORT')
    return np.array(codes), np.array(sizes), specs


def bart(a, b, y, seed=int(SEED)):
    """Finite-prior BART, exact Gibbs structure update integrating over normal terminal means."""
    rng = np.random.default_rng(seed+164)
    n = len(y)
    codes, leaves, _ = dictionary(a, b, rng)
    num = len(codes)
    leaf = np.arange(4)[None, :, None]
    membership = np.ascontiguousarray((codes[:, None, :n] == leaf).reshape(-1, n), dtype=float)
    size = membership.sum(1).reshape(num, 4)
    prior = np.array([(.12 if k == 1 else .58 if k == 2 else .30)/sum(leaves == k) for k in leaves])
    means = y.mean()
    sd = max(.01, y.std())
    truth = (y-means)/sd
    num_trees = 12
    burn, iters = 18, 30
    tau = 1./num_trees
    noise = .8
    fit = np.zeros(codes.shape[1])
    tree_values = np.zeros((num_trees, len(fit)))
    draws = []
    for step in range(burn+iters):
        for j in range(num_trees):
            fit -= tree_values[j]
            residual = truth-fit[:n]
            sums = (membership@residual).reshape(num, 4)
            post_var = 1./(1./tau+size/noise)
            post_mean = post_var*sums/noise
            log = np.log(prior)+.5*np.sum(np.log(post_var/tau)+post_mean**2/post_var, axis=1)
            k = rng.choice(num, p=softmax(log))
            values = post_mean[k]+np.sqrt(post_var[k])*rng.normal(size=4)
            tree_values[j] = values[codes[k]]
            fit += tree_values[j]
        error = truth-fit[:n]
        noise = (1.+.5*(error@error))/rng.gamma(3.+n*.5)
        if step >= burn:
            draws.append(fit.copy())
    result = means+sd*np.mean(draws, axis=0)
    return result, dict(support=num, trees=num_trees, burn=burn, kept=iters,
                        last_noise=noise, convergence='UNKNOWN', prior='finite')

