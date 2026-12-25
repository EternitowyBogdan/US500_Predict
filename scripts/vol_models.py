"""Fixed model factories and walk-forward fitting. No evaluation labels are accepted."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor,
                              GradientBoostingRegressor)
from sklearn.linear_model import (Ridge, HuberRegressor, Lasso, ElasticNet, LogisticRegression)
from sklearn.svm import SVR, LinearSVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.kernel_ridge import KernelRidge
from sklearn.decomposition import PCA
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
from scripts.vol_spec import (CONTROL, HAR_NAMES, BLOCKS, MEASURES, ML, CORE, RV_BLOCKS, SPECTRA, ALL,
                              CLS, RAW_LEVEL, RAW_SIGN, PARAMS, block_models)
from scripts.mw_models import hidden
from scripts.vol_conditional import filters
from scripts.vol_measure import HORIZONS
from us500.core import require, SEED


def guarded_fit(labels, start, h, left=0):
    """The last observation before the query is embargoed. Purge any overlapping target."""
    require(start > h+22 and len(labels) >= start and left >= 0, 'FOLD_BOUNDARY')
    idx = np.arange(max(22, left), start-h)
    z = labels.iloc[idx]
    t = idx[z.eligible.to_numpy(bool)]
    require(len(t) >= 38 and t.max()+h < start and
            (labels.end.iloc[t] < labels.issue.iloc[start-1]).all(), 'PURGE')
    return t


def standard(mat, tr, q, keep=False):
    """Feature imputation and scale are fitted on the requested train indices only."""
    a = np.asarray(mat, float)
    if a.ndim == 1:
        a = a[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(a[tr], axis=0)
        sigma = np.nanstd(a[tr], axis=0)
    good = np.isfinite(med) & (sigma > 1.e-9)
    require(good.any(), 'NO_ACTIVE_FEATURE')
    def part(ix):
        z = (np.where(np.isfinite(a[ix]), a[ix], med[None, :])[:, good]-med[good])/sigma[good]
        return np.ascontiguousarray(np.clip(z, -6., 6.))
    pair = (part(tr), part(q))
    return (*pair, good) if keep else pair


def duan(y, pred, raw):
    """Training-only residual correction for a log-RV regression."""
    factor = np.mean(np.exp(np.clip(y-np.ravel(pred), -4., 4.)))
    return np.exp(np.clip(np.ravel(raw), -18., 12.))*factor


def mean_fit(a, b, y, penalty):
    """Separate intercept. Objective is MSE plus penalty times squared Euclidean norm."""
    mu, base = np.mean(a, axis=0), y.mean()
    c = a-mu
    if penalty == 0:
        beta = np.linalg.lstsq(c, y-base, rcond=1.e-9)[0]
    else:
        beta = np.linalg.solve(c.T@c+np.eye(c.shape[1])*len(a)*penalty, c.T@(y-base))
    return base+c@beta, base+(b-mu)@beta


def triple(series):
    return [series, series.rolling(5, min_periods=3).mean(), series.rolling(22, min_periods=10).mean()]


def har(data, panel, tr, q, left, cut, y):
    x = data.x.iloc[:q[-1]+1]
    core = x[['har_day', 'har_week', 'har_month']].to_numpy()
    z = np.log(core)
    m = (panel.hour if data.key == 'I60' else panel.daily).iloc[:len(x)]
    ys = np.log(y)
    def fit(cols, how='raw', penalty=0.):
        a, b = standard(cols, tr, q)
        target = ys if how == 'log' else (np.sqrt(y) if how == 'sqrt' else y)
        fitted, pred = mean_fit(a, b, target, penalty)
        if how == 'log':
            return duan(ys, fitted, pred)
        if how == 'sqrt':
            return np.maximum(pred, 0.)**2 + np.var(fitted-target)
        return pred
    previous = x.history_block.to_numpy()
    hour = data.key == 'I60'
    vix = data.vix[:len(x)]**2/(252.*(6.5 if hour else 1.))
    weekday = x.index.dayofweek.to_numpy()
    season = np.array([np.median(y[weekday[tr] == j]) if np.any(weekday[tr] == j) else np.median(y)
                       for j in range(5)])
    out = dict(PERSIST=previous[q], EWMA=x.history_ewma.to_numpy()[q], VIX=vix[q],
               VIX_FIT=fit(np.log(vix), 'log'), SEASON=season[weekday[q]],
               FLAT=np.full(len(q), np.mean(y)))
    lag = m.shift()
    noise = lag.rqroot.to_numpy()
    r = core[:, 0]
    qt = r*(noise-np.nanmean(noise[tr]))
    all_neg = np.column_stack(triple(lag.ret.clip(upper=0.)))
    daily, weekly, monthly = z.T
    threshold = np.nanmedian(daily[tr])
    with np.errstate(invalid='ignore'):
        state = (daily > threshold).astype(float)
        smooth = expit(2.*(daily-threshold))
    hmm_x = np.column_stack([daily, lag.ret.to_numpy(), lag.variation_ratio.to_numpy()])
    idx = np.arange(left, cut)
    hprob = hidden(standard(hmm_x, idx, np.arange(left, len(x)))[1], cut-left, 2, 4.)[0][:, 0]
    hprob = np.r_[np.zeros(left), hprob]
    def mixture(phi):
        return fit(np.column_stack([z, phi, z*phi[:, None]]), 'log', .02)
    out.update(HAR=fit(core), LOGHAR=fit(z, 'log'), SHAR=fit(np.sqrt(core), 'sqrt'),
        HARQ=fit(np.c_[core, qt]), HARJ=fit(np.c_[core, lag.jump]),
        HARCJ=fit(np.column_stack(triple(lag.continuous)+triple(lag.jump))),
        HARLEV=fit(np.c_[core, all_neg]),
        HARSEM=fit(np.column_stack(triple(lag.up)+triple(lag.down))),
        HARQT=fit(np.c_[core, np.column_stack(triple(lag.rqroot))]),
        HARTH=mixture(state), HARSTAR=mixture(smooth), HARMK=mixture(hprob),
        HARLONG=fit(np.c_[z, np.log(x.history_slow), np.log(lag.rv.rolling(125, min_periods=60).mean())],
                    'log', .02),
        HARTAIL=fit(np.c_[z, x.regimes_spike, x.regimes_level99, x.regimes_cluster], 'log', .02),
        HARBIAS=fit(np.c_[z, np.log(previous), np.log(previous)-monthly], 'log', .02),
        HARQJ=fit(np.c_[core, qt, lag.jump, lag.bpv]))
    require(set(out) == set(CONTROL) | set(HAR_NAMES), 'HAR_ROSTER')
    for measurement in MEASURES:
        series = panel.daily.yz.shift().iloc[:len(x)] if measurement == 'yz' else lag[measurement]
        column = np.sqrt(series) if measurement == 'tpq' else series
        out['M_'+measurement.upper()] = fit(np.column_stack(triple(column)), 'raw', .005)
    return out


def column_set(data, blocks):
    return [s for q in blocks for s in data.cols[q]]


def ablations(data, tr, q, y):
    """Common ridge projection across all additions and deletions."""
    out = {}
    cols = column_set(data, ALL)
    a, b, mask = standard(data.x[cols], tr, q, keep=True)
    by_name = {k: i for i, k in enumerate(np.array(cols)[mask])}
    for key, (blocks, _) in block_models().items():
        take = [by_name[k] for k in column_set(data, blocks) if k in by_name]
        v, w = mean_fit(a[:, take], b[:, take], np.log(y), .65)
        out[key] = duan(np.log(y), v, w)
    return out


def tree_booster(task, lib):
    from xgboost import XGBRegressor, XGBClassifier
    from lightgbm import LGBMRegressor, LGBMClassifier
    from catboost import CatBoostRegressor, CatBoostClassifier
    is_cls = task == 'class'
    if lib == 'XGB':
        model = XGBClassifier if is_cls else XGBRegressor
        return model(n_estimators=70, max_depth=3, learning_rate=.055, min_child_weight=12,
                     reg_lambda=6., subsample=.85, colsample_bytree=.70, n_jobs=1,
                     random_state=int(SEED), tree_method='hist')
    if lib == 'LGB':
        model = LGBMClassifier if is_cls else LGBMRegressor
        return model(n_estimators=70, num_leaves=8, max_depth=4, learning_rate=.05,
                     min_child_samples=21, reg_lambda=5., n_jobs=1, colsample_bytree=.75,
                     deterministic=True, force_col_wise=True, random_state=int(SEED), verbosity=-1)
    model = CatBoostClassifier if is_cls else CatBoostRegressor
    return model(iterations=65, depth=4, learning_rate=.06, l2_leaf_reg=6., random_seed=int(SEED),
                 thread_count=1, verbose=False, allow_writing_files=False, task_type='CPU')


def quantile_forest(forest, a, b, y):
    """Empirical median, using shared-leaf weights divided by the in-leaf sample count."""
    weights = np.zeros((len(b), len(a)))
    for tree in forest.estimators_:
        leaves, query = tree.apply(a), tree.apply(b)
        for node in np.unique(query):
            mask = leaves == node
            weights[np.ix_(query == node, mask)] += 1./mask.sum()
    order = np.argsort(y)
    return y[order[np.argmax(np.cumsum(weights[:, order], axis=1) >= .5*len(forest.estimators_), axis=1)]]


def grouped(a, b, y, groups, sparse=False):
    """Proximal-gradient group LASSO with optional elementwise L1 shrinkage."""
    mu, x0, base = a.mean(0), y.mean(), y-y.mean()
    train = a-mu
    g, v = train.T@train/len(a), train.T@base/len(a)
    step = 1./max(1.e-6, np.linalg.eigvalsh(g)[-1])
    beta = z = np.zeros(a.shape[1])
    ix = np.asarray(groups, dtype=int)
    penalties = .018*step*np.sqrt(np.bincount(ix))
    for k in range(360):
        prev = beta
        u = z-step*(g@z-v)
        if sparse:
            u = np.sign(u)*np.maximum(0., np.abs(u)-.012*step)
        norm = np.sqrt(np.bincount(ix, weights=u**2))
        beta = u*(np.maximum(0., 1-penalties/np.maximum(norm, 1.e-12))[ix])
        z = beta+(k/(k+3.))*(beta-prev)
    return duan(y, x0+train@beta, x0+(b-mu)@beta)


def nested(x, tr, y, h):
    """Inner purged chronological folds for one model, chosen using training losses alone."""
    choices = [.03, .3, 3., 30.]
    losses = np.zeros(len(choices))
    log = []
    for fraction in (.55, .78):
        split = int(len(tr)*fraction)
        inner = np.flatnonzero(tr+h < tr[split])
        validation = np.arange(split, min(len(tr), int(len(tr)*(fraction+.22))))
        if len(inner) < 18 or not len(validation):
            continue
        a, b = standard(x, tr[inner], tr[validation])
        scores = []
        for j, penalty in enumerate(choices):
            _, yhat = mean_fit(a, b, y[inner], penalty)
            scores.append(float(np.mean((y[validation]-yhat)**2)))
            losses[j] += scores[-1]
        log.append(dict(train_end=int(tr[inner[-1]]+h-1), valid_start=int(tr[validation[0]]),
                        valid_last=int(tr[validation[-1]]), n=len(inner), grid=choices, mse=scores))
    return (choices[int(np.argmin(losses))] if log else .3), log


def machine(data, tr, q, y):
    y = np.log(y)
    names = column_set(data, ALL)
    frame = data.x[names]
    a, b, good = standard(frame, tr, q, keep=True)
    groups = np.repeat(np.arange(len(ALL)), [len(data.cols[k]) for k in ALL])[good]
    n, p = a.shape
    penalty, log = nested(frame, tr, y, HORIZONS[data.key])
    base = Ridge(alpha=penalty*n)
    estimators = {
        'RIDGE': base, 'LASSO': Lasso(alpha=.03, max_iter=5000),
        'ENET': ElasticNet(alpha=.08, l1_ratio=.35, max_iter=5000),
        'HUBER': HuberRegressor(epsilon=1.35, alpha=8., max_iter=16000),
        'RF': RandomForestRegressor(n_estimators=72, max_features=.45, max_depth=7,
                                    min_samples_leaf=10, random_state=SEED, n_jobs=1),
        'EXTRA': ExtraTreesRegressor(n_estimators=75, max_features=.65, max_depth=8,
                                     min_samples_leaf=8, random_state=SEED, n_jobs=1),
        'GB': GradientBoostingRegressor(n_estimators=65, max_depth=2, learning_rate=.05,
                                        min_samples_leaf=12, max_features=.65, random_state=SEED),
        'KNN': KNeighborsRegressor(n_neighbors=min(35, n), weights='uniform', algorithm='brute', n_jobs=1),
        'SVR': SVR(C=1., epsilon=.15, gamma=.5/p),
        'LSVR': LinearSVR(C=.01, epsilon=.1, random_state=SEED, max_iter=15000),
        'GP': GaussianProcessRegressor(kernel=Matern(length_scale=np.sqrt(2.*p), nu=1.5),
                                       alpha=.3, normalize_y=True, optimizer=None),
        'KRIDGE': KernelRidge(alpha=1.3, kernel='rbf', gamma=.35/p),
        'PLS': PLSRegression(n_components=min(5, p, n-1), scale=False, max_iter=600),
        'PCR': make_pipeline(PCA(n_components=min(8, p, n-1), svd_solver='full'),
                             Ridge(alpha=.01*n)),
        'GAM': make_pipeline(SplineTransformer(n_knots=3, degree=2, include_bias=False),
                             Ridge(alpha=.065*n)),
    }
    for k in ('MEDIAN', 'Q90'):
        estimators[k] = GradientBoostingRegressor(loss='quantile', alpha=.50 if k == 'MEDIAN' else .90,
                                                   n_estimators=60, max_depth=2, min_samples_leaf=12,
                                                   max_features=.65, learning_rate=.05, random_state=SEED)
    for k in ('XGB', 'LGB', 'CAT'):
        estimators[k] = tree_booster('regression', k)
    out = {}
    for key, model in estimators.items():
        model.fit(a, y)
        if key == 'RF':
            raw = quantile_forest(model, a, b, y)
            out['QRFOREST'] = np.exp(raw)
        out[key] = duan(y, model.predict(a), model.predict(b))
    weights = np.abs(base.coef_)+.02
    adaptive = Lasso(alpha=.001, max_iter=7000).fit(a*weights, y)
    out['ALASSO'] = duan(y, adaptive.predict(a*weights), adaptive.predict(b*weights))
    out['GROUP'] = grouped(a, b, y, groups)
    out['SGROUP'] = grouped(a, b, y, groups, True)
    # Training-only dynamic regression on the first eight principal factors.
    proj = PCA(n_components=8, svd_solver='full').fit(a)
    load = np.c_[np.ones(n), proj.transform(a)]
    mu = np.r_[np.mean(y[:10]), np.zeros(8)]
    var = np.eye(9)*.1
    fitted = []
    for t, row in enumerate(load):
        var = .5*(var+var.T)+np.eye(9)*.00008
        gain = var@row/(.55+row@var@row)
        fitted.append(row@mu)
        mu += gain*(y[t]-row@mu)
        var -= np.outer(gain, row@var)
    out['TVP'] = duan(y, np.asarray(fitted), mu[0]+proj.transform(b)@mu[1:])
    require(set(out) == set(ML), 'ML_ROSTER')
    return out, dict(ridge=penalty, folds=log, columns=p, target='log_rv')


def classify(data, tr, q, actual):
    frame = data.x
    block = np.log(frame.history_block)
    simple = pd.DataFrame(dict(previous=block, week=np.log(frame.har_week),
                              month=np.log(frame.har_month), day=np.log(frame.har_day)))
    inverse = simple.subtract(block, axis=0).drop(columns=['previous'])
    vi = pd.DataFrame(dict(iv=np.log(frame.term_var), basis=np.log(frame.term_var)-block,
                          vix_curvature=frame.term_curve, skew=frame.implied_skew,
                          vvix=frame.implied_vvix, lag=np.log(frame.har_month)-block))
    require(len(actual) == len(tr) and set(actual) == {0., 1.}, 'DIRECTION_TRAIN')
    out = {'CLIM': np.full(len(q), (actual.sum()+1.)/(len(tr)+2.))}
    A = frame[column_set(data, ALL)]
    local = frame[column_set(data, CORE+RV_BLOCKS+SPECTRA)]
    base = LogisticRegression(C=.35, max_iter=5000, random_state=SEED)
    methods = {'LOGIT': (base, simple),
        'D_EN': (LogisticRegression(solver='saga', C=.06, l1_ratio=.4,
                                    random_state=SEED, max_iter=4500, tol=.0005), A),
        'D_RF': (RandomForestClassifier(n_estimators=90, min_samples_leaf=10, max_features=.45,
                                         max_depth=7, n_jobs=1, random_state=SEED), A),
        'D_HAR': (clone(base), pd.concat([inverse, frame[column_set(data, ('jumps', 'regimes'))]], axis=1)),
        'D_IV': (clone(base), vi),
        'D_LOC': (LogisticRegression(C=.025, max_iter=5000, random_state=SEED), local),
        'D_KNN': (KNeighborsClassifier(n_neighbors=min(41, len(tr)), n_jobs=1), A)}
    for k in ('XGB', 'LGB', 'CAT'):
        methods['D_'+k] = (tree_booster('class', k), A)
    for k, (model, x) in methods.items():
        a, b = standard(x, tr, q)
        model.fit(a, actual.astype(int))
        out[k] = model.predict_proba(b)[:, 1]
    require(set(out) == set(CLS), 'CLASS_ROSTER')
    return out


def fit_block(panel, data, training, start, end, left=0):
    """Only mature targets are receivable. Feature-only queries may include later rows."""
    key = data.key
    h = HORIZONS[key]
    cut = start-1
    require(len(training) == start and training.index.equals(data.x.index[:start])
            and training.index.max().year <= 2024 and end <= len(data.x), 'TRAIN_LABELS_ONLY')
    tr = guarded_fit(training, start, h, left)
    q = np.arange(start, end)
    y = training.target.to_numpy()[tr]
    require((y > 0).all() and np.isfinite(y).all(), 'TARGET_POSITIVE')
    log = dict(first_train=int(tr.min()), last_train=int(tr.max()), train_n=len(tr),
               outcome_max=training.end.iloc[tr].max(), decision_first=panel.calendar.open.iloc[start],
               start=start, end=end, left=left, horizon=key,
               last_filter_observation=training.index[cut-1], embargo=training.index[cut])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        warnings.filterwarnings('ignore', 'X does not have valid feature names', UserWarning)
        numerical = har(data, panel, tr, q, left, cut, y)
        numerical.update(ablations(data, tr, q, y))
        learned, log['nested'] = machine(data, tr, q, y)
        numerical.update(learned)
        sign = classify(data, tr, q, training.actual.to_numpy()[tr])
        filtered, log['conditional'] = filters(data, left, cut, start, end, h)
        numerical.update(filtered)
        log['warnings'] = sorted(set((r.category.__name__+': '+str(r.message))[:175] for r in caught))
        require(not any(issubclass(r.category, ConvergenceWarning) for r in caught), 'ML_CONVERGENCE')
    dates = data.x.index[q]
    require(set(numerical) == set(RAW_LEVEL) and set(sign) == set(RAW_SIGN), 'FIXED_ROSTER')
    mean = pd.DataFrame(numerical, index=dates)[RAW_LEVEL]
    prob = pd.DataFrame(sign, index=dates)[RAW_SIGN]
    # The positive floor is training-only and applies to unconstrained linear extrapolations.
    lower = float(np.quantile(y, .01)*.20)
    linear = [k for k in mean if k in HAR_NAMES or k.startswith('M_')]
    log['floor'] = lower
    log['limited'] = (mean[linear] < lower).sum().to_dict()
    mean.loc[:, linear] = mean[linear].clip(lower=lower)
    usable = mean.PERSIST.notna()
    mean, prob = mean.where(usable, np.nan, axis=0), prob.where(usable, np.nan, axis=0)
    require(np.isfinite(mean[usable]).all().all() and (mean[usable] > 0.).all().all(), 'FINITE_VARIANCE')
    require(np.isfinite(prob[usable]).all().all() and ((prob[usable] >= 0.) & (prob[usable] <= 1.)).all().all(),
            'FINITE_PROBABILITY')
    return mean, prob, log
