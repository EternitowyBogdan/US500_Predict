"""Common-mask losses. Units and denominators stay explicit in both report and SQL."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from us500.core import require
from scripts.vol_pool import qlike
from scripts.vol_spec import LEVEL, SIGN

PERIODS = ['both', '2025', '2026']


def subsets(actual, horizon):
    ready = actual.eligible.to_numpy(bool)
    for yr in PERIODS:
        mask = ready.copy()
        if yr != 'both':
            mask &= actual.index.year == int(yr)
        yield yr, mask
    yield 'complete', ready & actual.complete.to_numpy(bool)
    # First feasible origin, then advance by H. Do not select the best residue class.
    for title, step in [('forward_disjoint', horizon), ('both_disjoint', 2*horizon)]:
        keep = np.zeros(len(ready), bool)
        nxt = 0
        for j in np.flatnonzero(ready):
            if j >= nxt:
                keep[j] = True
                nxt = j+step
        yield title, keep


def divide(num, den):
    x, y = np.broadcast_arrays(np.asarray(num, dtype=float), np.asarray(den, dtype=float))
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y != 0)


def calibrate(y, p, k=10):
    buckets = np.minimum(k-1, (k*p).astype(int))
    n = len(y)
    ece = np.zeros(p.shape[1])
    out = []
    for j in range(k):
        use = buckets == j
        mass = use.sum(0)
        actual = (y[:, None]*use).sum(0)
        forecast = (p*use).sum(0)
        ece += np.abs(actual-forecast)/n
        out.append(pd.DataFrame(dict(bin=j, lower=j/k, upper=(j+1)/k, n=mass, observed=divide(actual, mass),
                                     average=divide(forecast, mass)), index=SIGN))
    return ece, pd.concat(out).rename_axis('id').reset_index()


def classification(y, p):
    truth = np.asarray(y, dtype=int)
    require(np.isin(truth, [0, 1]).all() and len(y) == len(p) and len(y) > 0 and
            np.isfinite(p).all() and np.min(p) >= 0. and np.max(p) <= 1., 'BINARY_SUPPORT')
    n = len(y)
    up = truth == 1
    npos, nneg = up.sum(), (~up).sum()
    pred = p >= .5
    tp = pred[up].sum(0)
    fp = pred[~up].sum(0)
    tn, fn = nneg-fp, npos-tp
    tpr, tnr = divide(tp, npos), divide(tn, nneg)
    denom = np.sqrt((tp+fp).astype(float)*(tp+fn)*(tn+fp)*(tn+fn))
    ranks = rankdata(p, method='average', axis=0)
    auc = divide(ranks[up].sum(0)-npos*(npos+1)/2., npos*nneg)
    brier = ((truth[:, None]-p)**2).mean(0)
    z = np.clip(p, 1.e-10, 1.-1.e-10)
    lg = -np.where(up[:, None], np.log(z), np.log1p(-z)).mean(0)
    # Defined as zero for the F1 of an absent predicted class with actual positives.
    return dict(n=n, growth=int(npos), falling=int(nneg), prevalence=npos/n, coverage=1.,
        hits=tp+tn, accuracy=(tp+tn)/n, mandatory=int(np.ceil(.75*n)), predicted_up=pred.mean(0),
        tp=tp, fp=fp, tn=tn, fn=fn, sensitivity=tpr, specificity=tnr, balanced=.5*(tpr+tnr),
        mcc=divide(tp*tn-fp*fn, denom), precision=divide(tp, tp+fp), f1=divide(2*tp, 2*tp+fp+fn),
        auc=auc, brier=brier, log_loss=lg, bias=p.mean(0)-npos/n)


def pinball(observation, pred, tau):
    error = observation-pred
    return np.maximum(tau*error, (tau-1.)*error)


def regression(y, f, bounds, baseline):
    require(f.shape[0] == len(y) and np.isfinite(f).all() and np.min(f) > 0. and
            np.isfinite(y).all() and np.min(y) > 0., 'POSITIVE_VARIANCE_REQUIRED')
    a = y[:, None]
    z = .5*np.log(a)
    err = .5*np.log(f)-z
    mse = (err**2).mean(0)
    q = qlike(a, f)
    low, med, hi = bounds
    require(all(b.shape == f.shape and np.isfinite(b).all() for b in bounds) and
            (low <= med).all() and (med <= hi).all(), 'INTERVAL_ORDER')
    loss = [pinball(z, v, t).mean(0) for t, v in zip((.05, .5, .95), bounds, strict=True)]
    return dict(n=len(y), coverage=1., qlike=q.mean(0),
        mae_log=np.abs(err).mean(0), rmse_log=np.sqrt(mse), mae_sigma=np.abs(np.sqrt(f)-np.sqrt(a)).mean(0),
        rmse_sigma=np.sqrt(((np.sqrt(f)-np.sqrt(a))**2).mean(0)),
        r2_train=1.-divide(mse, ((z-baseline)**2).mean()),
        r2_persist=1.-divide(mse, mse[LEVEL.index('PERSIST')]), r2_har=1.-divide(mse, mse[LEVEL.index('HAR')]),
        q05_loss=loss[0], median_loss=loss[1], q95_loss=loss[2], pinball=np.mean(loss, axis=0),
        interval_hit=((z >= low) & (z <= hi)).mean(0), interval_width=(hi-low).mean(0),
        bias_log=err.mean(0))


def score(y, forecasts, selection, prior, scheduled):
    n = len(y)
    for k in ('level', 'prob', 'q05', 'q50', 'q95'):
        require(forecasts[k].index.equals(y.index) and forecasts[k].notna().all().all(), 'EQUAL_COVERAGE')
    p = forecasts['prob'][SIGN].to_numpy()
    f = forecasts['level'][LEVEL].to_numpy()
    ci = [forecasts[k][LEVEL].to_numpy() for k in ('q05', 'q50', 'q95')]
    c = classification(y.actual.to_numpy(), p)
    ece, bins = calibrate(y.actual.to_numpy(), p)
    d = pd.DataFrame(c, index=SIGN)
    d['ece'] = ece
    d['brier_skill'] = 1.-divide(d.brier, d.at['CLIM', 'brier'])
    d['selected'] = d.index == selection['direction']
    d['gain_logit'] = d.accuracy-d.at['LOGIT', 'accuracy']
    d['rank'] = d.accuracy.rank(ascending=False, method='min').astype(int)
    d['rank_ba'] = d.balanced.rank(ascending=False, method='min')
    l = pd.DataFrame(regression(y.target.to_numpy(), f, ci, prior), index=LEVEL)
    l['selected'] = l.index == selection['level']
    l['rank'] = l.qlike.rank(method='min').astype(int)
    l['gain_har'] = 1.-divide(l.qlike, l.at['HAR', 'qlike'])
    l['gain_vix'] = 1.-divide(l.qlike, l.at['VIX', 'qlike'])
    for a in (l, d):
        a['scheduled'] = scheduled
        a['calendar_coverage'] = n/scheduled
    z = .5*np.log(y.target.to_numpy())
    split = forecasts['interval']
    conformal = []
    for name in ('', 'adaptive_'):
        lower = split[name+'lower'].to_numpy()
        upper = split[name+'upper'].to_numpy()
        require(np.isfinite(lower+upper).all() and np.all(lower <= upper), 'CONFORMAL')
        conformal.append(dict(n=n, calibration='fixed' if not name else 'adaptive_training',
                              coverage=((z >= lower) & (z <= upper)).mean(), width=np.mean(upper-lower)))
    return (l.rename_axis('id').reset_index(), d.rename_axis('id').reset_index(),
            bins, pd.DataFrame(conformal))
