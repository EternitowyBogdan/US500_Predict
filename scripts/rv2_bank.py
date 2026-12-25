"""Common inputs, single-feature projections, purged splits and probability calibration."""
from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd
from scripts.rv2_arch import garch_bank
from scripts.rv2_latent import latent_bank
from scripts.rv2_risk import risk_bank
from scripts.rv2_signal import decompositions, topology
from scripts.rv2_contract import id_for, IDS, NUMBERS
from scripts.rv2_direct import project, direct
from scripts.vol_models import guarded_fit
from scripts.vol_measure import HORIZONS
from scripts.vol_study import limited
from us500.core import require


def reviewed_splits(clock, h):
    """CPCV is a training-only structural diagnostic. No estimator sees later rows in a historical fold."""
    require(clock.index.max().year <= 2024, 'CPCV_END')
    idx = np.arange(len(clock))
    # Keep a development prefix before the first of five later temporal groups.
    edges = [int(clock.index.searchsorted(s)) for s in
             ['2022-07', '2023-01', '2023-07', '2024-01', '2024-07']]+[len(idx)]
    rows = []
    for x, y in combinations(range(5), 2):
        test = np.zeros(len(idx), dtype=bool)
        ban = np.zeros_like(test)
        for k in (x, y):
            a, b = edges[k:k+2]
            test[a:b] = True
            # A label consumes [i, i+h). Remove all intersecting labels plus a one-session embargo.
            ban |= (idx+h >= a) & (idx < b+h)
        eligible = clock.eligible.to_numpy(bool) & (idx >= 22)
        keep = eligible & ~ban
        forward = idx[keep & (idx < edges[x])]
        require(len(forward) >= 38 and forward.max()+h < edges[x], 'CPCV_FORWARD')
        for k in (x, y):
            a, b = edges[k:k+2]
            require(not (keep & (idx < b) & (idx+h > a)).any(), 'CPCV_OVERLAP')
        rows.append(dict(group1=x, group2=y, train_before=len(forward), diagnostic_possible=int(keep.sum()),
                         validated=int((eligible & test).sum()), excluded=int((eligible & ban & ~test).sum()),
                         last_used=str(clock.index[forward[-1]].date()), first_test=str(clock.index[edges[x]].date()),
                         note='Structural count only. Future groups never enter a fit.'))
    require(len(rows) == 10, 'CPCV_COUNT')
    return rows


def covariates(panel, ext, key):
    """For session t every market input ends by t-1, except the observed opening hour for I60."""
    h = HORIZONS[key]
    part = panel.hour if key == 'I60' else panel.daily
    require(part.index.equals(ext.index) and (ext.asof_cboe.isna() | (ext.asof_cboe < ext.index)).all(),
            'ALIGNED_DATES')
    previous = part.rv.shift()
    reference = previous.rolling(h).mean()
    base = [np.log(previous), np.log(previous.rolling(5).mean()), np.log(previous.rolling(22).mean())]
    if h not in (1, 5, 22):
        base.append(np.log(reference))
    if key == 'I60':
        base.append(np.log(panel.opening.rv))
    shock = np.log(previous)-np.log(previous.rolling(5).mean())
    other = [part.ret.shift(), (part.ret.shift() < 0.).astype(float).where(part.ret.shift().notna()),
             (part.jump/part.rv).shift(), np.log(previous.rolling(10).mean()),
             shock, np.log(ext.VIX), np.log(ext.VIX3M/ext.VIX), np.log(ext.VVIX)]
    return np.column_stack(base), np.column_stack(other), reference, part


def filter_rows(part, left, start, end):
    """One-step filtering in observed session time. Missing values never generate observations."""
    s = part.iloc[left:end]
    mask = (s.rv.gt(0) & s.ret.notna()).to_numpy()
    cut = int(mask[:start-1-left].sum())
    logrv = np.log(s.rv.to_numpy()[mask])
    ret = s.ret.to_numpy()[mask]
    count = np.r_[0, np.cumsum(mask)[:-1]]
    require(cut >= 100 and len(count) == len(s), 'STATE_COUNT')
    out, meta = {}, {}
    for family, result in [('arch', garch_bank(ret, cut)), ('latent', latent_bank(logrv, ret, cut)),
                           ('extreme', risk_bank(logrv, ret, cut))]:
        states, receipt = result
        meta[family] = receipt
        for key, path in states.items():
            f = np.full((end, path.shape[1]), np.nan)
            use = np.flatnonzero(count > 0)
            f[use+left] = path[count[use]-1]
            out[key] = f
    return out, dict(cut=cut, last_observation=str(s.index[np.flatnonzero(mask)[cut-1]].date()), **meta)


def make_input(panel, ext, key):
    base, other, ref, part = covariates(panel, ext, key)
    decomp = decompositions(np.log(part.rv.to_numpy()))
    return dict(base=base, other=other, ref=ref, part=part, signals=decomp, external=ext)


def start_fit(data, clock, key, start, stop, left=0):
    h = HORIZONS[key]
    y = limited(clock, start, h)
    tr = guarded_fit(y, start, h, left)
    obs = np.log(y.target.to_numpy()[tr])
    require(stop > start and stop <= len(data['ref']) and y.index.equals(data['ref'].index[:start]),
            'FIT_DATES')
    query = np.arange(start, stop)
    base, other = data['base'][:stop], data['other'][:stop]
    ext = data['external'].iloc[:stop]
    part = data['part'].iloc[:stop]
    state, diag = filter_rows(part, left, start, stop)
    for k, z in data['signals'].items():
        state[k] = z[:stop]
    state[220], lap, net = topology(ext, tr)
    use = {0: project(base, obs, tr, query)}
    for no, vals in state.items():
        use[no] = project(np.column_stack([base, vals]), obs, tr, query)
    use.update(direct(base, other, np.log(part.rv.to_numpy()), ext, obs, tr, query, h, lap, start))
    require(sorted(use.keys()) == [0]+NUMBERS, 'SINGLE_FAMILY_MISSING')
    forecast = pd.DataFrame({id_for(k): use[k][0] for k in [0]+NUMBERS}, index=part.index[query])
    valid = data['ref'].iloc[query].notna()
    require(list(forecast) == IDS and np.isfinite(forecast).all().all() and (forecast > 0).all().all(),
            'R2_FINITE_LEVELS')
    forecast.loc[~valid] = np.nan
    summary = {id_for(k): v[1] for k, v in use.items()}
    return forecast, dict(n=len(tr), first=int(tr.min()), last=int(tr.max()), last_outcome=y.end.iloc[tr].max(),
            embargo=y.issue.iloc[start-1], first_query=str(part.index[start].date()), start=start, left=left,
            states=diag, methods=summary, network=net)


def distribution(hist, clock, start, h, forecast, previous):
    """Calibrate only with mature OOF training labels."""
    y = limited(clock, start, h)
    require(forecast.index.equals(previous.index) and list(hist) == list(forecast) == IDS and
            hist.index.max() < forecast.index.min() and hist.index.is_unique, 'RESIDUAL_PERIOD')
    indices = hist.index[y.loc[hist.index, 'eligible'].to_numpy()]
    sample = y.loc[indices]
    require(len(sample) >= 25 and sample.end.max() < y.issue.iloc[start-1], 'RESIDUAL_TRAIN')
    a = sample.target.to_numpy()
    rez = np.log(a[:, None])-np.log(hist.loc[indices].to_numpy())
    require(np.isfinite(rez).all(), 'RESIDUALS')
    legal = previous.gt(0)
    logf = np.log(forecast[legal].to_numpy())
    threshold = np.log(previous[legal].to_numpy()[:, None])-logf
    pos = np.column_stack([np.searchsorted(np.sort(r), threshold[:, j], side='right')
                           for j, r in enumerate(rez.T)])
    prob = (1.+len(indices)-pos)/(len(indices)+2.)
    def pack(x):
        return pd.DataFrame(x, index=forecast.index[legal], columns=IDS).reindex(forecast.index)
    levels = dict(level=forecast, prob=pack(prob))
    quantiles = np.quantile(rez, [.05, .50, .95], axis=0)
    for q, bound in zip(['q05', 'q50', 'q95'], quantiles, strict=True):
        levels[q] = pack(.5*(logf+bound))
    return levels, dict(n=len(indices), end=sample.end.max(), quantiles=quantiles)

