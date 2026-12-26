"""Six frozen comparators from M1. Price and I60 are separate prediction tasks."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

from scripts import d24_core as core, d24_levels as levels
from scripts import d24_features, d24_open, d24_roll, rv2_bank, vol_models as v
from scripts.vol_features import design
from scripts.vol_measure import labels, make_panel
from scripts.vol_study import FOLDS
from scripts.shadow_seed import PRICES, RISKS
from us500.core import ONE, require
from us500.models import forecast
from us500.walk import Sample

DAY = pd.Timedelta(hours=24)
RVAR = ('XGB_variance', 'R2_BASE_variance')


def prefix(tape, issue):
    """M1 timestamps denote interval starts. End of bar must have passed."""
    require(issue.tz is not None and tape.index.is_unique and
            tape.index.is_monotonic_increasing, 'TAPE_TIME')
    out = tape.iloc[:tape.index.searchsorted(issue.floor('min'), side='left')]
    require(len(out) and out.index[-1]+ONE <= issue, 'NO_CLOSED_MINUTE')
    return out


def price_frame(tape, calendar, side):
    require(side in ('open', 'close'), 'PRICE_SIDE')
    x, stamps, _, native, _ = d24_features.generate(tape, calendar, side)
    if side == 'open':
        x = d24_open.align_morning(tape, calendar, stamps, x)
    y = native.y.copy()
    y['issue'], y['pre'] = stamps.issue, stamps.ref
    y['age_min'], y['anchor'] = stamps.age_min, stamps.anchor
    require((y.issue == calendar[side]-DAY).all() and (y.issue < y.open_ts).all() and
            (y.anchor.isna() | (y.anchor <= y.issue)).all(), 'INPUT_AFTER_ISSUE')
    return Sample(x, y, native.terminal)


def price_series(data, specs, side):
    """Original cross-fitted offsets through 2025, then one expanding fit per session.

    No use of the two targets on the prediction row. In particular the actual
    opening price is never supplied to either of the 24-hour price heads.
    """
    require(side in ('open', 'close') and tuple(specs) == PRICES, 'PRICE_ROSTER')
    d = data
    first = d.ix.searchsorted(core.FIRST)
    require(0 < first < len(d.ix), 'PRICE_PERIOD')
    head = levels.Head(d)
    prior = np.column_stack([d.simulate(s, limit='2025-12-31') for s in specs.values()])
    errors = head.residuals()
    observed = d.labels & np.isin(d.sign, [-1., 1.])
    usable = observed & np.isfinite(errors).all(1) & (d.ix.year >= 2022)
    offsets = levels.Correction(len(PRICES))
    out = []
    for i in range(first, len(d.ix)):
        stop = core.boundary(d, 'daily', i)
        train = np.flatnonzero(observed[:stop])
        require(len(train) >= 60 and train[-1]+1 < i and
                d.end_ts[train].max() < d.issue[i], 'PRICE_EMBARGO')
        q = np.array([i])
        scores = np.array([forecast(*d.frame(s, train, q))[0] for s in specs.values()])
        require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), 'SCORE')
        prior[i] = scores
        offsets.update(stop, prior, errors, usable)
        gap, magnitude = head.base(train, q)
        op, cl = levels.pair(head.h[q], gap, magnitude, scores[None, :], offsets.terms())
        values = (op if side == 'open' else cl)[0]
        part = dict(origin=d.y.issue.iloc[i], anchor=d.y.anchor.iloc[i], ref=head.h[i],
                    age=d.y.age_min.iloc[i], trained=d.y.end_ts.iloc[train[-1]], train_n=len(train))
        part.update(zip(PRICES, values, strict=True))
        part.update(zip((k+'_score' for k in PRICES), scores, strict=True))
        out.append(part)
    z = pd.DataFrame(out, index=d.ix[first:]).add_suffix('_'+side)
    require((z['trained_'+side] < z['origin_'+side]).all(), 'PRICE_TRAINED_LATE')
    return z


def prices(tape, calendar, specs, side):
    return price_series(price_frame(tape, calendar, side), specs, side)


def vol_panel(tape, calendar):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return make_panel(tape, calendar)


def schedule_fits(ix):
    """The original 6 semiannual folds, 2025 replay, then monthly updates."""
    edges = [int(ix.searchsorted(d)) for d in [*FOLDS, '2025-01']]
    monthly = ix[ix.year >= 2026].to_period('M').unique()
    edges.extend(int(ix.searchsorted(m.start_time)) for m in monthly)
    edges.append(len(ix))
    require(len(monthly) > 0 and min(np.diff(edges)) > 0, 'RV_PERIODS')
    return zip(edges[:-1], edges[1:], strict=True)


def estimates(x, base, y, t, q):
    """Exactly the two regressions used by D24. No extra competing models."""
    log_rv = np.log(y.target.to_numpy()[t])
    a, b = v.standard(x, t, q)
    model = v.tree_booster('regression', 'XGB').fit(a, log_rv)
    xgb = v.duan(log_rv, model.predict(a), model.predict(b))
    simple = rv2_bank.project(base, log_rv, t, q)[0]
    return np.column_stack([xgb, simple])


def volatility(panel, ext):
    """Level forecasts and calibrated direction relative to the prior second hour.

    Estimates are made from features and matured targets only. Retrospective
    labels and their validity flags are attached for auditing, not inference.
    """
    truth = labels(panel, 'I60')
    idx = truth.index
    require(idx.equals(ext.index), 'EXTERNAL_DATES')
    d = design(panel, ext, 'I60')
    x = d.x[v.column_set(d, v.ALL)]
    base, _, ref, _ = rv2_bank.covariates(panel, ext, 'I60')
    np.testing.assert_allclose(ref, truth.previous, equal_nan=True)
    opening = d.x.clock_now_rv
    levels_out = pd.DataFrame(np.nan, index=idx, columns=RVAR)
    rows = []
    for i, j in schedule_fits(idx):
        y = d24_roll.mature(truth, i, 1)
        t = v.guarded_fit(y, i, 1)
        q = np.arange(i, j)
        index = idx[q]
        past = y.end.iloc[t].max()
        require(t[-1]+1 < i and past < truth.issue.iloc[i], 'RV_EMBARGO')
        forecasts = pd.DataFrame(estimates(x, base, y, t, q), index=index, columns=RVAR)
        forecasts = forecasts.where(ref.iloc[q].gt(0), np.nan, axis=0)
        levels_out.iloc[q] = forecasts.to_numpy()
        train = idx[:i][y.eligible & levels_out.iloc[:i].notna().all(axis=1)]
        if len(train) >= 30:
            require(y.end.loc[train].max() < y.issue.iloc[-1], 'RV_RESIDUAL_LEAK')
            p = d24_roll.distribution(levels_out.loc[train], y.target.loc[train], forecasts, ref.iloc[q])
        else:
            p = forecasts * np.nan
        p.columns = RISKS[:2]
        u = t[opening.iloc[t].gt(0).to_numpy()]
        mult = float(np.median(y.target.iloc[u]/opening.iloc[u]))
        op = opening.iloc[q]
        p['OPEN_RATIO'] = (op*mult > ref.iloc[q]).astype(float).where((op > 0) & ref.iloc[q].gt(0))
        part = p.join(forecasts).assign(rv_trained=past, rv_train_n=len(t),
            rv_calibration_n=len(train), rv_month=idx[i], multiplier=mult, first_rv=op)
        rows.append(part)
    z = truth.join(pd.concat(rows))
    z['first_m1'] = panel.opening.m1_ok
    z['first_m5'] = panel.opening.endpoint_ok
    z['previous_m1'] = panel.hour.m1_ok.shift().eq(True)
    z['asof_cboe'] = ext.asof_cboe
    z['vix_eod'] = ext.VIX
    z['first_return'] = panel.opening.ret
    z['first_mark'] = np.exp(panel.opening.close/100)
    z['first_open'] = np.exp(panel.opening.overnight_start/100)
    z['first_spread'] = panel.opening.end_spread
    z['common'] = z.eligible & z[list(RISKS)].notna().all(axis=1)
    z['common_strict'] = z.common & z.complete
    for name in RISKS:
        z[name+'_ok'] = (z[name].ge(.5) == z.actual).astype(float).where(z.eligible & z[name].notna())
    z['input_ready'] = (z.first_m1 & z.previous_m1 & z.asof_cboe.eq(idx.to_series().shift()) &
                        z.vix_eod.gt(0) & z.first_rv.gt(0) & z.previous.gt(0))
    require((z.rv_trained.isna() | (z.rv_trained < z.issue)).all(), 'RV_PROVENANCE')
    return z


def reconcile(registered, price, vol):
    """Raise on a mismatch. This is post-prediction verification, never fitting."""
    p = price.loc[registered.index]
    v0 = vol.loc[registered.index]
    numeric = {}
    for key in registered:
        col = (p if key in p else v0)[key]
        ref = registered[key]
        if pd.api.types.is_float_dtype(ref):
            np.testing.assert_allclose(col, ref, rtol=2e-8, atol=2e-9, equal_nan=True, err_msg=key)
            numeric[key] = float((col-ref).abs().max())
            if key in RISKS or '_score_' in key:
                require(col.ge(.5).equals(ref.ge(.5)), 'SIGN_DIFFERENCE_'+key)
        else:
            pd.testing.assert_series_equal(col, ref, check_exact=True, check_freq=False, check_names=False)
    return numeric
