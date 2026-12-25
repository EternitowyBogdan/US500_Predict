"""Small independent checks. No external market observations or broker configuration."""
from decimal import Decimal
import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from sklearn.metrics import (roc_auc_score, f1_score, matthews_corrcoef, balanced_accuracy_score)
from scripts.vol_sources import validate_external, CBOE, EVENTS, RATES
from scripts.vol_measure import make_panel, measure, kernel, scales, parzen, labels, HORIZONS
from scripts.vol_features import design, previous_windows, network
from scripts.vol_conditional import fit_arch, recursion, realized_garch, sv, midas, heavy, rough
from scripts.vol_models import standard, guarded_fit, nested
from scripts.vol_pool import qlike, simplex, weights, conformal, combine
from scripts.vol_spec import LEVEL, SIGN, RAW_LEVEL, RAW_SIGN, PARAMS
from scripts.vol_tests import stationary_weights, multiple, dm_gw, confidence_set, spa
from scripts.vol_scores import subsets, pinball, classification
from scripts.vol_study import limited, POLICY
from scripts.vol_verify import scalar_rv
from us500.core import schedule, ONE


def artificial():
    c = schedule('2024-06-25', '2024-07-12')
    times = pd.date_range(c.open.iloc[0]-400*ONE, c.close.iloc[-1], freq='min', tz='UTC')
    rng = np.random.default_rng(42)
    values = np.exp(rng.normal(0., .0002, size=len(times)).cumsum())*100.
    v = pd.DataFrame({'b_open': values-.05, 'a_open': values+.05,
                      'b_close': values-.05, 'a_close': values+.05}, index=times)
    return c, v


def markets(idx):
    rng = np.random.default_rng(423)
    lag = idx.to_series().shift()
    e = pd.DataFrame({c: 20.*np.exp(.01*rng.normal(size=len(idx))) for c in CBOE}, index=idx)
    e.iloc[0, :] = np.nan
    e['asof_cboe'] = lag
    for tag in EVENTS:
        e['asof_'+tag] = lag
    e['asof_rates'] = lag
    for k in RATES:
        e['Y'+k] = np.where(lag.notna(), 4., np.nan)
    return e


def test_measure_manual_rv_and_semivariance():
    # 12 exact returns, switching between 100 and 101.
    a = np.repeat(np.array([[100., 101.]*6+[100.]]), 5, axis=1)[:, :61]
    d, q = measure(a, np.ones_like(a))
    step = np.log(101/100)*100.
    assert d.at[0, 'rv'] == pytest.approx(12*step**2)
    assert d.at[0, 'rv'] == pytest.approx(d.at[0, 'up']+d.at[0, 'down'])
    assert d.at[0, 'down'] == pytest.approx(6*step**2)
    assert d.at[0, 'bpv'] == pytest.approx(np.pi*.5*12*step**2)
    assert q.shape == (1, 12)
    replay = scalar_rv([Decimal(int(t)) for t in a[0, ::5]])
    assert replay == pytest.approx(d.at[0, 'rv'])


def test_missing_endpoint_never_replaced_or_forward_filled():
    c, tape = artificial()
    full = make_panel(tape, c)
    t = c.open.iloc[4]
    no_internal = make_panel(tape.drop(t+2*ONE), c)
    no_close = make_panel(tape.drop(t+4*ONE), c)
    assert not no_internal.daily.m1_ok.iloc[4]
    assert no_internal.daily.rv.iloc[4] == pytest.approx(full.daily.rv.iloc[4])
    assert np.isnan(no_close.daily.rv.iloc[4])
    a = labels(no_close, 'D1')
    assert not a.eligible.iloc[4] and not a.eligible.iloc[5] and a.eligible.iloc[6]
    assert scalar_rv([Decimal(1), None, Decimal(2)]) != 0.


def test_short_session_and_intraday_exact():
    c, tape = artificial()
    f = make_panel(tape, c)
    d = pd.Timestamp('2024-07-03')
    assert f.daily.at[d, 'minutes'] == 210 and f.daily.at[d, 'points'] == 210
    assert np.isfinite(f.bars[c.index.get_loc(d)]).sum() == 42
    a = labels(f, 'I60')
    assert a.at[d, 'issue'] == c.at[d, 'open']+60*ONE
    assert a.at[d, 'end'] == c.at[d, 'open']+120*ONE
    assert pd.Timestamp('2024-07-04') not in a.index
    assert a.loc['2024-07-05', 'previous'] == pytest.approx(a.at[d, 'target'])


def test_past_and_future_blocks_at_boundary():
    c, tape = artificial()
    q = make_panel(tape, c)
    y = labels(q, 'D5')
    assert y.previous.iloc[5] == pytest.approx(q.daily.rv.iloc[:5].mean())
    assert y.target.iloc[5] == pytest.approx(q.daily.rv.iloc[5:10].mean())
    assert y.end.iloc[5] == q.calendar.close.iloc[9]
    assert y.target.iloc[-4:].isna().all()
    assert y.eligible.iloc[:5].sum() == 0


@pytest.mark.parametrize('key', HORIZONS)
def test_future_minute_changes_no_feature_at_issue(key):
    c, tape = artificial()
    ext = markets(c.index)
    i = 9
    cutoff = c.open.iloc[i]+(60 if key == 'I60' else -5)*ONE
    past = design(make_panel(tape, c), ext, key)
    tape.loc[tape.index >= cutoff] *= 2.
    e2 = ext.copy()
    e2.loc[c.index[i+1]:, 'VIX'] = 9999.
    second = design(make_panel(tape, c), e2, key)
    pd.testing.assert_frame_equal(past.x.iloc[:i+1], second.x.iloc[:i+1], check_exact=True)


def test_asof_reject_today_and_vix1d_before_live():
    idx = pd.bdate_range('2024-01-03', periods=10)
    d = markets(idx)
    validate_external(d, idx)
    d.loc[idx[3], 'asof_CPI'] = idx[3]
    with pytest.raises(ValueError, match='NON_CAUSAL'):
        validate_external(d, idx)
    ix = pd.bdate_range('2022-10-03', periods=10)
    d = markets(ix)
    with pytest.raises(ValueError, match='BACKFILLED'):
        validate_external(d, ix)


def test_network_correlation_prefix_and_no_wrap():
    idx = pd.bdate_range('2024-01-03', periods=100)
    z = markets(idx)
    a, b = network(z), network(z.iloc[:80])
    for key in a:
        np.testing.assert_allclose(a[key][:80], b[key], equal_nan=True)
    assert 0 < a['connected'][-1] < 1 and np.isnan(a['connected'][:65]).all()
    np.testing.assert_allclose(previous_windows([1., 2., 3.], 2), [[np.nan, np.nan], [np.nan, 1.], [1., 2.]])


def test_parzen_kernel_and_scales():
    assert parzen(0.) == 1 and parzen(.5) == .25 and parzen(1.) == 0
    q = np.array([[1., 2., -2.]])
    assert kernel(q, 1)[0] == pytest.approx(9.+2*.25*(2.-4.))
    z = np.arange(61, dtype=float)[None, :]
    sub, ts, ms = scales(z)
    assert sub[0] == pytest.approx(56*5)
    assert ts[0] > 0 and ms[0] > 0
    z[:, 14] = np.nan
    assert all(np.isnan(x[0]) for x in scales(z))


def test_nested_temporal_embargo_and_feature_scaler():
    idx = pd.bdate_range('2022-01-03', periods=220)
    y = pd.DataFrame({'end': idx.to_series().shift(-19)+pd.Timedelta(hours=18),
                      'issue': idx+pd.Timedelta(hours=10), 'actual': 1., 'eligible': True,
                      'target': 1., 'observed': 1., 'complete': True}, index=idx)
    v = limited(y, 205, 20)
    tr = guarded_fit(v, 205, 20)
    assert v.actual.iloc[-20:].isna().all() and tr[-1] == 184
    assert v.end.iloc[tr].max() < v.issue.iloc[-1]
    a = np.arange(220, dtype=float)[:, None]
    _, grid = nested(a, tr, np.ones(len(tr)), 20)
    assert len(grid) == 2 and all(r['train_end']+1 < r['valid_start'] for r in grid)
    first, _ = standard(a, tr, np.arange(205, 220))
    a[185:] *= 10000.
    second, _ = standard(a, tr, np.arange(205, 220))
    np.testing.assert_array_equal(first, second)
    with pytest.raises(ValueError, match='TRAINING_YEARS'):
        limited(y.set_axis(idx+pd.DateOffset(years=3)), 210, 20)


@pytest.mark.parametrize('key', ['G11', 'GJR', 'GT', 'EGARCH', 'MIDAD', 'APARCH', 'FIGARCH'])
def test_arch_forecast_uses_only_previous_returns(key):
    r = np.random.default_rng(42).standard_normal(370)
    orig, meta = fit_arch(r, 315, 316, 370, 5, key)
    r[322:] *= 100.
    later, other = fit_arch(r, 315, 316, 345, 5, key)
    assert meta == other
    np.testing.assert_allclose(orig[:7], later[:7], rtol=1.e-10, atol=1.e-10)


def test_conditional_recurrence_and_causal_changes():
    np.testing.assert_allclose(recursion(np.array([1., 2., 4.]), .1, .6, 1.), [1., 1.7, 3.12])
    rng = np.random.default_rng(99)
    m = np.exp(rng.normal(size=210))
    r = np.sqrt(m)*rng.normal(size=210)
    r2, m2 = r.copy(), m.copy()
    r2[198:], m2[198:] = 123., .001
    for func, args, alt in [(realized_garch, (r, m), (r2, m2)), (sv, (m,), (m2,)),
                            (heavy, (r, m), (r2, m2)), (rough, (m,), (m2,))]:
        a, coeff = func(*args, 180, 5)
        b, coeff2 = func(*alt, 180, 5)
        np.testing.assert_allclose(coeff, coeff2)
        np.testing.assert_allclose(a[:199], b[:199])
        assert (a > 0).all()


def test_calibration_and_conformal_on_synthetic_training():
    rng = np.random.default_rng(23)
    x = pd.bdate_range('2023-01-03', periods=80)
    pred = np.exp(rng.normal(size=len(x)))
    y = pred*np.exp(rng.normal(size=len(x)))
    c, info = conformal(pred, y, np.array([1., 2.]))
    assert (c['lower'] <= c['upper']).all() and info['n'] == len(x)
    assert abs(c['lower'][0]+c['upper'][0]) < 1.e-10
    a = rng.uniform(.2, 1., size=(80, 5))
    w, _ = weights(a, y, np.log(pred))
    for value in w.values():
        assert value.sum() == pytest.approx(1.) and value.min() >= 0.
    np.testing.assert_allclose(simplex(np.array([2., 1., 0.])), [1., 0., 0.])


def test_probability_consistency_and_no_query_outcomes():
    rng = np.random.default_rng(2)
    a = pd.bdate_range('2023-01-03', periods=80)
    b = pd.bdate_range('2025-01-02', periods=10)
    def frame(i, cols):
        return pd.DataFrame(rng.uniform(.25, .75, (len(i), len(cols))), index=i, columns=cols)
    train = pd.DataFrame(dict(actual=[0, 1]*40, target=rng.uniform(.25, .75, len(a)),
                          eligible=True, end=a.tz_localize('UTC')), index=a)
    mean, prob = frame(a, RAW_LEVEL), frame(a, RAW_SIGN)
    query, direct = frame(b, RAW_LEVEL), frame(b, RAW_SIGN)
    query.iloc[0] = np.nan
    direct.iloc[0] = np.nan
    results, details = combine(mean, prob, train, query, direct)
    assert list(results['prob']) == SIGN and list(results['level']) == LEVEL
    assert details['calibration_n'] == len(train)
    assert results['prob'].iloc[0].isna().all()
    assert results['prob'].iloc[1:].ge(0.).all().all() and results['prob'].iloc[1:].le(1.).all().all()
    train.iloc[-1, train.columns.get_loc('end')] = pd.Timestamp('2026-01-01', tz='UTC')
    with pytest.raises(ValueError, match='POOL_CLOCK'):
        combine(mean, prob, train, query, direct)


def test_independent_scoring_reference_and_ties():
    y = np.array([1., 0., 1., 0., 1., 1., 0.])
    p = np.array([.8, .9, .8, .5, .2, .5, .1])
    score = classification(y, p[:, None])
    assert score['auc'][0] == pytest.approx(roc_auc_score(y, p))
    assert score['f1'][0] == pytest.approx(f1_score(y, p >= .5))
    assert score['mcc'][0] == pytest.approx(matthews_corrcoef(y, p >= .5))
    assert score['balanced'][0] == pytest.approx(balanced_accuracy_score(y, p >= .5))
    assert score['brier'][0] == pytest.approx(((y-p)**2).mean())
    assert qlike(1., 1.) == 0. and qlike(2., 1.) == pytest.approx(1.-np.log(2.))
    assert pinball(1., 3., .75) == pytest.approx(.5)
    assert classification(y, np.ones((len(y), 1)))['auc'][0] == .5


def test_overlaps_do_not_inflate_counts():
    d = pd.DataFrame(dict(eligible=True, complete=True), index=pd.bdate_range('2025-03-03', periods=105))
    m = dict(subsets(d, 20))
    assert m['both_disjoint'].sum() == 3 and m['forward_disjoint'].sum() == 6
    d.iloc[0, 0] = False
    m = dict(subsets(d, 20))
    assert m['forward_disjoint'].nonzero()[0][0] == 1
    assert (np.diff(m['both_disjoint'].nonzero()[0]) >= 40).all()


def test_session_bootstrap_hac_and_false_discoveries():
    mask = np.ones(120, bool)
    mask[[4, 17, 18]] = False
    w = stationary_weights(mask, 10, draws=301)
    np.testing.assert_allclose(w.sum(1), 1.)
    assert w.shape == (301, 117)
    rng = np.random.default_rng(55)
    data = rng.standard_normal((117, 3))*.08
    data[:, 0] += .2
    data[:, 2] = 0.
    _, p, _, gw = dm_gw(data, rng.standard_normal(117), mask, 1, 9)
    assert p[0] < .01 and p[-1] == 1. and gw[-1] == 1.
    mcs, _ = confidence_set(data.mean(0), w@data)
    assert not mcs[0] and mcs.any()
    stats = spa(data.mean(0), w@data, 117)
    assert stats['spa_p'] < .05 and stats['rc_p'] < .05
    h, by = multiple([.03, .002, .33])
    np.testing.assert_allclose(h, [.06, .006, .33])
    assert (by >= 0.).all() and (by <= 1.).all()
    assert POLICY['trial_size'] == 4*(len(LEVEL)+len(SIGN))
