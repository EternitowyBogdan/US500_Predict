"""Synthetic-only tests for chronology, missing data and Markov/wavelet calculations."""
import numpy as np
import pandas as pd
import pytest
import pywt

from scripts.mw_features import (ONE, at_ends, lagged, endpoints, design, Inputs, discrete, duration_code,
                                 convolve, pyramid, cwt)
from scripts.mw_models import (IDS, TITLES, GROUPS, CHAIN, counts, chain_score, forward, hidden,
                               membership, lag_codes, posterior, transform, build, statistics,
                               second_stage, issue)
from scripts.mw_study import select, compare_design, PROTOCOL


def tape():
    times = pd.date_range('2024-01-03 14:00', periods=35, freq='min', tz='UTC')
    x = np.arange(len(times), dtype=float)
    return pd.DataFrame({'b_close': 100.+x, 'a_close': 101.+x}, index=times)


def test_midpoint_exact_boundary_and_hole():
    a = tape()
    end = pd.DatetimeIndex(['2024-01-03 14:25'], tz='UTC')
    v, spread, grid = at_ends(a, end, 3)
    np.testing.assert_array_equal(v[0], [109.5, 114.5, 119.5, 124.5])
    assert grid[0, -1] == (end[0]-ONE).value
    assert spread[0, 0] == pytest.approx(10000/109.5)
    b = a.drop(a.index[14])
    b.loc[end[0]:, 'a_close'] = 1.e8
    w = at_ends(b, end, 3)[0]
    assert np.isnan(w[0, 1]) and w[0, 2] == v[0, 2] and w[0, -1] == v[0, -1]
    assert np.isnan(np.diff(w)).sum() == 2


def test_last_five_minutes_are_never_visible():
    a = tape()
    idx = pd.DatetimeIndex(['2024-01-03'])
    s = pd.DataFrame(dict(open=[a.index[30]], close=[a.index[30]+390*ONE]), index=idx)
    before = endpoints(a, s)
    a.loc[a.index[25]:] *= 1000
    after = endpoints(a, s)
    np.testing.assert_equal(before.r, after.r)
    assert np.isnan(before.previous).all()
    assert before.quality.last_m5_end_utc.iloc[0] == a.index[25]


def test_daily_lags_have_no_current_observation():
    x = np.array([4., np.nan, 2., 3., 0.])
    w = lagged(x, 3)
    np.testing.assert_equal(w[-1], [np.nan, 2., 3.])
    assert np.isnan(w[0]).all() and w[1, -1] == 4.


def test_haar_and_db2_match_unpadded_interior():
    x = np.arange(32.).reshape(1, -1)
    for name in ('haar', 'db2', 'db4'):
        a, b = pywt.dwt(x[0], name, mode='zero')
        detail, approx = pyramid(x, name, 1, True)
        pad = pywt.Wavelet(name).dec_len//2-1
        np.testing.assert_allclose(detail[0], b[pad:len(b)-pad], atol=1e-12)
        np.testing.assert_allclose(approx[0], a[pad:len(a)-pad], atol=1e-12)


def test_filter_no_wrap_no_gap_interpolation():
    x = np.arange(16.).reshape(1, -1)
    x[0, 2] = np.nan
    w = convolve(x, [1., -1.])
    assert w.shape == (1, 15) and np.isnan(w).sum() == 2
    assert w[0, 0] == 1 and np.isnan(w[0, 1:3]).all()
    assert np.isfinite(w[0, 3:]).all()
    np.testing.assert_allclose(convolve(x, [1., -1.], 2)[0, -4:], 2.)


@pytest.mark.parametrize('name', ['gaus1', 'mexh', 'cmor1.5-1.0'])
def test_cwt_constant_is_zero(name):
    for band in cwt(np.ones((4, 128)), name):
        assert np.isfinite(band).all()
        assert np.abs(band).max() < 1e-10


def test_markov_order_and_age_break_at_gap():
    x = np.array([[1, 1, 0, -1, 0, 0, 0, 1]])
    assert counts(x, 2, 1).sum() == 5
    assert counts(x, 2, 2).sum() == 3
    assert counts(x, 2, 3).sum() == 1
    np.testing.assert_equal(duration_code(x)[0], [3, 4, 0, -1, 0, 1, 2, 3])
    np.testing.assert_equal(lag_codes(x[0], 2, 2), [-1, -1, 6, -1, -1, -1, 0, 1])
    np.testing.assert_equal(discrete(np.array([-2., 0., 1., np.nan]), [0., 1.]), [0, 1, 2, -1])
    with pytest.raises(ValueError, match='ALPHABET'):
        counts(x*2, 2, 1)


def test_markov_class_conditioning():
    rng = np.random.default_rng(16)
    labels = rng.integers(0, 2, 100)
    z = np.where(labels[:, None] == 1, np.arange(20) % 2, np.zeros(20)).astype(int)
    z = np.vstack([z, np.arange(20) % 2, np.zeros(20, int), np.full(20, -1)])
    q = chain_score(counts(z, 2, 1), np.arange(100), labels, np.array([100, 101, 102]))
    assert q[0] > .8 and q[1] < .2 and np.isnan(q[2])


def test_smoothed_emissions_pool_rare_states():
    states = membership(np.array([0, 1, 1, 0, 1, 2, -1]), 3)
    p = posterior(states, np.arange(4), np.array([0, 1, 1, 0]), np.array([4, 5, 6]), 2)
    assert p[0] == .75 and p[1] == .5 and np.isnan(p[2])


def test_hidden_filter_by_hand():
    p = forward(np.array([[.9, .1], [.2, .8]]), np.array([[.8, .2], [.4, .6]]), np.array([.5, .5]))
    np.testing.assert_allclose(p[0], [.9, .1])
    assert p[1, 0] == pytest.approx((.76*.2)/(.76*.2+.24*.8))


def test_hmm_training_and_posterior_prefix_invariance():
    x = np.random.default_rng(2020).normal(size=(180, 5))
    a, mat = hidden(x, 99, 3, 3., steps=5)
    x[130:] *= -20.
    b, matrix = hidden(x, 99, 3, 3., steps=5)
    np.testing.assert_allclose(a[:130], b[:130], atol=1e-13)
    np.testing.assert_equal(mat, matrix)
    np.testing.assert_allclose(a.sum(1), 1.)
    np.testing.assert_allclose(mat.sum(1), 1.)
    assert np.max(abs(a[130:]-b[130:])) > .01



def sample(n, seed=72):
    r = np.random.default_rng(seed)
    ix = pd.bdate_range('2020-01-02', periods=n)
    return Inputs(ix, r.normal(size=(n, 128)), r.uniform(.4, 1.1, size=(n, 128)),
                  r.normal(size=(n, 129)), r.normal(size=(n, 64)), r.normal(size=(n, 64)),
                  pd.DataFrame({'n': 1}, index=ix))


def test_feature_set_prefix_and_study_counts():
    a = sample(45)
    b = Inputs(a.index[:30], a.r[:30], a.spread[:30], a.pre[:30],
               a.previous[:30], a.rolls[:30], a.quality.iloc[:30])
    report = compare_design(design(b), design(a))
    assert report['feature_columns'] > 320 and report['chains'] >= 10
    assert len(IDS) == len(set(IDS)) == len(set(TITLES.values())) == 48
    assert all(sum(k.startswith(g) for k in IDS) == 16 for g in GROUPS)
    assert PROTOCOL['family_size'] == 4*(3834+len(IDS))


def test_all_48_scores_ignore_future_data():
    raw = sample(326)
    rng = np.random.default_rng(42)
    history = rng.uniform(.25, .75, size=(300, 32))
    y = rng.choice([-1., 1.], 300)
    def forecast():
        x = design(raw)
        fold = build(x, statistics(x), 300, 326)
        return issue(fold, y, history)[0]
    a = forecast()
    for obs in (raw.r, raw.spread, raw.rolls, raw.previous):
        obs[310:] *= 100.
    b = forecast()
    assert a.shape == (25, 48) and np.isfinite(a).all()
    np.testing.assert_allclose(a[:9], b[:9], atol=1e-12, rtol=0.)
    assert np.abs(a[9:]-b[9:]).max() > .001


def test_reject_future_labels_and_unsupported_years():
    a = design(sample(326))
    f = build(a, statistics(a), 300, 326)
    with pytest.raises(ValueError, match='TRAIN_TARGETS_ONLY'):
        issue(f, np.ones(301), np.ones((300, 32)))
    with pytest.raises(ValueError, match='META_CUTOFF'):
        second_stage(np.ones((11, 32)), np.ones((301, 32)), np.ones(300), 300)
    with pytest.raises(ValueError, match='SELECTION_YEARS'):
        select(np.ones(6), np.ones((6, 48)), np.array([2023]*2+[2024]*2+[2025]*2))


def test_standardization_uses_only_training_observations():
    x = np.arange(600., dtype=float).reshape(200, 3)
    x[10, 0] = np.nan
    x[:100, 2] = 4.
    z = transform(x, 100)
    x[150:] *= 1000
    assert z.shape == (200, 2)
    assert z[10, 0] == 0.
    np.testing.assert_equal(z[:150], transform(x, 100)[:150])


def test_select_only_uses_fixed_utility_and_family():
    y = np.resize([-1., 1.], 200)
    p = np.ones((len(y), len(IDS)))
    p[:, 2] = np.where(y < 0, .1, .9)
    p[:, 33] = np.nan
    z = select(y, p, np.repeat([2023, 2024], 100))
    assert z['choice'] == IDS[2] and z['by_family']['M'] == IDS[2]
    assert z['by_family']['X'] != IDS[33]



def test_mw_abstention_is_a_miss_and_costs_coverage():
    from scripts.mw_evaluate import scan, CONTROL_IDS
    ix = pd.bdate_range('2025-01-02', periods=100)
    y = pd.Series(np.tile([1., -1.], 50), index=ix)
    c = pd.DataFrame(1., index=ix, columns=CONTROL_IDS)
    p = pd.DataFrame({'a': (y > 0).astype(float), 'b': 1.})
    p.iloc[0:20, 0] = np.nan
    w = scan(p, y, c, np.arange(100), np.ones(100, bool), 'b', 500)
    assert w.at['a', 'hits'] == 80 and w.at['a', 'coverage'] == .8
    assert w.at['a', 'n'] == 100 and w.at['a', 'acc'] == .8
    assert w.at['a', 'balanced'] == .8 and w.at['a', 'selective'] == 1.
    assert w.at['b', 'selected'] and not w.at['a', 'selected']
    np.testing.assert_allclose(w.p_adjusted, np.minimum(1., 500*w.p_joint))


def test_mw_database_recounts_flat_and_missing_days(tmp_path):
    import json
    from scripts.mw_evaluate import database, TARGETS
    ix = pd.to_datetime(['2025-01-02', '2025-01-03', '2026-01-02', '2026-01-05'])
    y = pd.DataFrame({k: [1., np.nan, -1., 0.] for k in ('oc','t15','t60','t240')}, index=ix)
    y.to_parquet(tmp_path/'independent.parquet')
    f = tmp_path/'predictions'
    f.mkdir()
    out = tmp_path/'results'
    out.mkdir()
    rows = []
    for key in TARGETS:
        frame = pd.DataFrame({name: [.5, .99, np.nan, .05] for name in IDS}, index=ix)
        frame.to_parquet(f/(key+'.parquet'))
        for p, n, hits, abstain in [('both', 3, 1, 1), ('2025', 1, 1, 0), ('2026', 2, 0, 1)]:
            for name in IDS:
                rows.append(dict(horizon=key, id=name, period=p, n=n, hits=hits,
                                 acc=hits/n, abstain=abstain, selected=name == IDS[0]))
    pd.DataFrame(rows).to_parquet(out/'scores.parquet')
    for t in ('families', 'joint', 'controls', 'accounts', 'weekly', 'books_base', 'books_stress', 'reference'):
        pd.DataFrame({'sample':[1]}).to_parquet(out/(t+'.parquet'))
    database(tmp_path, tmp_path, out)
    summary = json.loads((out/'database_audit.json').read_text())
    assert summary['summaries'] == 3*4*len(IDS) and summary['differences'] == 0


def test_prior_threshold_is_frozen_and_has_an_embargo():
    from scripts.mw_balance import cuts, TARGETS
    ix = pd.bdate_range('2024-12-26', periods=4)
    v = pd.DataFrame({k: [1., 1., -1., np.nan] for k in TARGETS}, index=ix)
    assert cuts(v)['full'] == dict(threshold=.6, train_n=3, positives=2)
    with pytest.raises(ValueError, match='PAST_ONLY'):
        cuts(v.fillna(1.))
    with pytest.raises(ValueError, match='PAST_ONLY'):
        cuts(v.set_axis(pd.bdate_range('2025-01-02', periods=4)))


def test_margin_keeps_unknowns_and_exact_equality():
    from scripts.mw_balance import margin_sign
    np.testing.assert_equal(margin_sign(np.array([.56, .57, .59, np.nan]), .57), [-1, 1, 1, 0])
    with pytest.raises(ValueError, match='CUT'):
        margin_sign(np.array([.5]), 1.)


def test_prior_sensitivity_does_not_inflate_coverage_or_modify_scores():
    from scripts.mw_balance import summary
    x = pd.DataFrame({'a': [.53, .59, .50, .47, np.nan]*8})
    before = x.copy()
    y = np.array([1., 1., -1., -1., 1.]*8)
    strict = np.tile([True, True, True, True, False], 8)
    stats = summary(x, y, np.ones(40), .55, np.arange(40), strict)
    assert stats.at[0, 'base_hits'] == stats.at[0, 'hits'] == 24
    assert stats.at[0, 'strict_n'] == 32 and stats.at[0, 'changed'] == 16
    assert stats.at[0, 'recall_up'] == pytest.approx(1/3)
    assert stats.at[0, 'recall_down'] == 1.
    pd.testing.assert_frame_equal(x, before)


def test_mw_cli_requires_intact_base_and_new_folders(tmp_path):
    from scripts.mw_pipeline import commands
    inp, b, d, out = [tmp_path/f for f in ('inputs', 'base', 'mw', 'report')]
    with pytest.raises(FileNotFoundError, match='PRYWATNY'):
        commands(inp, b, d, out)
    (inp/'quotes').mkdir(parents=True)
    (inp/'legacy_slots.json').touch()
    b.mkdir()
    with pytest.raises(FileNotFoundError, match='BAZOWE'):
        commands(inp, b, d, out)
    for name in ('frozen.json', 'independent.parquet', 'audit_cash.json', 'replay.json', 'US500.json'):
        (b/name).touch()
    steps = commands(inp, b, d, out)
    assert [opts[0] for _, opts in steps[:3]] == ['train', 'freeze', 'predict']
    assert [name for name, _ in steps[3:]] == ['mw_evaluate', 'mw_balance', 'mw_view']
    for a, z in [(d, d), (b, out), (d, d/'x'), (inp/'run', out), (d, b/'report')]:
        with pytest.raises(FileExistsError):
            commands(inp, b, a, z)


def test_mw_view_is_self_contained_and_unpopulated():
    from scripts.mw_view import template, family_catalogue
    src = template()
    assert src.count('__FIXED_PAYLOAD__') == 1 and '__STUDY_EXTENSION__' not in src
    assert 'connect-src \'none\'' in src and '<script src' not in src.lower()
    assert 'http://' not in src.lower() and 'https://' not in src.lower()
    ix = family_catalogue()
    assert list(ix.id) == IDS and list(ix.groupby('family').size()) == [16, 16, 16]
    assert ix.title.nunique() == len(IDS)
