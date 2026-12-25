"""Synthetic-only tests for the second catalogue cycle."""
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import toeplitz
from scripts.rv2_contract import ARCH, SV, RISK, DIRECT, IDS, POLICY, NUMBERS, registry
from scripts.rv2_arch import garch_bank, figarch_weights, frac
from scripts.rv2_latent import latent_bank, ratio_logposterior, particles, mcmc, vector_state
from scripts.rv2_risk import risk_bank, breaks, extreme_lmom, hawkes
from scripts.rv2_signal import WINDOW, NETWORK, decompositions, emd, topology, vmd
from scripts.rv2_bank import reviewed_splits, filter_rows, distribution, covariates
from scripts.rv2_flexible import mars, rules, bart
from scripts.rv2_direct import direct
from scripts.rv2_study import prefix
from scripts.rv2_evaluate import calibration, ALL_LEVEL, ALL_SIGN
from scripts.rv2_view import catalog, cards
from scripts.rv2_pipeline import commands


def example(n=240):
    g = np.random.default_rng(42)
    z = g.normal(size=n)
    r = np.exp(.5*z)*g.normal(size=n)
    return z, r


def stamps(n):
    return pd.date_range('2020-01-02', periods=n, freq='B')


def clock(n=1250):
    idx = stamps(n)
    issue = idx.tz_localize('America/New_York')+pd.Timedelta(hours=9)
    return pd.DataFrame(dict(issue=issue, end=issue+pd.Timedelta(hours=7), actual=np.ones(n),
                previous=1., target=1.2, observed=1., complete=True, eligible=True), index=idx)


def test_separate_inventory():
    assert len(registry()) == 49 and len(set(NUMBERS)) == 48
    assert len(ALL_SIGN) == len(set(ALL_SIGN)) == 213
    assert len(ALL_LEVEL) == len(set(ALL_LEVEL)) == 197
    assert POLICY['family'] == 4*(len(ALL_SIGN)+len(ALL_LEVEL))
    assert POLICY['new_trials'] == 392 and POLICY['promotion'] == 'HOLD'
    df = catalog()
    assert len(df) == 250 and set(df.no) == {str(j).zfill(3) for j in range(1, 251)}
    assert (df.cycle == 2).sum() == 49 and (df.cycle == 0).sum() == 61
    assert len(cards()) == 213 and df[df.no == '241'].status.item() == 'PROCEDURE'
    assert set(df.loc[df.cycle == 0, 'status']) == {'GATED', 'DATA_BLOCKED'}


@pytest.mark.parametrize('d', [.1, .32, .68])
def test_fractional_coefficients(d):
    product = np.convolve(frac(d, 40), frac(d, 40, False))
    np.testing.assert_allclose(product[:40], np.r_[1., np.zeros(39)], atol=1.e-12)
    coeff = figarch_weights(d, .20, .12)
    assert coeff.min() >= 0 and coeff.sum() < 1 and len(coeff) == 80


def test_garch_and_tail_prefixes():
    z, r = example()
    for wanted, run in [(ARCH, lambda n: garch_bank(r[:n], 150)), (RISK, lambda n: risk_bank(z[:n], r[:n], 150))]:
        a, b = run(240)[0], run(191)[0]
        assert set(wanted) == set(a) == set(b)
        for k in a:
            np.testing.assert_allclose(a[k][:191], b[k], rtol=1.e-11, atol=1.e-10)
    with pytest.raises(ValueError, match='GARCH_SCALE'):
        garch_bank(np.ones(240), 150)


def test_state_prefix_and_omitted_measurements():
    z, r = example()
    part = pd.DataFrame({'rv': np.exp(z), 'ret': r}, index=stamps(len(z)))
    part.iloc[185] = np.nan
    paths, fits = filter_rows(part, 0, 164, 220)
    assert set(paths) == set(ARCH+SV+RISK)
    assert fits['cut'] == 163 and fits['last_observation'] == str(part.index[162].date())
    changed = part.copy()
    changed.iloc[201:] *= 10
    after = filter_rows(changed, 0, 164, 220)[0]
    for k in paths:
        np.testing.assert_allclose(paths[k][:202], after[k][:202], equal_nan=True, atol=1.e-10)
        np.testing.assert_array_equal(paths[k][185], paths[k][186])
        assert np.isnan(paths[k][0]).all()


def test_ar_integrated_likelihood_matches_dense_matrix():
    z = example(17)[0]
    phi = .79
    for theta in [-3., .4, 2.]:
        w = 1./(1.+np.exp(-theta))
        u = 1.-w
        cov = u*np.eye(len(z))+w*toeplitz(phi**np.arange(len(z)))/(1.-phi**2)
        b = .2/w+.4/u+.5*(z@np.linalg.solve(cov, z))
        log = -3*np.log(w*u)-.5*np.linalg.slogdet(cov)[1]-(6.+.5*len(z))*np.log(b)
        result, scale = ratio_logposterior(z, phi, theta, .1, .2)
        np.testing.assert_allclose([result, scale], [log, b], rtol=1.e-11)


def test_mcmc_is_deterministic_and_positive():
    x = example(90)[0]
    a = mcmc(x, .8, .2, .5, 720, burn=15, keep=30)
    b = mcmc(x, .8, .2, .5, 720, burn=15, keep=30)
    np.testing.assert_array_equal(a, b)
    assert np.isfinite(a).all() and (np.stack(a) > 0).all()


@pytest.mark.parametrize('aux', [False, True])
def test_smc_uses_only_observations_seen(aux):
    x = example(70)[0]
    a = particles(x, .75, .12, .8, aux, 19)
    b = particles(x[:60], .75, .12, .8, aux, 19)
    np.testing.assert_array_equal(a[:60], b)
    assert (a[:, 1] > 0.).all()


def test_linear_state_updates_by_hand():
    p = vector_state([2.], [[.75]], [[.20]], [1.], .50)
    # Starting at zero, P = 1, gain = 2/3.
    np.testing.assert_allclose(p, [[1., .20+.75**2/3.]])


def test_detect_structural_means():
    arr = np.repeat([-4., 1., 5.], [80, 90, 75])
    assert breaks(arr, min_length=50) == [0, 80, 170, 245]
    with pytest.raises(ValueError, match='BP_LENGTH'):
        breaks(np.arange(20))


def test_hawkes_and_gev():
    events = np.zeros(200)
    events[[2, 6, 8, 151]] = 1.
    intensity, fit = hawkes(events, 150)
    assert intensity[151] > intensity[152] > intensity[153] > 0
    assert fit['strength'] < 1
    shape, mu, sigma = extreme_lmom(np.linspace(1., 20., 25))
    assert -1 < shape < 1 and np.isfinite(mu) and sigma > 0


def test_scales_local_windows_and_missing_data():
    x = example(45)[0]
    parts = emd(x)
    np.testing.assert_allclose(parts.sum(0), x)
    a = decompositions(x)
    x[36:] += 1.
    b = decompositions(x)
    x[34] = np.nan
    c = decompositions(x)
    for k, arr in a.items():
        assert np.isnan(arr[:WINDOW]).all() and np.isfinite(arr[WINDOW:]).all()
        np.testing.assert_allclose(arr[:37], b[k][:37], equal_nan=True)
        assert np.isnan(c[k][35:]).all()
    np.testing.assert_allclose(emd(np.arange(32.))[2], np.arange(32.))
    with pytest.raises(ValueError, match='VMD_WINDOW'):
        vmd(np.zeros((2, 26)))


def test_network_fit_and_laplacian():
    gen = np.random.default_rng(27)
    ext = pd.DataFrame(np.exp(gen.normal(size=(125, len(NETWORK)))), columns=NETWORK)
    density, lap, _ = topology(ext, np.arange(90))
    assert np.linalg.eigvalsh(lap).min() >= -1.e-9
    np.testing.assert_allclose(lap.sum(0), 0., atol=1.e-9)
    ext.iloc[105:] = 400.
    second, l2, _ = topology(ext, np.arange(90))
    np.testing.assert_array_equal(lap, l2)
    np.testing.assert_array_equal(density[:105], second[:105])
    assert (second[105:, 0] == 7).all()


@pytest.mark.parametrize('factory', [mars, rules, bart])
def test_flexible_methods_prefix(factory):
    gen = np.random.default_rng(52)
    x = gen.normal(size=(180, 9))
    y = gen.normal(size=150)+np.abs(x[:150, 0])
    a, _ = factory(x[:150], x[150:], y)
    b, _ = factory(x[:150], x[150:162], y)
    np.testing.assert_allclose(a[:162], b, atol=1.e-10)


def test_all_direct_forecasts_invariant_to_future():
    g = np.random.default_rng(283)
    a = g.normal(size=(235, 4))
    b = g.normal(size=(235, 8))
    rv = g.normal(size=235)
    ext = pd.DataFrame(np.exp(g.normal(size=(235, 9))), columns=['VIX', 'VIX3M', *NETWORK])
    tr = np.arange(22, 185)
    def run():
        return direct(a, b, rv, ext, rv[tr], tr, np.arange(190, 235), 5, np.eye(7), 190)
    left = run()
    rv[207:] += 10.
    ext.iloc[208:] = 50.
    a[208:] *= -5.
    right = run()
    assert set(left) == set(DIRECT)
    for k in left:
        np.testing.assert_allclose(left[k][0][:18], right[k][0][:18], rtol=1.e-9, atol=1.e-10, err_msg=str(k))


def test_calibration_excludes_embargo_and_unavailable_prior():
    t = clock(220)
    y = pd.DataFrame(np.ones((100, len(IDS))), index=t.index[100:200], columns=IDS)
    test = pd.DataFrame(np.ones((20, len(IDS))), index=t.index[200:], columns=IDS)
    previous = pd.Series(1., index=test.index)
    previous.iloc[3] = np.nan
    a, receipt = distribution(y, t, 200, 5, test, previous)
    assert receipt['n'] == 95 and a['prob'].iloc[3].isna().all()
    t.iloc[195:, t.columns.get_loc('target')] = 160.
    b, _ = distribution(y, t, 200, 5, test, previous)
    assert prefix(a, b) == 5*20*len(IDS)
    b['prob'].iloc[0, 0] = 0.
    with pytest.raises(AssertionError):
        prefix(a, b)


@pytest.mark.parametrize('h', [1, 5, 20])
def test_purged_combinations(h):
    rows = reviewed_splits(clock(), h)
    assert len(rows) == 10 and all(r['train_before'] < r['diagnostic_possible'] for r in rows[:-1])
    assert all(r['last_used'] < r['first_test'] and r['validated'] > 0 for r in rows)
    f = clock(1300)
    f.index = f.index+pd.Timedelta(days=365)
    with pytest.raises(ValueError, match='CPCV_END'):
        reviewed_splits(f, h)


def test_calibration_buckets_exact_limits():
    y = np.array([0., 1., 1.])
    p = np.tile(y[:, None], (1, len(ALL_SIGN)))
    ece, frame = calibration(y, p)
    assert not ece.any() and (frame.groupby('id').n.sum() == 3).all()
    assert (frame[frame.bin == 9].observed == 1.).all()


def test_pipeline_fixed_order_and_new_dirs(tmp_path):
    a, b, c, d = [tmp_path/k for k in ('inputs', 'first', 'second', 'report')]
    with pytest.raises(FileNotFoundError):
        commands(a, b, c, d)
    (a/'quotes').mkdir(parents=True)
    for f in (a/'rv/provenance.json', b/'tape/data.json', b/'study/scored.json', b/'study/issued.json',
              b/'diagnostic/diagnostics.json'):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    plan = commands(a, b, c, d)
    assert [opts[0] for _, opts in plan[:3]] == ['train', 'freeze', 'predict']
    assert [name for name, _ in plan[-2:]] == ['rv2_evaluate', 'rv2_view']
    for path in (a, b, a/'insert', b/'replace', d, d/'child'):
        with pytest.raises(FileExistsError):
            commands(a, b, path, d)
    with pytest.raises(ValueError):
        commands(a, b, c, d, 0)

