"""Regression checks for point-in-time window moments."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis, skew

from us500.feature import window_shape


@pytest.mark.parametrize('period', [5, 20, 63])
def test_local_moments_match_scipy_with_gaps(period):
    rng = np.random.default_rng(42)
    a = rng.standard_t(3, size=period)
    a[1] = np.nan
    assert window_shape(a, 3) == pytest.approx(skew(a, bias=False, nan_policy='omit'), abs=1e-12)
    assert window_shape(a, 4) == pytest.approx(kurtosis(a, bias=False, nan_policy='omit'), abs=1e-12)


@pytest.mark.parametrize('order', [3, 4])
def test_appending_crash_does_not_change_any_earlier_value(order):
    r = np.random.default_rng(7)
    values = np.r_[r.normal(3, 10, 50), np.nan, 1400, r.normal(4, 0.1, 200)]
    def build(x):
        return pd.Series(x).rolling(5, min_periods=4).apply(window_shape, raw=True, args=(order,))
    short = build(values)
    long = build(np.r_[values, r.normal(-1700, 400, 2000)])
    pd.testing.assert_series_equal(short, long.iloc[:len(short)], check_exact=True)


def test_constant_and_missing_windows():
    assert window_shape(np.full(6, 8.), 3) == 0.
    assert window_shape(np.full(6, 8.), 4) == -3.
    assert np.isnan(window_shape(np.array([1., np.nan, 2.]), 3))
    assert np.isnan(window_shape(np.array([1., 3., 2.]), 4))
    with pytest.raises(ValueError, match='MOMENT_ORDER'):
        window_shape(np.ones(6), 2)
