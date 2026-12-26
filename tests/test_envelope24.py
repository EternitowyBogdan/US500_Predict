"""Synthetic checks of post-outcome bounds. No market samples."""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
import pytest

from scripts import envelope24 as bounds, move24


@pytest.mark.parametrize('actual,lo,hi',[
    (0.,0.,0.), (19.95,19.,21.), (-19.95,-21.,-19.), (99.75,95.,105.)])
def test_inverse_forecast_interval(actual,lo,hi):
    np.testing.assert_allclose(bounds.forecast_band(actual),[lo,hi])


def test_separate_price_weights_are_more_permissive():
    a = [[90.,110.],[75.,95.],[80.,110.],[80.,113.],[np.nan,120.]]
    b = [[100.,120.],[75.,115.],[90.,100.],[60.,100.],[np.nan,121.]]
    actual = [30.,10.,10.,20.,np.nan]
    days = pd.DataFrame(dict(o=100.,c=100.+np.array(actual)))
    r = bounds.bounds(days,a,b)
    # Row 0 has only two +10 movements, yet min opening and max closing allow +30.
    # Row 1 has a midpoint solution. Row 3 could pass only by correcting the sign.
    assert r.any_hit.tolist()==[False,False,True,False,False]
    assert r.any_size.tolist()==[False,False,True,True,False]
    assert r.convex.tolist()==[False,True,True,False,False]
    assert r.convex_by_level.tolist()==[True,True,True,True,False]
    assert bounds.aggregate(r,r.observed)['n']==4


def test_extreme_predictions_and_zero():
    days = pd.DataFrame(dict(o=[100.]*5,c=[100.,102.,95.,100.,103.]))
    a = np.array([[20.,20.],[np.nan,1.],[100,103],[100.,100.],[np.nan,np.nan]])
    b = np.array([[19.,21.],[3.,np.nan],[95,103],[100.,100.],[4,2]])
    r = bounds.bounds(days,a,b)
    assert r.convex.tolist()==[True,False,True,True,False]
    assert r.convex_by_level.tolist()==[True,True,True,True,False]
    assert r.hits.tolist()==[0,0,1,2,0]
    assert r.paired.tolist()==[True,False,True,True,False]
    assert np.isnan(r.min_error_pct.iloc[3])
    assert np.isnan(r.min_error.iloc[4])


def test_random_finite_weighted_selections_are_covered():
    rng = np.random.default_rng(202)
    o = rng.uniform(10.,200.,(101,3))
    c = rng.uniform(10.,200.,(101,3))
    days = pd.DataFrame(dict(o=120.,c=rng.uniform(40.,200.,size=len(o))))
    r = bounds.bounds(days,o,c)
    combos = [np.array(x)/4. for x in itertools.product(range(5),repeat=3) if sum(x)==4]
    delta = (days.c-days.o).to_numpy()
    for x,y in itertools.product(combos,repeat=2):
        hit = move24.score_change(delta,c@x-o@y)['ok']
        assert np.all(~hit | r.convex_by_level)
        if np.array_equal(x,y):
            assert np.all(~hit | r.convex)
    assert (r.min_f<=r.max_f).all() and (r.min_cross<=r.min_f).all()
    assert (r.max_cross>=r.max_f).all()
