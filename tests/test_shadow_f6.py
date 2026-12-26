"""Causality, SHADOW controls, and hand-checked F6 movement calculations."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from scripts import shadow_f6 as f, shadow_guard as guard, shadow_metrics as metrics
from scripts import shadow_compute as compute
from scripts.shadow_ledger import checksum, key
from scripts.shadow_feed import Snapshot
from us500.core import ONE, schedule

DAY = pd.Timedelta(days=1)


def fixture():
    cal = schedule('2024-01-02', '2026-03-10')
    ix = cal.index
    n = len(ix)
    t = np.arange(n)
    rv = .1+.01*np.cos(t/30)
    daily = pd.DataFrame(dict(rv=rv, ret=np.sin(t), down=rv/2, jump=rv/12,
       intrarange=1.+rv, spread=rv*4, minutes=(cal.close-cal.open)/ONE), index=ix)
    panel = SimpleNamespace(calendar=cal, daily=daily)
    v = pd.DataFrame(dict(issue=cal.open+60*ONE, first_return=np.sin(t/7), first_rv=rv+.2,
        previous=.1, first_spread=1., XGB_variance=rv, XGB=.6, input_ready=True,
        rv_trained=cal.open.shift(2), first_mark=5010., first_open=4999.), index=ix)
    truth = pd.DataFrame(dict(open_ts=cal.open, end_ts=cal.close, o=5000., c=5000.+50*np.sin(t),
                              eligible=True), index=ix)
    p = pd.DataFrame(dict(origin_open=cal.open-DAY, origin_close=cal.close-DAY,
        anchor_open=cal.open-DAY, anchor_close=cal.close-DAY, trained_open=cal.close.shift(3),
        trained_close=cal.close.shift(3), ST19_1_0_open=5005., ST19_1_0_close=4995.), index=ix)
    return panel, v, truth, p.iloc[-2:]


def test_two_clocks_with_weekend_and_dst():
    panel, vol, truth, p = fixture()
    x, info = f.inputs(panel, vol, f.PRIMARY)
    assert info.loc['2026-03-09', 'xgb_at'] == pd.Timestamp('2026-03-06 15:30Z')
    assert info.loc['2026-03-09', 'issued'] == pd.Timestamp('2026-03-08 20:00Z')
    assert info.loc['2026-03-10', 'xgb_at'] == pd.Timestamp('2026-03-09 14:30Z')
    assert info.loc['2026-03-10', 'completed'] == pd.Timestamp('2026-03-09 20:00Z')
    assert x.loc['2026-03-10', 'hours_since_i60'] == 5.5
    _, late = f.inputs(panel, vol, f.UPDATE)
    assert (late.xgb_at == late.issued).all()
    assert (info.xgb_at.dropna() < vol.issue.iloc[1:]).all()


def test_no_change_from_query_labels_or_future_i60():
    panel, vol, truth, p = fixture()
    earlier = f.forecasts(panel, vol, truth, p, f.PRIMARY)
    # On a Monday the embargo also excludes Friday's outcome from the fit.
    truth.loc[p.index, ['o', 'c']] = [123., 1.e6]
    vol.loc[p.index[-1], ['XGB', 'XGB_variance', 'first_open']] = [.001, 999., 400.]
    panel.daily.loc[p.index[-1], 'rv'] = 1.e6
    later = f.forecasts(panel, vol, truth, p, f.PRIMARY)
    pd.testing.assert_frame_equal(earlier, later, check_exact=True)
    assert (earlier.sign == -1).all() and (earlier.forecast < 0).all()
    assert (earlier.opened == p.ST19_1_0_open).all()
    assert (earlier.last_label < earlier.issued).all()


def test_intraday_is_separate_and_has_no_same_day_target():
    panel, vol, truth, p = fixture()
    early = f.forecasts(panel, vol, truth, p, f.PRIMARY)
    late = f.forecasts(panel, vol, truth, p, f.UPDATE)
    assert (late.issued > early.issued).all()
    assert (late.opened == 4999.).all() and (early.opened == 5005.).all()
    assert (late.issued == vol.loc[p.index, 'issue']).all()
    truth.loc[p.index[-1], 'c'] = 100000.
    vol['target'] = 10000.
    repeated = f.forecasts(panel, vol, truth, p, f.UPDATE)
    pd.testing.assert_frame_equal(late, repeated, check_exact=True)


@pytest.mark.parametrize('bad,reason', [
    ('missing', 'MISSING_I60_INPUT'), ('future', 'FUTURE_BAR'),
    ('spread', 'SPREAD_VETO'), ('tie', 'NO_DIRECTION_OR_OPEN'), ('late', 'LATE_TRAINING_LABEL')])
def test_guard_no_fallback_to_older_signal(bad, reason):
    panel, v, y, p = fixture()
    day = p.index[-1]
    if bad == 'missing':
        v.loc[p.index[0], 'input_ready'] = False
    if bad == 'future':
        p.loc[day, 'anchor_close'] += ONE
    if bad == 'spread':
        v.loc[p.index[0], 'first_spread'] = 20.
    if bad == 'tie':
        p.loc[day, 'ST19_1_0_close'] = p.loc[day, 'ST19_1_0_open']
    if bad == 'late':
        p.loc[day, 'trained_open'] = p.loc[day, 'origin_open']
    z = f.forecasts(panel, v, y, p, f.PRIMARY)
    assert z.status.iloc[0] == 'OK'
    assert z.status.loc[day] == reason and np.isnan(z.forecast.loc[day])


def test_irregular_clock_and_purge():
    panel, v, y, p = fixture()
    v.loc[v.index[-1], 'issue'] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match='I60_CLOCK'):
        f.inputs(panel, v, f.PRIMARY)
    i = len(y)-1
    end = pd.DatetimeIndex(y.end_ts)
    t = f.training(end, end[-4], y.o.to_numpy(), i)
    assert t[-1] == i-4
    with pytest.raises(ValueError):
        f.training(end, end[25], y.o.to_numpy(), 50)


def test_separate_price_legs_and_no_correction_from_actual():
    panel, v, y, p = fixture()
    day = p.index[-1]
    row = panel.calendar.loc[day]
    def event(tag, value):
        due, _ = compute.slots(row)[tag]
        return dict(kind=tag, date=str(day.date()), state='ISSUED', last_input=due, due=due,
                    predictions={f.SIGN_SOURCE: dict(status='FORECAST', value=value, trained=due-DAY)})
    a, b = event('OPEN24', 100), event('CLOSE24', 90)
    pair = compute.joined_price(a, b, day)
    assert pair[f.SIGN_SOURCE+'_open'].iloc[0] == 100
    assert pair[f.SIGN_SOURCE+'_close'].iloc[0] == 90
    assert compute.joined_price(None, b, day) is None
    with pytest.raises(ValueError):
        compute.joined_price(a, b, day+DAY)


@pytest.mark.parametrize('pred,real,sign,green', [
    (-40., -38., 1, 1), (-40., -42., 1, 1), (-40., -42.001, 1, 0), (40., 38., 1, 1),
    (40., 42.001, 1, 0), (40., -40., 0, 0), (0., 0., 1, 1), (0., .00001, 0, 0)])
def test_green_boundaries(pred, real, sign, green):
    x = metrics.daily([real], [pred])
    assert x['correct'][0] == sign and x['green'][0] == green
    assert x['error'][0] == abs(pred-real)
    assert x['size_error'][0] == abs(abs(pred)-abs(real))


def test_absences_do_not_count_as_zero_or_hits():
    d = metrics.daily([0., np.nan, 3.], [np.nan, 1., 3.])
    assert np.isnan(d['correct'][:2]).all() and np.isnan(d['green'][:2]).all()
    assert d['green'][2] == 1.
    assert checksum(dict(a=np.nan)) == checksum(dict(a=None))


def test_paired_blocks_repeatable_and_calendar_gaps():
    a = np.ones((100, 3))
    a[:, 0] *= -1
    a[2:4, 1] = np.nan
    one = metrics.bootstrap(a, reps=200)
    pd.testing.assert_frame_equal(one, metrics.bootstrap(a, reps=200))
    assert one.passed.tolist() == [False, True, True] and (one.n == 98).all()


def test_second_hour_settlement_independent_mark():
    day = pd.Timestamp('2026-12-24')
    row = compute.calendar_for(day).iloc[-1]
    idx = pd.date_range(row.open+59*ONE, periods=61, freq='min')
    vals = np.exp(np.arange(61)/1000.)*5000
    tape = pd.DataFrame(dict(b_close=vals-.1, a_close=vals+.1), index=idx)
    def quote(t):
        return Snapshot(t, None, {}, 'audit', idx[-1]+ONE, len(t), 'TEST')
    target = compute.result(day, 'HOUR_RESULT', quote(tape), {})
    assert target['state'] == 'NO_ELIGIBLE_FORECAST'
    assert np.isclose(target['actual'], 12*.5**2, atol=1e-10)
    assert compute.result(day, 'HOUR_RESULT', quote(tape.drop(idx[5])), {}) is None
    assert not compute.result(day, 'HOUR_RESULT', quote(tape.drop(idx[6])), {})['complete']


def test_day_settlement_only_on_recorded_pair():
    day = pd.Timestamp('2026-11-27')
    row = compute.calendar_for(day).iloc[-1]
    tape = pd.DataFrame(dict(b_open=[99., 10.], a_open=[101., 12.], b_close=[101., 137.],
                             a_close=[103., 139.]), index=[row.open, row.close-ONE])
    snap = Snapshot(tape, None, {}, 'test', row.close, 2, 'TEST')
    event = {'predictions': {'F6': {'status': 'FORECAST', 'delta': 40.},
                             'A5': {'status': 'UNAVAILABLE', 'delta': None}}}
    got = compute.result(day, 'DAY_RESULT', snap, {key(day, 'CLOSE24'): {'data': event}})
    assert got['actual'] == 38. and list(got['results']) == ['F6']
    assert got['results']['F6']['green'] == 1 and got['results']['F6']['error'] == 2.
    assert got['orders'] == 0 and got['decision'] == guard.DECISION
