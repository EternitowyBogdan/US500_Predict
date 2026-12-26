"""Synthetic tests of time fences, daily fits and deterministic price reconstruction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import d24_core as core, d24_levels as levels, d24_source as source
from scripts import d24_resub, d24_pool, d24_wire as wire
from us500.walk import Sample
from us500.core import schedule


@pytest.fixture
def calendar():
    return schedule('2026-03-05','2026-12-24')


@pytest.mark.parametrize('day,opening,closing',[
    ('2026-03-06','14:30','21:00'),('2026-03-09','13:30','20:00'),
    ('2026-10-30','13:30','20:00'),('2026-11-02','14:30','21:00'),
    ('2026-11-27','14:30','18:00'),('2026-12-24','14:30','18:00')])
def test_24_elapsed_hours_including_dst_and_half_days(calendar,day,opening,closing):
    for k,target in [('open',opening),('close',closing)]:
        issue = source.clock(calendar,k).loc[day]
        assert issue.strftime('%H:%M') == target
        assert calendar.loc[day,k]-issue == pd.Timedelta('24h')
        assert issue < calendar.loc[day,'open']
    assert source.clock(calendar,'pre').loc[day]==calendar.open.loc[day]-pd.Timedelta('1ms')
    assert pd.Timestamp('2026-11-26') not in calendar.index


def test_last_completed_minute_and_weekend(calendar):
    days = calendar.loc[['2026-03-06','2026-03-09','2026-03-10']]
    index = pd.to_datetime(['2026-03-05 20:59Z','2026-03-05 21:00Z',
                            '2026-03-06 20:59Z','2026-03-09 19:59Z','2026-03-09 20:00Z'])
    px = np.array([3,5,7,9,100.])
    tape = pd.DataFrame({'b_close':px-1,'a_close':px+1},index=index)
    t = source.anchors(tape,days,'close')
    assert list(t.ref)==[3.,7.,9.]
    assert list(t.age_min)==[0.,47*60,0.]
    assert list(t.finished)==[0,1,2]
    assert (t.m5==t.anchor).all()
    assert t.history_end.iloc[1]==days.close.iloc[0]
    again = source.anchors(tape.iloc[:-1],days)
    pd.testing.assert_frame_equal(t,again)


def test_no_prior_bars_is_missing(calendar):
    t = calendar.iloc[:1]
    tape = pd.DataFrame({'b_close':[1.],'a_close':[2.]},index=t.open+pd.Timedelta('4min'))
    a = source.anchors(tape,t)
    assert a[['ref','m5','anchor','age_min']].isna().all().all()
    with pytest.raises(ValueError,match='UNKNOWN_CLOCK'):
        source.clock(calendar,'future')


@pytest.fixture
def sample():
    s = schedule('2021-01-04','2026-03-06')
    y = pd.DataFrame(index=s.index)
    y['issue'] = source.clock(s)
    y['end_ts'] = s.close
    y['open_ts'] = s.open
    y['ord'] = np.arange(len(s))
    y['y'] = np.where(y.ord%3==0,-1.,1.)
    y['eligible'] = True
    y['bps'] = 30*y.y
    y['pre'] = 100.+np.arange(len(s))/10
    x = pd.DataFrame({'a':np.arange(len(s))*1.},index=s.index)
    return Sample(x,y,np.ones(len(x)))


@pytest.mark.parametrize('stage', ['fixed24','fixed25','daily','monthly','fit26'])
def test_all_2026_test_days_and_cutoffs(sample,stage):
    dates = np.flatnonzero(sample.ix.year==2026)
    blocks = core.folds(sample,stage)
    assert np.array_equal(np.concatenate([q for t,q in blocks]),dates)
    for t,q in blocks:
        if stage=='fit26':
            assert np.isin(q,t).all()
        else:
            assert sample.end_ts[t].max()<sample.issue[q].min()
            assert t[-1]+1<q[0]
    if stage=='fixed24':
        assert sample.ix[blocks[0][0][-1]].year==2024
    if stage=='daily':
        assert len(blocks)==len(dates)
        assert blocks[-1][0][-1]==len(sample.ix)-3
        assert len(core.stages(sample,'daily'))==3


def test_strictly_less_than_the_issue(sample):
    k = int(sample.ix.searchsorted(core.FIRST))
    sample.issue = sample.issue.copy()
    sample.issue[k] = sample.end_ts[k-2]
    assert core.boundary(sample,'daily',k)==k-2
    with pytest.raises(ValueError,match='FIT_MODE'):
        core.boundary(sample,'forecast',k)


@pytest.mark.parametrize('stage', ['fixed24','fixed25','daily','monthly','fit26'])
def test_shorter_windows_keep_same_evaluation(sample,stage):
    a = core.folds(sample,stage)
    b = core.folds(sample,stage,6)
    assert len(a)==len(b)
    for (t,q),(t2,q2) in zip(a,b,strict=True):
        assert len(t2)<len(t)
        assert t2[-1]==t[-1]
        assert (q==q2).all()


@pytest.mark.parametrize('stage', ['fixed24','fixed25','daily','fit26'])
def test_meta_models_never_see_query_answers_forward(sample,stage):
    v = d24_pool.View(sample,stage,'close')
    if stage!='daily':
        assert np.isnan(v.sign[v.cut:]).all()
    for t,q in v.folds(0,1):
        assert np.isfinite(v.sign[t]).all()
        if stage!='fit26' or q[0]<v.cut:
            assert sample.end_ts[v.rows[t]].max()<sample.issue[v.rows[q]].min()
            assert t[-1]+1<q[0]


def test_daily_future_labels_do_not_change_trained_coefficients(sample):
    from us500.models import forecast
    t,q = core.folds(sample,'daily')[5]
    spec = dict(algo='ridge_logit',params={},id='test',seed=111)
    def predict():
        return forecast(spec,sample.mat[t],(sample.sign[t]>0.).astype(float),sample.mat[q],
                        ['a'],t,q)
    before = predict()
    sample.sign[q[0]-1:] *= -1
    sample.mat[q[0]+1:] += 1.e6
    np.testing.assert_array_equal(before,predict())


def test_calibration_updates_by_maturity():
    err = np.array([[10.,0.],[-10.,1.],[999.,-200.]])
    scores = np.array([[.2,np.nan],[.5,.9],[.7,.1]])
    mask = np.array([True,True,True])
    x = levels.Correction(2)
    x.update(2,scores,err,mask)
    np.testing.assert_allclose(x.terms()[:,:,0],[[10/129,-.5/129],[-10/129,.5/129]])
    np.testing.assert_allclose(x.terms()[:,:,1],0.)
    y = levels.Correction(2)
    y.update(1,scores,err,mask)
    y.update(2,scores,err,mask)
    np.testing.assert_array_equal(x.terms(),y.terms())
    with pytest.raises(ValueError,match='CALIBRATION_TIME'):
        x.update(1,scores,err,mask)


def test_no_observed_session_prices_are_needed_for_the_pair():
    scores = np.array([[.49,.50,np.nan]])
    a,b = levels.pair(np.array([100.]),np.array([0.]),np.array([0.]),scores,np.zeros((2,2,3)))
    assert b[0,0]<a[0,0]==100.==a[0,1]<b[0,1]
    assert np.isnan(a[0,2]) and np.isnan(b[0,2])


def test_robust_location_ignores_one_extreme():
    x = np.arange(120.)[:,None]
    y = np.full(len(x),2.)
    y[10]=1.e8
    test = levels.robust_location(x,y,np.array([[100.]]))
    assert abs(test[0]-2.)<.01
    with pytest.raises(ValueError,match='GAP_HISTORY'):
        levels.robust_location(x[:55],y[:55],x[:1])


@pytest.mark.parametrize('stage', ['daily','monthly','fixed24','fixed25','fit26'])
def test_offline_decoder_replays_each_mature_residual(sample,stage):
    rng = np.random.default_rng(16)
    n = len(sample.ix)
    dates = sample.ix[sample.ix.year==2026]
    history = pd.DataFrame(rng.random((n,4)),index=sample.ix)
    scores = history.loc[dates].to_numpy(copy=True)
    scores[::7,2]=np.nan
    prior = history.to_numpy(copy=True)
    if stage=='daily':
        prior[-len(scores):] = scores
    err = rng.normal(size=(n,2))
    clock = pd.DataFrame(dict(offset_pb=10.,mag_pb=25.,last_label=dates,n=1),index=dates)
    payload = wire.compress(sample,stage,history,scores,clock,err)
    op,cl = wire.restore(payload,4)
    for t,q in core.folds(sample,stage):
        z = levels.Correction(4)
        z.update(int(t[-1])+1,prior,err,np.ones(n,bool))
        out = q-n+len(scores)
        a,b = levels.pair(sample.y.pre.iloc[q].values,clock.offset_pb.values[out],
                          clock.mag_pb.values[out],scores[out],z.terms())
        np.testing.assert_allclose(op[out],a,rtol=0.,atol=1.e-10,equal_nan=True)
        np.testing.assert_allclose(cl[out],b,rtol=0.,atol=1.e-10,equal_nan=True)


def test_repeated_timestep_fails_for_echo_and_hidden_states():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(110,3))
    ix = np.arange(len(x))
    same = ix.copy()
    same[-1]=same[-2]
    a = d24_resub.echo_states(x,ix)
    np.testing.assert_array_equal(a[:85],d24_resub.echo_states(x[:85],ix[:85]))
    with pytest.raises(ValueError,match='NON_INCREASING'):
        d24_resub.echo_states(x,same)
    pytest.importorskip('hmmlearn')
    states = d24_resub.hidden_states(x,ix,2,13)
    np.testing.assert_allclose(states.sum(axis=1),1.)
    with pytest.raises(ValueError,match='NON_INCREASING'):
        d24_resub.hidden_states(x,same,2,13)


@pytest.mark.parametrize('algo',['esn','hidden'])
def test_fit_readout_rejects_misaligned_rows(algo):
    if algo=='hidden':
        pytest.importorskip('hmmlearn')
    rng = np.random.default_rng(95)
    n = 140
    x = rng.normal(size=(n,2))
    ti = np.arange(n)
    qi = ti[-15:]
    y = (rng.random(n)>.5).astype(float)
    spec = dict(algo=algo,params=dict(reg=.2,states=2),seed=43)
    p = d24_resub.fitted(spec,x,y,x[qi],[],ti,qi,context=(x,x[qi]))
    assert len(p)==len(qi) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    with pytest.raises(ValueError,match='FIT_INDEX'):
        d24_resub.fitted(spec,x,y,x[qi]+.01,[],ti,qi,context=(x,x[qi]))
