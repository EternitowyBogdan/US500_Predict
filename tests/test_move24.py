"""Synthetic arithmetic, independent clock boundaries, error denominators and coverage."""
from __future__ import annotations

import gzip
import re
import numpy as np
import pandas as pd
import pytest

from scripts import move24 as m, check24, d24_wire, sigma24, compare_rv, fit_rv
from us500.core import schedule


@pytest.mark.parametrize('d,f,verdict,amp',[
    (38.,40.,'OK',True), (42.,40.,'OK',True),
    (-38.,-40.,'OK',True), (-42.,-40.,'OK',True),
    (-42.000001,-40.,'DIRECTION_ONLY',False), (42.,-40.,'MISS',True),
    (40.,38.,'DIRECTION_ONLY',False), (0.,0.,'OK',True),
    (1.e-10,0.,'MISS',False), (0.,1.e-10,'MISS',False),
    (np.nan,2.,'UNAVAILABLE',False), (10.,np.nan,'ABSTAIN',False),
    (np.nan,np.nan,'UNAVAILABLE',False), (-.12,-.1,'DIRECTION_ONLY',False),
    (-.1,-.1,'OK',True)])
def test_change_boundaries(d,f,verdict,amp):
    raw = m.score_change([d],[f])
    assert m.status(raw)[0]==verdict
    assert raw['magnitude'][0]==amp
    if np.isfinite(d+f) and f!=0:
        assert raw['rel_error'][0]==pytest.approx(100.*abs(f-d)/abs(f))
    else:
        assert np.isnan(raw['rel_error'][0])


def panel():
    days = pd.DataFrame(dict(o=[100.]*6,c=[138.,61.,100.,99.,np.nan,100.]),
                        index=pd.bdate_range('2026-03-05',periods=6))
    days['open_ts'] = days.index.tz_localize('America/New_York').tz_convert('UTC')+pd.Timedelta('9h30min')
    days['end_ts'] = days.open_ts+pd.Timedelta('6h30min')
    for k,j in [('o','open_ts'),('c','end_ts')]:
        days['issue_'+k] = days[j]-pd.Timedelta('24h')
        days['ref_'+k] = 100.
    a = np.array([100.,110.,100.,np.nan,100.,100.])
    b = np.array([140.,70.,100.,np.nan,105.,101.])
    return m.Panel(days,['demo','zero'],np.c_[a,days.o],np.c_[b,days.o])


def test_summary_and_sql_use_only_valid_errors():
    p = panel()
    z = p.values()
    s = m.summary(p.ids,p.days.index,z)
    row = s.iloc[0]
    assert (row.ok,row.n,row.paired,row.abstain,row.unavailable)==(3,5,4,1,1)
    assert row.ok_pct==60. and row.ok_calendar_pct==50. and row.ok_paired_pct==75.
    assert row.abs_n==4 and row.relative_n==3
    assert row.abs_min==0 and row.abs_max==2. and row.abs_avg==1. and row.abs_median==1.
    assert row.abs_std==pytest.approx(np.sqrt(.5))
    assert row.relative_avg==pytest.approx((5+2.5+100)/3.)
    assert s.relative_n.iloc[1]==0 and np.isnan(s.relative_max.iloc[1])
    assert s.direction_levels.iloc[0]==2
    assert check24.independent(p,s)['rows']==12
    s.loc[0,'ok']+=1
    with pytest.raises(AssertionError):
        check24.independent(p,s)


def test_one_prediction_per_target_and_model():
    p = panel()
    d = p.series('demo')
    assert list(d.status)==['OK','OK','OK','ABSTAIN','UNAVAILABLE','MISS']
    assert list(d.cum_pct)==[100.,100.,100.,75.,75.,60.]
    assert d.issue_o.dt.hour.iloc[0]==14
    assert d.issue_o.dt.hour.iloc[-1]==13
    assert (d.issue_c<d.open_ts).all()
    assert d.o_hat.iloc[1]!=d.o.iloc[1] and d.ok.iloc[1]
    assert d.level_ok.iloc[1]==False
    assert np.isnan(d.rel_error.iloc[2])
    assert d.abs_error.iloc[-1]==1.


@pytest.mark.parametrize('field',['issue_c','issue_o'])
def test_clock_is_a_real_day_not_previous_session(field):
    p = panel()
    p.days.loc[p.days.index[2],field] -= pd.Timedelta('48h')
    with pytest.raises(ValueError,match='ENDPOINT_24H'):
        p.values()


@pytest.mark.parametrize('bad',['future','duplicates','wrong_length'])
def test_date_axis_must_match(bad):
    p = panel()
    if bad=='future':
        p.days.index+=pd.Timedelta('380D')
    elif bad=='duplicates':
        p.days.index=p.days.index.take([0,0,2,3,4,5])
    else:
        p.opening=p.opening[1:]
    with pytest.raises(ValueError,match='TEST_FRAME'):
        p.values()


def test_zero_control_has_no_relative_error():
    p = m.controls(panel())
    assert p.ids[-1]=='FLAT_MOVE'
    assert np.all(p.opening[:,1]==p.closing[:,1])
    assert np.isnan(p.values()['rel_error'][:,1]).all()


def test_trailing_hour_samples_only_13_endpoints():
    day = pd.DatetimeIndex(['2026-02-05'])
    stamp = pd.Series(pd.to_datetime(['2026-02-05 14:30'],utc=True),index=day)
    ix = pd.date_range(stamp.iloc[0]-pd.Timedelta('61min'),periods=62,freq='min')
    a = 100.*np.exp(.001*np.arange(62))
    tape = pd.DataFrame(dict(a_close=a+.01,b_close=a-.01),index=ix)
    t,x,_ = sigma24.window(tape,stamp)
    np.testing.assert_allclose(x,.5,atol=2.e-12)
    assert t.rv.iloc[0]==pytest.approx(3.)
    # An unclosed minute or non-endpoint minute is not part of any M5 return.
    for missing in [61,1]:
        a,_,_ = sigma24.window(tape.drop(ix[missing]),stamp)
        assert a.rv.iloc[0]==pytest.approx(3.)
        assert a.m1_ok.iloc[0]==(missing==61)
    for missing in [0,5,30,60]:
        a,_,_ = sigma24.window(tape.drop(ix[missing]),stamp)
        assert np.isnan(a.rv.iloc[0])


def test_availability_at_an_early_close_is_not_forged():
    d = schedule('2026-12-22','2026-12-24')
    issue = d.close-pd.Timedelta('24h')
    assert issue.iloc[-1]<d.close.iloc[-2]
    base = pd.Series([.1,.2,.3],index=d.index)
    mask = d.close.shift().le(issue)&base.shift().notna()
    assert mask.to_list()==[False,True,False]


def test_volatility_direction_without_a_level_stays_separate():
    t = pd.DataFrame(dict(previous=[1.,4.,1.],target=[4.,1.,4.],actual=[1.,0.,1.],eligible=True),
                     index=pd.bdate_range('2026-04-06',periods=3))
    p = pd.DataFrame(dict(only=[.8,.2,.8],both=[.2,.2,.2]),index=t.index)
    levels = pd.DataFrame(dict(both=[4.,1.,1.]),index=t.index)
    r = compare_rv.performance(t,p,levels,t.eligible).set_index('id')
    assert r.at['only','hits']==3 and np.isnan(r.at['only','sigma_ok'])
    assert r.at['both','hits']==1 and r.at['both','sigma_ok']==2
    assert r.at['both','class_and_level_5']==1
    assert r.at['both','sigma_abs_avg']==pytest.approx(1/3)


def test_training_dates_do_not_overlap():
    cal = schedule('2025-01-02','2026-03-06')
    y = pd.DataFrame(dict(end=cal.close,issue=cal.close-pd.Timedelta('24h'),eligible=True))
    start = int(y.index.searchsorted('2026-01-01'))
    day = y.index.get_loc('2025-12-24')
    y.loc[y.index[27],'eligible']=False
    for i in [start,day]:
        training = sigma24.train_indices(y,i,False)
        assert 27 not in training and training[-1]+1<i
        assert y.end.iloc[training].max()<y.issue.iloc[i]
    retro = sigma24.train_indices(y,start,True)
    assert retro[0]==22 and retro[-1]==len(y)-1 and start in retro


def test_calibrated_distribution_and_no_prior():
    hist = pd.DataFrame(dict(X=[1.,1.,1.]))
    y = pd.Series([.5,1.,2.])
    q = pd.DataFrame(dict(X=[1.,1.,.5]))
    result = fit_rv.posterior(hist,y,q,pd.Series([1.,np.nan,1.]))
    assert result.X.iloc[0]==pytest.approx(.4)
    assert np.isnan(result.X.iloc[1])
    assert result.X.iloc[2]==pytest.approx(.2)


def test_native_probability_and_nonnegative_states():
    rng = np.random.default_rng(42)
    a = rng.standard_normal(200)
    a[[32,174]] = np.nan
    pred = fit_rv.arch_path(a,155,1,'G11')
    assert pred.shape==(45,) and (pred>0).all()
    assert pred[174-155]==pred[175-155]


def test_offline_template_has_no_external_resources(tmp_path):
    html = tmp_path/'standalone.html'
    d24_wire.render(gzip.compress(b'{}',mtime=0),html)
    s = html.read_text(encoding='utf-8')
    unique = re.findall('<[^>]+\\sid="([A-Za-z0-9_]+)"',s)
    assert len(set(unique))==len(unique)
    assert {'sigDay','sigModel','sigCalendar','sigRank','sigAux','rvDayPicker','rvExtra','chronoBox'}<=set(unique)
    assert 'https://' not in s and 'fetch(' not in s and 'WebSocket(' not in s
