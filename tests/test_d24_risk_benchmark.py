"""Causal inputs and matched volatility comparisons do not infer price direction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import d24_bridge as bridge, d24_matched as paired, d24_roll, d24_vol as rv


def test_last_risk_forecast_is_not_forward_filled():
    index = pd.date_range('2026-03-02',periods=3)
    p = pd.DataFrame({'alpha':[.2,np.nan,.8]},index=index)
    t = pd.Series(index.tz_localize('UTC')+pd.Timedelta('15h'),index=index)
    cut = pd.Series([t.iloc[0]-pd.Timedelta('1ms'),t.iloc[0],t.iloc[1]+pd.Timedelta('5min')],index=index)
    actual,used = bridge.previous_issues(p,t,cut)
    assert pd.isna(used.iloc[0]) and pd.isna(actual.iloc[0,0])
    assert used.iloc[1]==t.iloc[0] and actual.iloc[1,0]==.2
    assert used.iloc[2]==t.iloc[1] and pd.isna(actual.iloc[2,0])
    with pytest.raises(ValueError,match='VARIANCE_CLOCK'):
        bridge.previous_issues(p,t[::-1],cut)


def test_incomplete_bridge_signal_means_abstention():
    rng = np.random.default_rng(2026)
    a = rng.random((220,3))
    b = rng.random((220,3))
    y = np.sign(rng.normal(size=220))
    b[-1,0]=np.nan
    a[:120,1]=np.nan
    t = np.arange(210)
    q = np.arange(210,220)
    p = bridge.classify(a,b,y,t,q)
    assert np.isnan(p[-1,0]) and np.isnan(p[:,1]).all()
    assert np.isfinite(p[:,2]).all()
    y[210:] *= -1
    np.testing.assert_array_equal(p,bridge.classify(a,b,y,t,q))


@pytest.mark.parametrize('h',[1,5,20])
def test_overlaps_never_mature_in_training(h):
    index = pd.bdate_range('2025-03-04',periods=200)
    t = pd.DataFrame(index=index)
    t['issue'] = index.tz_localize('UTC')+pd.Timedelta('13h')
    t['end'] = t.issue.shift(1-h)+pd.Timedelta('5h')
    t['target'] = t['observed'] = t['actual'] = 1.
    t['eligible'] = t['complete'] = True
    v = d24_roll.mature(t,120,h)
    assert len(v)==120 and v.eligible.sum()==120-h
    assert v.actual.tail(h).isna().all() and v.end.tail(h).isna().all()
    assert v.end.max()<t.issue.iloc[119]
    t.loc[t.index[120-h-1],'end'] = t.issue.iloc[119]
    with pytest.raises(ValueError,match='OVERLAPPING_OUTCOMES'):
        d24_roll.mature(t,120,h)


@pytest.fixture
def comparison():
    idx = pd.bdate_range('2026-01-02',periods=130)
    t = pd.DataFrame(index=idx)
    t['previous'] = 2.
    t['issue'] = idx.tz_localize('UTC')+pd.Timedelta('15h')
    t['end'] = t.issue+pd.Timedelta('60min')
    t['actual'] = np.arange(130)%2
    t['target'] = t.actual+1.5
    t['eligible'] = True
    t['complete'] = True
    t.loc[idx[3],'eligible']=False
    t.loc[idx[11],'complete']=False
    probs = pd.DataFrame(dict(XGB=.2+.6*t.actual,R2_BASE=np.zeros(len(t))),index=idx)
    levels = pd.DataFrame(dict(XGB=t.target),index=idx)
    ratio = (1.-t.actual).astype(float)
    ratio.iloc[22]=np.nan
    return t,probs,levels,ratio


def test_rv_metrics_count_eligible_and_missing_separately(comparison):
    t,p,l,_ = comparison
    p.loc[t.index[6],'R2_BASE']=np.nan
    f = rv.score(t,p,l).set_index('id')
    assert f.loc['XGB','hits']==f.loc['XGB','n']==129
    assert f.loc['XGB','brier']==pytest.approx(.04)
    assert f.loc['XGB','balanced']==1.
    assert f.loc['XGB','qlike']==pytest.approx(0.)
    assert f.loc['XGB','variance_both5']==129
    assert f.loc['R2_BASE','emitted']==128
    assert np.isnan(f.loc['R2_BASE','variance_both5'])
    assert np.isnan(f.loc['R2_BASE','qlike'])


def test_matched_reference_excludes_no_data_and_shared_previous(comparison):
    t,p,l,ratio = comparison
    f = rv.control_table(t,p,ratio)
    assert f.common.sum()==128 and f.common_strict.sum()==127
    assert np.isnan(f.OPEN_RATIO_ok.iloc[22])
    m = paired.disjoint(f)
    assert (f.common[m]).all() and not (m[:-1]&m[1:]).any()
    assert len(np.flatnonzero(m))==65
    scores,bins,pairs = paired.panel_report(f,f.common,'common')
    assert scores.hits.tolist()==[128,64,0]
    assert np.isnan(scores.brier.iloc[-1])
    assert set(bins.id)=={'XGB','R2_BASE'} and bins.n.sum()==256
    assert pairs.xgb_only.tolist()==[64,128] and pairs.control_only.eq(0).all()


def test_three_controls_same_sample_and_joint_limits(comparison):
    t,p,l,ratio = comparison
    frame = rv.control_table(t,p,ratio)
    z = paired.paired(frame,'common',reps=100,blocks=(5,10))
    assert len(z)==8 and z.n.eq(128).all() and z.n_calendar.eq(130).all()
    assert z[z.test=='accuracy'].score.eq(100.).all()
    assert z[z.test=='vs_R2_BASE'].score.eq(50.).all()
    assert z.passes.all()
    frame.loc[frame.index[20],'XGB_ok']=np.nan
    with pytest.raises(ValueError,match='MATCH_SCORE'):
        paired.paired(frame,reps=10)


def test_block_bootstrap_safeguards():
    with pytest.raises(ValueError,match='CLASSES_FOR_PAIRED_TEST'):
        paired.four([10,0,0,10,9,10])
