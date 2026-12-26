"""Independent arithmetic, eligibility, market reference and bootstrap regression tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import d24_audit as sql, d24_score as study, d24_uncertainty as boot
from scripts import d24_reference as ref, d24_wire as wire


def data_set():
    day = pd.DataFrame(dict(o=[100.,101.,100.,99.,100.,100.],
                            c=[101.,100.,100.,100.,103.,99.]),
                       index=pd.bdate_range('2026-01-05',periods=6))
    day['eligible'] = True
    day['age_min_o'] = day['age_min_c'] = [0,0,120,0,7,0]
    day['open_ts'] = day.index.tz_localize('UTC')+pd.Timedelta('14h30min')
    day['end_ts'] = day.open_ts+pd.Timedelta('6h30min')
    day['issue_o'] = day['issue_c'] = day.end_ts-pd.Timedelta('1d')
    day['ref_o'] = day['ref_c'] = 100.
    # A has one correct, one wrong-way, one exact tie, one abstention,
    # one correct direction beyond tolerance, and one complete miss.
    a = np.array([100.,100.,100.,np.nan,90.,120.])
    b = np.array([101.,101.,100.,np.nan,92.,123.])
    op = np.column_stack([a,day.o,day.o])
    cl = np.column_stack([b,day.c,day.o+1.])
    return study.Panel(day,['A','perfect','long'],op,cl)


@pytest.mark.parametrize('predicted,real,ok',[
    (100.,95.,True),(100.,105.,True),(100.,105.000000001,False),
    (100.,94.999999999,False),(-100.,-105.,True),(-100.,-95.,True),
    (-100.,-94.,False),(0.,0.,True),(0.,.01,False),
    (np.nan,95.,False),(100.,np.nan,False)])
def test_bands_are_inclusive_and_based_on_the_forecast(predicted,real,ok):
    assert bool(study.inside(real,predicted)) is ok


def test_separate_price_and_move_precision():
    d = data_set()
    obs = study.series(d,'long')
    assert obs.green.iloc[4]
    assert not obs.move_green.iloc[4]
    assert not obs.return_green.iloc[4]
    assert obs.status.iloc[4]=='OK'
    assert obs.pair_pct.iloc[4]==pytest.approx(200./101.)
    assert obs.move_error.iloc[4]==pytest.approx(-2.)


def test_one_unrounded_status_per_session():
    d = data_set()
    row = study.series(d,'A')
    assert list(row.status)==['OK','LEVELS_ONLY','OK','ABSTAIN','DIRECTION_ONLY','MISS']
    frame = study.summary(d).set_index('id')
    s = frame.loc['A']
    assert s.n==6 and s.issued==5 and s.abstain==1
    assert s.green==2 and s.green_pct==pytest.approx(100./3.)
    assert s.direction==3 and s.both5==3 and s.coverage_pct==pytest.approx(500./6.)
    assert s.flat_days==1 and s.up_days==3 and s.down_days==2
    assert s.fresh_green==1 and s.old_green==1 and s.close_24_n==4
    assert s.neither==s.dir_only==s.levels_only==1
    assert s.open_pts_avg==pytest.approx(31./5.)
    assert s.open_pts_median==1. and s.open_pts_min==0. and s.open_pts_max==20.
    assert s.open_pts_std==pytest.approx((501./5.-(31./5.)**2)**.5)
    assert s.open_pts_std_sample==pytest.approx(s.open_pts_std*(5./4.)**.5)
    assert s.open_pts_max_date==d.days.index[-1]
    assert frame.loc['perfect','green_pct']==100. and frame.loc['perfect','pair_pct_std']==0.


@pytest.mark.parametrize('defect,tag',[
    ('year','EVALUATION_PERIOD'),('duplicate','EVALUATION_PERIOD'),('unobserved','EVALUATION_PERIOD'),
    ('symbols','PAIR_AXIS'),('negative','LEVEL_RANGE'),('infinite','LEVEL_RANGE')])
def test_panel_fails_closed(defect,tag):
    p = data_set()
    if defect=='year':
        p.days.index -= pd.DateOffset(years=1)
    if defect=='duplicate':
        p.days.index = [p.days.index[1],*p.days.index[1:]]
        p.days.index = pd.DatetimeIndex(p.days.index)
    if defect=='unobserved':
        p.days.loc[p.days.index[0],'eligible'] = False
    if defect=='symbols':
        p.ids[-1]=p.ids[0]
    if defect in ('negative','infinite'):
        p.opening[1,2] = -1. if defect=='negative' else np.inf
    with pytest.raises(ValueError,match=tag):
        p.validate()


def test_independent_sql_and_export(tmp_path):
    p = data_set()
    dst = tmp_path/'proof.parquet'
    stats = sql.reconcile(p,study.summary(p),dst)
    assert stats['metrics']>=100 and stats['days']==6 and stats['models']==3
    d = pd.read_parquet(dst)
    assert len(d)==18 and d.green.sum()==stats['green']
    assert d.status.eq('ABSTAIN').sum()==1
    assert d.loc[d.id=='A','status'].tolist()==study.series(p,'A').status.tolist()


def test_independent_sql_detects_broken_green_and_prices():
    p = data_set()
    result = study.summary(p)
    result.loc[0,'green'] += 1
    with pytest.raises(AssertionError,match='green'):
        sql.reconcile(p,result)
    p.days.loc[p.days.index[0],'o'] = np.nan
    with pytest.raises(ValueError,match='UNUSABLE'):
        sql.rows(p)


def test_reference_does_not_change_forecasts():
    p = data_set()
    initial = p.opening.copy()
    extra = p.days[['o','c']].rename(columns={'o':'spx_o','c':'spx_c'})
    extra['spx_available'] = True
    extra['clean'] = True
    extra.loc[extra.index[-1],['spx_available','clean']]=False
    extra.loc[extra.index[0],'clean']=False
    extra.loc[extra.index[0],'spx_c']=99.
    v = ref.joint(p,extra).set_index('id').loc['perfect']
    assert v.common_n==5 and v.spx_ok==4 and v.cfd_ok==5
    assert v.clean_n==v.clean_spx_ok==v.clean_cfd_ok==4
    np.testing.assert_array_equal(initial,p.opening)
    with pytest.raises(ValueError,match='REFERENCE_DATES'):
        ref.joint(p,extra.iloc[:-1])


def test_changing_a_forecast_across_threshold_changes_checksum():
    p = data_set()
    original = wire.integrity(p)
    p.closing[0,0]=99.
    assert wire.integrity(p)!=original


@pytest.mark.parametrize('length',[1,5,10,20])
def test_blocks_reproducible_and_paired(length):
    w = boot.weights(51,length,100)
    assert (w.sum(1)==51).all()
    np.testing.assert_array_equal(w,boot.weights(51,length,100))
    assert not np.array_equal(w,boot.weights(51,length,100,seed=231))


def test_adjustment_handles_duplicate_strategies():
    x = np.arange(60)%3==0
    table = np.column_stack([x,x,~x,np.ones(60,bool)])
    f = boot.inference(table,['UP','HIST','A5','always'],reps=120).set_index('id')
    assert f.distinct_results.eq(3).all()
    assert f.loc['HIST','UP_delta_pp']==0. and f.loc['HIST','UP_p_max']==1.
    assert f.loc['always','UP_wins']==40 and f.loc['always','UP_losses']==0
    assert f.loc['always','UP_p_max']<=.05
    assert (f.simultaneous_hi<=100.).all() and (f.simultaneous_lo>=0.).all()
    assert boot.power(f).loc['always','UP_n80_2pp']>0


def test_prohibit_significance_of_training_set(tmp_path):
    with pytest.raises(ValueError,match='NO_INFERENCE'):
        boot.run(tmp_path,'close','fit26')
    with pytest.raises(ValueError,match='BLOCK_DIMENSIONS'):
        boot.weights(3,3,200)
    with pytest.raises(ValueError,match='BINARY_SCORE'):
        boot.inference(np.full((20,3),.4),['UP','HIST','A5'])
