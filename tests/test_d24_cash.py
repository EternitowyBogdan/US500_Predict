"""Control series, absolute 24-hour endpoints and unavailable rolling windows."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from scripts import d24_cash as cash, d24_roll as roll
from scripts import vol_pool, rv2_bank


def make_sources(path):
    (path/'SPX_history.csv').write_text('DATE,SPX\n01/02/2026,98\n01/04/2026,98\n'
            '01/05/2026,104\n01/06/2026,103\n',encoding='utf-8')
    (path/'sp500_fred.csv').write_text('observation_date,SP500\n2026-01-02,98\n'
            '2026-01-05,104\n',encoding='utf-8')
    return pd.bdate_range('2026-01-02',periods=3)


def test_control_excludes_weekend_and_does_not_fill(tmp_path):
    idx = make_sources(tmp_path)
    s,meta = cash.closes(tmp_path,idx)
    assert list(s)==[98,104,103] and meta['verified']==2
    assert meta['excluded']==['2026-01-04']
    with pytest.raises(ValueError,match='CASH_GAP'):
        cash.closes(tmp_path,pd.bdate_range(idx.min(),periods=4))


def test_conflicting_confirmation_or_duplicate_fails(tmp_path):
    idx = make_sources(tmp_path)
    path = tmp_path/'sp500_fred.csv'
    path.write_text(path.read_text().replace('104','102'))
    with pytest.raises(ValueError,match='CASH_CONTROL'):
        cash.closes(tmp_path,idx)
    path.write_text(path.read_text()+'2026-01-05,104\n')
    with pytest.raises(ValueError,match='CASH_KEYS'):
        cash.closes(tmp_path,idx)


def test_24_hour_pair_requires_direction_and_inclusive_band():
    y = np.array([[104.,100.],[100.,np.nan],[100.,100.],[100.,100.]])
    out,hits = cash.measures([104,95,105,105.5],y,[np.nan,102,97,96],[0,1,1,1])
    assert out['n24']==3 and out['up24']==2
    assert out['dir24'].tolist()==[3,2]
    assert out['green24'].tolist()==[2,1]
    assert out['eligible_issued'].tolist()==[3,2]
    assert out['pts_min'][0]==0. and out['mae24'][0]==pytest.approx(15.5/3)
    assert hits.tolist()==[[False,False],[True,False],[True,True],[False,False]]


@pytest.mark.parametrize('bad',[np.array([100.,101.]),np.array([[101.],[0.]]),
                               np.array([[np.inf],[100.]])])
def test_bad_forecast_inputs_are_blocked(bad):
    with pytest.raises(ValueError,match='CASH_SHAPE'):
        cash.measures([104,95],bad,[91,92],[1,1])


def test_pair_intersection_excludes_weekends_and_short_session_time_changes():
    ix = pd.DatetimeIndex(['2026-11-25','2026-11-27','2026-11-30','2026-12-01'])
    d = pd.DataFrame(index=ix)
    d['open_ts'] = ix.tz_localize('UTC')+pd.Timedelta('14:30:00')
    d['end_ts'] = d.open_ts+pd.to_timedelta([390,210,390,390],unit='min')
    d['issue_o'],d['issue_c'] = d.open_ts-pd.Timedelta('24h'),d.end_ts-pd.Timedelta('24h')
    d['o'],d['c'] = [100,102,100,98],[99,101,99,102]
    d['ref_o'],d['ref_c'] = [99,99,100,100],[98,99,101,99]
    d['age_min_o'],d['age_min_c'] = [0,0,800,0],[0,60,780,0]
    panel = SimpleNamespace(days=d,ids=['M'],opening=d[['o']].to_numpy(),closing=d[['c']].to_numpy())
    spx = pd.Series([99,101,103,101],index=ix)
    result,stats = cash.compare(panel,spx)
    r = result.iloc[0]
    assert stats==dict(calendar=4,dual=2,like_for_like=1,same_sign=0)
    # 102 is above the last CFD close of 99 but below the SPX level of 103.
    assert r.both_n24==r.both_green24==2 and r.paired_green24==r.spx_green24==1
    panel.closing[-1,0] = 104
    changed = cash.compare(panel,spx)[0].iloc[0]
    assert changed.paired_green24==1 and changed.spx_green24==0
    d.loc[ix[-1],'issue_c']+=pd.Timedelta('1min')
    with pytest.raises(ValueError,match='CASH_CLOCK'):
        cash.compare(panel,spx)


def test_missing_twenty_day_window_leaves_whole_month_unscored():
    ix = pd.bdate_range('2024-01-02',periods=75)
    d = pd.DataFrame(index=ix[:54])
    d['end'] = d.index.tz_localize('UTC')+pd.Timedelta('21h')
    d['issue'] = d.end-pd.Timedelta('6h')
    d['target'] = 1.
    d['eligible'] = True
    obs = ix[:30]
    nxt = ix[54:]
    hist = [pd.DataFrame(1.,index=obs,columns=cols) for cols in
            (vol_pool.RAW_LEVEL,vol_pool.RAW_SIGN,rv2_bank.IDS)]
    raw = [f.reindex(nxt) for f in hist]
    anchor = pd.Series(np.nan,index=nxt)
    prob,level = roll.calibrate(raw,d,hist,anchor)
    assert prob.index.equals(nxt) and level.index.equals(nxt)
    assert prob.shape==(21,213) and level.shape==(21,197)
    assert prob.isna().all().all() and level.isna().all().all()
    anchor.iloc[0] = 1.
    with pytest.raises(ValueError,match='EMPTY_REFERENCE'):
        roll.calibrate(raw,d,hist,anchor)
