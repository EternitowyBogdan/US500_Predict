import numpy as np
import pandas as pd
import pytest
from us500.core import ONE,NY,schedule
from us500.guardian import Guardian,POLICY as C,contract
from us500.economics import CASES,paths,matrix,simulate,weekly,CAPITAL,audit
from us500.reference import marks
from us500.horizons import task
from us500.history import example_labels
from us500.walk import Sample
from test_clock import fixture_data

def test_contract():
    assert contract(C)
    with pytest.raises(TypeError):C['single_loss']=1.
    assert not contract(dict(C,single_loss=.002501))
    assert not contract(dict(C,trade_mode='OTHER'))
    assert not contract(dict(C,notional_cap=2.))

@pytest.mark.parametrize('price',[1050.,2450.,7100.,9900.])
def test_fractional_planned(price):
    g=Guardian()
    g.begin(pd.Timestamp('2025-01-03'))
    sz=g.size(price,.5,4.,.15,.1)
    assert sz.state=='READY' and abs(sz.qty*100-round(sz.qty*100))<1e-8
    exact=sz.qty*(price*.009+.5+.3+.2)*4.*1.0005
    assert exact==pytest.approx(sz.planned)
    assert 0<sz.planned<=125
    assert sz.notional<=47500
    g.opened('trade',sz)
    assert g.size(price,.1,4.,.1,.1).state=='BLOCKED'
    with pytest.raises(ValueError):g.opened('trade',sz)
    assert g.settle('trade',-30.)
    g.begin(pd.Timestamp('2025-01-06'))
    z=g.size(price,.5,4.,.15,.1)
    assert z.planned<=sz.planned
    with pytest.raises(ValueError):g.opened('trade',z)

def test_unknown_fill_and_drawdown():
    for loss in [None,-2500.,-3000.]:
        g=Guardian()
        g.begin(pd.Timestamp('2024-01-03'))
        sz=g.size(6000.,.4,4.,.3,.1)
        g.opened('entry',sz)
        if loss is None:assert not g.settle('entry',0.,confirmed=False)
        else:assert g.settle('entry',loss)
        g.begin(pd.Timestamp('2024-01-04'))
        assert g.locked and g.size(6000.,.4,4.,.3,.1).qty==0

def test_missing_minimum_premium():
    g=Guardian()
    g.begin(pd.Timestamp('2025-02-14'))
    assert g.size(9000.,.5,np.nan,.3,.2).state=='DATA_UNAVAILABLE'
    assert g.size(8000.,.2,4.,0.,0.,option_premium=5000.).state=='MINIMUM_VETO'
    assert g.size(8000.,.2,4.,0.,0.,reconciled=False).state=='UNCONFIRMED'
    assert g.size(8000.,3.2,4.,0.,0.).state=='SPREAD_VETO'

def flat():
    d,s=fixture_data('2024-02-06','2024-02-06')
    for col in d:
        d[col]=5000.+(.25 if col[0]=='a' else -.25)
    return d,s

@pytest.mark.parametrize('side',[1,-1])
def test_hand_pnl(side):
    d,s=flat()
    d.loc[s.close.iloc[0]-5*ONE]+=10.
    sc={side:paths(matrix(d,s),s,side,CASES['base'])}
    book=simulate(s.index,np.array([[4.,4.]]),[side],sc,CASES['base'])
    r=book.iloc[0]
    # At entry midpoint 5000 and PLN 4 per USD, planned risk is 184.092 PLN per unit.
    # 0.67 units. A 10 point move incurs 0.50 spread, 0.30 slippage and 0.20 commission.
    assert r.qty==pytest.approx(.67)
    gross_after=(side*10.-1.)*4.*.67
    assert r.net==pytest.approx(gross_after-abs(gross_after)*.0005)
    assert r.gross_pln==pytest.approx(side*26.8)
    assert r.equity==pytest.approx(CAPITAL+r.net)
    assert r.status=='TIME'
    book.loc[book.index[0],'net']+=.02
    with pytest.raises(AssertionError):audit(book)

def test_stop_gap():
    d,s=flat()
    first=s.open.iloc[0]
    d.loc[first+3*ONE,'b_low']=4950.
    z=paths(matrix(d,s),s,1,CASES['base'])[0]
    assert z['state']=='STOP' and z['received']==pytest.approx(4969.85)
    d.loc[first+3*ONE,'b_open']=4955.
    z=paths(matrix(d,s),s,1,CASES['base'])[0]
    assert z['state']=='STOP_GAP' and z['received']==pytest.approx(4954.85)

def test_unpriced_exit():
    d,s=flat()
    first=s.open.iloc[0]
    x=paths(matrix(d.drop(first+2*ONE),s),s,-1,CASES['base'])[0]
    assert x['state']=='GAP' and x['exit_min']==3
    x=paths(matrix(d.loc[:first+ONE],s),s,1,CASES['base'])
    r=simulate(s.index,np.array([[4.,4.]]),[1],{1:x},CASES['base'])
    assert r.status.iloc[0]=='UNRESOLVED' and np.isnan(r.equity.iloc[0])
    x=paths(matrix(d.drop(first+ONE),s),s,1,CASES['base'])
    assert x[0] is None

def test_weekly_clock():
    idx=schedule('2024-03-01','2024-03-28').index
    f=pd.Series(50000.,index=idx);b=f.copy()
    f.iloc[-1]=52500.
    w=weekly(f,b)
    assert len(w)==4 and w.end.iloc[-1].weekday()==3
    assert w.end_utc.iloc[0].hour==21 and w.end_utc.iloc[1].hour==20
    assert w.status.iloc[-1]=='TARGET_MET'
    b.iloc[-1]=np.nan
    w=weekly(f,b)
    assert w.status.iloc[-1]=='UNAVAILABLE' and pd.isna(w.edge_pp.iloc[-1])

def test_fx_stale(tmp_path):
    p=tmp_path/'fx.csv'
    p.write_text('date,USDPLN\n2024-01-02,4.0\n2024-01-03,4.2\n')
    vals=marks(pd.DatetimeIndex(['2024-01-03']),p)
    assert vals.pre_fx.iloc[0]==4. and vals.fx.iloc[0]==4.2
    with pytest.raises(ValueError):marks(pd.DatetimeIndex(['2024-02-03']),p)

def test_horizon_calendar():
    d,s=fixture_data('2024-03-04','2024-03-13')
    # No weekend quote; do not advance a 24h target to Monday.
    d=d[d.index.weekday<5]
    y=example_labels(d,s)
    src=Sample(pd.DataFrame({'pa_oc':1.,'pre_gap':2.},index=s.index),y,np.zeros(len(y)))
    c=task(d,s,src,'co')
    assert set(c.x)=={'pa_oc'}
    assert c.y.issue.iloc[-1]>s.close.iloc[-2] and c.y.issue.iloc[-1]<s.open.iloc[-1]
    h=task(d,s,src,'h24')
    assert not h.y.eligible.loc['2024-03-08']
    n=task(d,s,src,'s01')
    assert n.y.end_ts.loc['2024-03-08']==s.close.loc['2024-03-11']
    early=task(d,s,src,'m05')
    assert early.y.cutoff.iloc[0]==s.open.iloc[0]+5*ONE
    changed=d.copy()
    changed.loc[d.index>=early.y.cutoff.iloc[0]]*=1.24
    x=task(changed,s,src,'m05')
    pd.testing.assert_series_equal(early.x.iloc[0],x.x.iloc[0])

