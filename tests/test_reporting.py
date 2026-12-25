"""Only manufactured prices, contracts and calendars. No market data files."""
from pathlib import Path
import base64
import numpy as np
import pandas as pd
import pytest
from us500.core import schedule,grid,ONE
from us500.replication import complete_extra,five_prices,targets
from us500.tracking import seven_days,overview
from us500.viewdata import binary
from us500.metrics import direction
from us500.checks import all_recount
from us500.metrics import first_level
from us500.lock import verify_files

def synthetic(ix):
    a=100+np.arange(len(ix))*.01
    return pd.DataFrame(dict(open=a,high=a+1,low=a-1,close=a+.08),index=ix)

def test_direction_encoding_preserves_half():
    f=pd.DataFrame({'a':[0.,1.,.500000001,np.nan,.4999999999,.5],'b':[.1,.2,.3,.4,.5,.6]})
    r=np.frombuffer(base64.b64decode(binary(f)),dtype='<u2').reshape(len(f.columns),-1)
    assert (r[0]==65535).sum()==1
    np.testing.assert_array_equal(direction(np.where(r==65535,np.nan,r/65534.)).T,direction(f.to_numpy()))

def test_supplement_never_fills_incomplete_minute():
    ix=pd.date_range('2025-03-04 10:00',periods=12*255,freq='5s',tz='UTC')
    a=synthetic(ix)
    m=a.resample('min').agg(dict(open='first',high='max',low='min',close='last'))
    original=m.iloc[:250]
    other=a.drop(a.index[-4])
    result,r=complete_extra(original,other,'2025-03-04')
    assert result.index.equals(m.index[:-1]) and r['added']==4 and r['common']==250
    original=original.copy()
    original.iloc[5,0]+=1.
    with pytest.raises(AssertionError):complete_extra(original,other,'2025-03-04')

def test_single_price_no_side_and_no_forward_fill():
    s=schedule('2024-11-29','2024-11-29')
    ix=grid(s)
    r=synthetic(ix)
    assert len(ix)==210
    a=five_prices(r.drop(ix[3]),s)
    assert len(a)==42 and a.open.isna().sum()==1 and np.isnan(a.close.iloc[0])
    assert not any(k.startswith(('a_','b_')) for k in a)
    assert targets(r,s).eligible.all()
    assert not targets(r.drop(ix[0]),s).eligible.any()

def test_distinguish_168hours_from_trading_week():
    ix=pd.to_datetime(['2024-03-01','2024-03-08','2024-03-15','2024-03-22'])
    f=pd.DataFrame({'A':[100,108,110,121],'SPY_NAV_TR':[100,105,117,117]},index=ix)
    a=seven_days(f,'A')
    assert a.status.tolist()==['UNAVAILABLE','OK','UNAVAILABLE','OK']
    assert a.edge_pp.iloc[1]==pytest.approx(3)
    assert a.edge_pp.iloc[3]==pytest.approx(10)
    assert a.edge_pp.isna().sum()==2

def test_missing_ref_168h():
    f=pd.DataFrame({'A':[10,11],'SPY_NAV_TR':[5,np.nan]},index=['2025-02-05','2025-02-12'])
    assert seven_days(f,'A').status.eq('UNAVAILABLE').all()

def test_calendars_count_unpredicted_as_miss():
    z=pd.DataFrame({'eligible':[True,False,True,True],'phase':['development']*4},index=pd.date_range('2023-02-06',periods=4))
    for k in ('A','HIST','UP','A5'):
        z[k]=[1,1,0,1];z[k+'_hit']=[True,False,False,False]
    t=overview(z,'A').iloc[0]
    assert t.total==pytest.approx(1/3) and t.conditional==pytest.approx(.5)
    assert t.full_calendar==pytest.approx(.25)

def test_registry_recount_rejects_relabelled_result():
    f=pd.DataFrame({'A5':np.linspace(.1,.9,50)})
    y=np.tile([1,-1],25)
    b=first_level(f,y,np.arange(50),np.repeat(2023,50),B=70)
    b.loc['A5','hits']+=1
    with pytest.raises(ValueError,match='INDEPENDENT'):all_recount(y,f,b)

def test_invalid_manifest(tmp_path):
    z=tmp_path/'a.csv';z.write_bytes(b'changed')
    with pytest.raises(ValueError,match='HASH_MISMATCH'):verify_files(tmp_path,{'a.csv':'0'*64})

