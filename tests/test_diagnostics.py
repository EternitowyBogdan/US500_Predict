from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts.diagnosis import scaled_weights,paired
from scripts.tick_exits import first_touch,pnl
from scripts.presentation import tables
from scripts.integrity import manifest_file,verify_relative
from us500.core import ROOT,read,save,digest

def test_controls_only_use_information_before_close():
    ix=pd.date_range('2005-01-03',periods=90,freq='B')
    ref=pd.Series(np.sin(np.arange(90))*.01,index=ix)
    a=ref*.18
    w=pd.Series(.2,index=ix)
    base=scaled_weights(a,ref,w)
    assert base.exp21.iloc[:21].isna().all()
    assert base.vol63.iloc[:63].isna().all()
    assert base.vol63.iloc[63]==pytest.approx(.18)
    a.iloc[78:]=.125
    w.iloc[78:]=.9
    alt=scaled_weights(a,ref,w)
    pd.testing.assert_frame_equal(base.iloc[:79],alt.iloc[:79])
    assert alt.vol63.max()<=1.
    assert alt.exp21.iloc[79]==pytest.approx((20*.2+.9)/21)

def test_control_missing_and_zero_variance():
    a=pd.Series(np.arange(80,dtype=float))
    r=pd.Series(.01,index=a.index)
    assert scaled_weights(a,r,r).vol63.isna().all()
    with pytest.raises(ValueError,match='CLOCK'):scaled_weights(a,r.iloc[:-1],r)
    with pytest.raises(ValueError,match='EXPOSURE'):scaled_weights(a,r,a)

def test_paired_uncertainty_known_difference():
    a=pd.Series(np.linspace(-.01,.01,20))
    out=paired(a,a+.0007,5,199)
    np.testing.assert_allclose(list(out.values()),-7,rtol=0,atol=1.e-10)
    with pytest.raises(ValueError,match='PAIRED'):paired(a,a[::-1])

def small_path(side,times,bids,buf=1):
    b=np.array(bids,dtype=float)
    return first_touch(np.array(times)*1000,b,b+.2,0,5,side,1,buf,.01)

def test_pre_entry_tick_never_applied_or_close_triggered():
    r=small_path(1,[2,60,120,180,240],[80,99.9,100.1,100.3,96])
    assert r[3:5]==('TIME',4)
    assert r[:3]==pytest.approx((100.1,96,96))

@pytest.mark.parametrize('side,bids,ideal,observed',[
    (1,[99.9,99.7,98.8,98.3,100],99.,98.8),
    (-1,[99.9,100.6,100.9,101,100],101.,101.1)])
def test_stop_first_observation(side,bids,ideal,observed):
    r=small_path(side,[60,64,69,72,125],bids)
    assert r[3:5]==('STOP',1)
    assert r[1]==pytest.approx(ideal)
    assert r[2]==pytest.approx(observed)
    cfg=read(ROOT/'profiles/risk.json')
    assert pnl(r[0],r[2],side,1,4,cfg)<pnl(r[0],r[1],side,1,4,cfg)

def test_gap_and_first_tick_cross():
    r=small_path(1,[60,180,240],[99.9,97.1,103.1])
    assert r[3:5]==('GAP',3)
    r=small_path(1,[60,120,180],[99.9,97.1,103.1])
    assert r[3:5]==('STOP_GAP',2)
    assert r[1]==r[2]==97.1

def test_no_tick_at_expected_open():
    with pytest.raises(ValueError,match='MISSING_EXPECTED_FILL'):small_path(1,[1,123,238],[99.9,100.0,99.9])

def test_tick_cash_value_with_conversion():
    cfg=read(ROOT/'profiles/risk.json')
    # 2 contracts, USDPLN 4, 3 points gain, minus 0.3 slippage and 0.2 fees.
    assert pnl(102,105,1,2,4,cfg)==pytest.approx(19.99)
    assert pnl(105,102,1,2,4,cfg)==pytest.approx(-28.014)

def test_optional_panels_are_integrity_checked(tmp_path:Path):
    assert tables(tmp_path)=={}
    d=tmp_path/'diagnosis'
    d.mkdir()
    f=d/'weights.csv'
    f.write_text('control,n\nUP,1\n')
    p=tmp_path/'freeze.json'
    save(p,{'version':1})
    save(d/'design.json',{'protocol':digest(p)})
    save(d/'receipt.json',{'hashes':{'weights.csv':digest(f)}})
    assert tables(tmp_path)['diagnosis_weights'][0]['n']==1
    f.write_text('control,n\nUP,9\n')
    with pytest.raises(ValueError,match='HASH_MISMATCH'):tables(tmp_path)

def test_offline_manifest_ignores_no_missing_file(tmp_path:Path):
    p=tmp_path/'model.py'
    p.write_text('a=1')
    expected={'model.py':digest(p)}
    manifest=tmp_path/'SHA256.json'
    save(manifest,{'files':expected,'format':'US500-LOCAL-1'})
    assert manifest_file(manifest)==1
    p.write_text('a=0')
    with pytest.raises(ValueError,match='MISSING_OR_MODIFIED'):manifest_file(manifest)
    with pytest.raises(ValueError,match='MISSING_OR_MODIFIED'):verify_relative(tmp_path,{'other.py':'x'})

def test_manifest_cannot_point_to_an_outside_file(tmp_path:Path):
    with pytest.raises(ValueError,match='UNSAFE_FILE_NAME'):
        verify_relative(tmp_path,{'../elsewhere.bin':'abc'})
    with pytest.raises(ValueError,match='UNSAFE_FILE_NAME'):
        verify_relative(tmp_path,{str(tmp_path/'missing.py'):'abc'})
