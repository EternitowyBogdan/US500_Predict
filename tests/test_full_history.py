"""Synthetic fixtures only. No user quote or result is embedded in the code."""
from pathlib import Path
import base64
import csv
import hashlib
import io
import struct
import zipfile
import numpy as np
import pandas as pd
import pytest

from scripts.archive_check import original_check, endpoints, join_volumes, pair
from scripts.early_history import EarlySample
from scripts.history_comparison import (summarize, period_masks, encode_signs, decode_signs,
                                        spread_sensitivity, matching_columns)


def make_parts(tmp_path):
    joined = tmp_path / 'demo-bid-test.zip'
    first = tmp_path / 'demo-bid-test.z01'
    last = tmp_path / 'tail.zip'
    body = b'timestamp,open,high,low,close,volume\n60000,1,3,1,3,1\n120000,3,4,2,2,1\n'
    with zipfile.ZipFile(joined, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('x.csv', body)
    raw = bytearray(joined.read_bytes())
    central = raw.index(b'PK\x01\x02')
    split = 42
    struct.pack_into('<I', raw, central + 42, 4)
    struct.pack_into('<HH', raw, len(raw)-18, 1, 1)
    struct.pack_into('<I', raw, len(raw)-6, central - split)
    first.write_bytes(b'PK\x07\x08' + raw[:split])
    last.write_bytes(raw[split:])
    return first, last, joined, body


def test_independent_archive_decompression(tmp_path):
    first,last,joined,body = make_parts(tmp_path)
    proof = original_check(first,last,joined)
    assert proof['csv_hash'] == hashlib.sha256(body).hexdigest()
    a,b,n = endpoints(joined,{60000},{120000})
    assert n == 2 and a == {60000:1} and b == {120000:2}


def test_join_creates_exact_original_and_refuses_to_replace(tmp_path):
    a,b,source,body=make_parts(tmp_path)
    target=tmp_path/'out'/'complete.zip'
    receipt=join_volumes(a,b,target)
    assert target.read_bytes()==source.read_bytes()
    assert receipt['csv_hash']==hashlib.sha256(body).hexdigest()
    with pytest.raises(FileExistsError):
        join_volumes(a,b,target)
    assert source.read_bytes()==target.read_bytes()


@pytest.mark.parametrize('case', ['directory', 'offset', 'signature', 'truncated'])
def test_broken_parts_leave_no_bad_archive(tmp_path,case):
    a,b,source,_=make_parts(tmp_path)
    raw=bytearray(b.read_bytes())
    if case=='truncated':
        a.write_bytes(a.read_bytes()[:-2])
    elif case=='offset':
        struct.pack_into('<I', raw, raw.index(b'PK\x01\x02')+42, 0)
    elif case=='directory':
        struct.pack_into('<I', raw, len(raw)-6, 10)
    else:
        raw[raw.index(b'PK\x01\x02')]=0
    b.write_bytes(raw)
    out=tmp_path/'damaged.zip'
    with pytest.raises((ValueError,zipfile.BadZipFile)):
        join_volumes(a,b,out)
    assert not out.exists() and source.is_file()


def test_pair_creates_separate_outputs_without_changing_originals(tmp_path):
    a,b,source,_=make_parts(tmp_path)
    inp=tmp_path/'volumes'
    inp.mkdir()
    for k in ('bid','ask'):
        (inp/f'example-{k}-m1.z01').write_bytes(a.read_bytes())
        (inp/f'example-{k}-m1.zip').write_bytes(b.read_bytes())
    before={f.name:f.read_bytes() for f in inp.iterdir()}
    dest=tmp_path/'out'
    out=tmp_path/'proof.json'
    pair(inp,dest,out,join=True)
    assert len(list(dest.glob('*.zip')))==2
    assert all(f.read_bytes()==source.read_bytes() for f in dest.iterdir())
    with pytest.raises(ValueError,match='NEW_OUTPUT_REQUIRED'):
        pair(inp,dest,out,join=True)
    assert before=={f.name:f.read_bytes() for f in inp.iterdir()}


def test_incomplete_or_wrong_joined_file_rejected(tmp_path):
    first,last,joined,_ = make_parts(tmp_path)
    with zipfile.ZipFile(joined,'w') as z:
        z.writestr('x.csv', b'unrelated')
    with pytest.raises(ValueError,match='CSV_NOT_MATCHED'):
        original_check(first,last,joined)
    first.write_bytes(b'xx')
    with pytest.raises(ValueError,match='INVALID_FIRST_VOLUME'):
        original_check(first,last,joined)


@pytest.mark.parametrize('days', [1, 2, 3, 4, 5, 1738])
def test_two_bit_matrix_round_trip(days):
    rng = np.random.default_rng(180)
    m = rng.integers(-1, 2, (days, 21), dtype=np.int8)
    np.testing.assert_array_equal(decode_signs(encode_signs(m), days), m)


def test_invalid_signs_and_reserved_bits():
    with pytest.raises(ValueError, match='SIGN_DOMAIN'):
        encode_signs(np.array([[0, 3]]))
    with pytest.raises(ValueError, match='BAD_DIRECTION'):
        decode_signs(base64.b64encode(b'\x03'), 1)


def test_absent_and_flat_are_in_denominator():
    a=pd.DataFrame({'m':[1,1,-1,0,1], 'z':[1,-1,-1,1,1]})
    y=pd.Series([1,-1,np.nan,1,0])
    scores,report=summarize(a,y,{'total':np.ones(5,dtype=bool)})
    p=report['total']
    assert p['n']==4 and p['days']==5 and p['required']==3 and p['goal_count']==1
    assert scores.loc['m','total_accuracy']==.25
    assert scores.loc['m','total_coverage']==.75
    assert scores.loc['z','total_accuracy']==.75
    board=pd.DataFrame({'hits':[3,1],'n':[4,4],'emitted':[4,3]},index=['z','m'])
    matching_columns(scores,board,'total')
    board.at['m','hits']=2
    with pytest.raises(ValueError, match='BOARD_total_hits'):
        matching_columns(scores,board,'total')


def test_missing_index_never_counts_as_an_extra_case():
    a=pd.DataFrame({'m':[1,1,-1,0,1]})
    with pytest.raises(ValueError,match='AXES'):
        summarize(a,pd.Series([1,1,-1]),{'total':np.ones(5,dtype=bool)})


def test_exact_threshold():
    frame=pd.DataFrame({'a':np.r_[np.ones(172),-np.ones(58)], 'b':np.r_[np.ones(173),-np.ones(57)]})
    _, report=summarize(frame,pd.Series(np.ones(230)),{'test':np.ones(230,bool)})
    assert report['test']['maximum_ids']==['b']
    assert report['test']['goal_count']==1
    assert report['test']['required']==173


def test_history_and_overlap_do_not_add_sessions():
    ix=pd.to_datetime(['2021-01-05','2023-02-01','2026-05-22','2026-05-26','2026-12-01'])
    cal=pd.DataFrame({'expected':390,'observed':[390,390,390,370,390],
                      'has_pre':[True,True,True,True,False]}, index=ix)
    m=period_masks(cal)
    assert not (m['overlap'] & m['extra']).any()
    np.testing.assert_array_equal(m['overlap'] | m['extra'], m['2026'])
    assert m['complete'].sum()==1
    assert m['warm'].sum()==1 and m['dev'].sum()==1


def test_spread_cannot_improve_midpoint_hits():
    d=pd.DataFrame(dict(bo=[100]*3,ao=[101]*3,bc=[100.4,97,102],ac=[101.4,98,103],
                        eligible=[True]*3,y=[1,-1,1]))
    p=pd.DataFrame({'m':[1,-1,1],'UP':[1,1,1],'A5':[0,0,0]})
    z=spread_sensitivity(d,p,'m',{k:np.ones(3,bool) for k in ('dev','2026','all')})
    assert (z.positive_cross<=z.mid_hits).all()
    assert z.iloc[0].positive_cross==2 and z.iloc[0].neutral==1


def test_early_sample_excludes_test_year_and_delays_one_full_session():
    ix=pd.bdate_range('2020-01-01', '2022-01-31')
    y=pd.DataFrame({'ord':np.arange(len(ix)), 'y':np.arange(len(ix))%2*2-1,'eligible':True,
                    'bps':1.,'issue':ix+pd.Timedelta(hours=9),'end_ts':ix+pd.Timedelta(hours=16)},index=ix)
    d=EarlySample(pd.DataFrame({'m':np.ones(len(ix))},index=ix),y,np.ones(len(ix)))
    for t,q in d.folds(0,1):
        assert len(t)>=35
        assert t.max()+1<q.min() and d.ix[q].year.max()<=2021
        assert d.end_ts[t].max()<d.issue[q].min()
    with pytest.raises(ValueError,match='WARMUP_ONLY'):
        d.folds(0,1,limit='2022-01-02')
