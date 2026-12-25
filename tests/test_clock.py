import numpy as np
import pandas as pd
import pytest
from us500.core import ONE,NY,schedule,grid
from us500.ingest import read_side,check_quotes,tick_minutes
from us500.history import example_labels
from us500.bars import rth_bars
from us500.feature import produce,session_frame,snapshots

def fixture_data(start='2024-03-01',end='2024-03-15',seed=111):
    s=schedule(start,end)
    t=pd.date_range(s.open.min()-pd.Timedelta(days=1),s.close.max(),freq='min',inclusive='left',name='ts')
    rng=np.random.default_rng(seed)
    obj=pd.DataFrame(index=t)
    px=4200+np.cumsum(rng.normal(0,.35,len(t)))
    op=np.r_[px[0]-.1,px[:-1]]
    for k,j in [('a',.25),('b',-.25)]:
        obj[k+'_open']=op+j
        obj[k+'_close']=px+j
        obj[k+'_high']=np.maximum(op,px)+.12+j
        obj[k+'_low']=np.minimum(op,px)-.1+j
        obj[k+'_volume']=3.1
    return obj,s

def test_time():
    s=schedule('2024-03-08','2024-03-11')
    assert list(s.open.dt.hour)==[14,13]
    s=schedule('2024-11-27','2024-11-29')
    assert len(s)==2 and len(grid(s))==600
    assert (s.close-s.open).iloc[-1]==210*ONE
    assert len(schedule('2025-01-08','2025-01-10'))==2

def test_missing_short_silent():
    d,s=fixture_data('2024-11-25','2024-11-29')
    q=rth_bars(d,s,5)
    assert len(q)==3*78+42 and q.n.min()==5
    assert len(rth_bars(d,s,240))==3
    assert len(rth_bars(d,s,120))==10
    assert rth_bars(d,s,'W1').b_open.notna().all()
    z=d.drop(s.open.iloc[0]+2*ONE)
    assert np.isnan(rth_bars(z,s,5).b_open.iloc[0])
    assert pd.isna(rth_bars(z,s,'W1').b_close.iloc[0])
    assert example_labels(z,s).eligible.all()
    assert not example_labels(z.drop(s.open.iloc[0]),s).eligible.iloc[0]

def test_quote_quality():
    d,s=fixture_data()
    d.loc[d.index[0],'a_close']=-1
    d.loc[d.index[2],'b_open']=np.nan
    d.loc[d.index[3],'b_high']=1e7
    a,qa,removed=check_quotes(d)
    assert len(removed)==3 and qa['rejected']==3 and qa['b']['missing']==1
    with pytest.raises(ValueError):check_quotes(pd.concat([d,d.iloc[-1:]]))

def test_csv(tmp_path):
    d,s=fixture_data()
    f=d.filter(regex='^b_');f.columns=[k[2:] for k in f]
    f.index=f.index.as_unit('ms').asi8
    f.to_csv(tmp_path/'bid.csv.gz',index_label='timestamp')
    a,qa=read_side([tmp_path/'bid.csv.gz'],'bid')
    assert a.index.equals(d.index) and a.shape==f.shape
    with pytest.raises(ValueError):read_side([tmp_path/'bid.csv.gz'],'ask')
    f=pd.concat([f,f.iloc[-1:]])
    f.to_csv(tmp_path/'bid.csv',index_label='timestamp')
    a,qa=read_side([tmp_path/'bid.csv'],'bid')
    assert qa['duplicates']==1
    f.iloc[-1,0]+=1.
    f.to_csv(tmp_path/'bid.csv',index_label='timestamp')
    with pytest.raises(ValueError):read_side([tmp_path/'bid.csv'],'bid')

def test_tick_minutes(tmp_path):
    f=pd.DataFrame(dict(timestamp=pd.to_datetime(['2024-01-03T14:30:02','2024-01-03T14:30:58','2024-01-03T14:31:00']),
            bid_price=[100.,102.,99.],ask_price=[101.,104.,98.],bid_volume=[1.]*3,ask_volume=[2.]*3))
    f.to_parquet(tmp_path/'f.parquet')
    a,s=tick_minutes([tmp_path/'f.parquet'])
    assert len(a)==1 and a.iloc[0].b_close==102 and a.iloc[0].a_open==101
    assert s['bad_minutes']==1 and a.index[0].minute==30 and a.iloc[0].last_ms==58000

def test_preopen_strict():
    d,s=fixture_data()
    i=s.index[-2]
    labs=example_labels(d,s)
    assert labs.cutoff.loc[i]==s.open.loc[i]-ONE
    assert labs.pre.loc[i]==pytest.approx(d.loc[s.open.loc[i]-2*ONE,'b_close']+.25)
    assert s.open.loc[i].tz_convert(NY).hour==9
    arr=snapshots(d,labs.cutoff,3,['a_close'])
    assert np.array_equal(arr['a_close'][:,-1],d.a_close.reindex(s.open-2*ONE).to_numpy())

def test_features_future_replay():
    d,s=fixture_data()
    a,_,_=produce(d,s)
    cut=s.index[-3]
    b=d.copy()
    b.loc[b.index>=s.open.loc[cut]-ONE]*=1.5
    z,_,_=produce(b,s)
    assert len(a.columns)>=1200
    pd.testing.assert_frame_equal(a.loc[:cut],z.loc[:cut],rtol=1e-8,atol=1e-8)
    assert not a.loc[s.index[-1]].equals(z.loc[s.index[-1]])
    d0=d[d.index<s.open.loc[cut]-ONE]
    small,_,_=produce(d0,s.loc[:cut])
    pd.testing.assert_frame_equal(a.loc[:cut].sort_index(axis=1),small.sort_index(axis=1),rtol=1e-7,atol=1e-7)

def test_price_endpoints():
    d,s=fixture_data()
    o=s.open.iloc[0];c=s.close.iloc[0]-ONE
    d.loc[o,['a_open','b_open']]=[102.,100.]
    d.loc[c,['a_close','b_close']]=[101.,101.]
    y=example_labels(d,s)
    assert y.y.iloc[0]==0 and y.eligible.iloc[0]
    d.loc[c,['a_close','b_close']]=[100.,98.]
    assert example_labels(d,s).y.iloc[0]==-1

