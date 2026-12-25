import numpy as np
import pandas as pd
import pytest
from us500.core import ONE,SEED,save,read
from us500.forecast import events,append,issue,settle,monitor,hashed,version
from us500.adaptive import gp_proposals,alternatives
from us500.specs import spec
from us500.portable import replay,probability,attribution
from us500.models import forecast
from us500.replay import compact
from us500.pools import calibrate
from us500.falsify import reordered
from us500.checks import paired_size
from us500.economics import equity_stats
from test_clock import fixture_data
from test_study import daily

def test_independent_model():
    d=daily()
    recipe=gp_proposals(0,None,{})[0]
    recipe.update(group='d',id='raw')
    cal=spec('X','magnitude','raw',12,family='Kalibracja')
    reg={'raw':recipe,'X':cal}
    expected=d.simulate(recipe)
    full=np.full(len(d.ix),np.nan)
    for t,q in d.folds(12,1):
        sel=t[d.ix[t]>='2022-01-01']
        y=(d.sign[sel]>0).astype(float)
        full[q]=calibrate('magnitude',expected[sel],y,expected[q]) if len(y)>=75 else expected[q]
    test,weights,base=replay(d,reg,'X',full,base=True)
    np.testing.assert_allclose(expected,base,equal_nan=True,atol=2e-10)
    r,local=attribution(d,reg,'X',weights,full,reps=3)
    assert len(r)==3 and len(local)==(d.ix>='2023').sum()

@pytest.mark.parametrize('which',[0,30,60,90,120,150,180,210])
def test_query_prefix(which):
    d=daily()
    sp=alternatives()[0][which]
    sp.update(group='d')
    pred=d.simulate(sp,start='2024-01-01',limit='2024-03-01')
    take=d.ix.get_loc('2024-01-16')
    d.mat[take+1:]=999.
    d.sign[take:]*=-1
    other=d.simulate(sp,start='2024-01-01',limit='2024-03-01')
    np.testing.assert_allclose(pred[:take+1],other[:take+1],equal_nan=True,atol=1.e-10)

def package(day):
    fit={'fields':['PD19_0'],'scale':dict(median=[0.],mean=[0.],sd=[1.]),
         'beta':[.2,.1],'weights':[1.],'nonlinearity':0}
    model=dict(id='X',model=fit,cal=None,training_last='2024-01-02',predict_month=day[:7])
    return dict(model='X',scope='RESEARCH_ONLY',version='test',feature_version='test',months={day[:7]:model})

def test_issue_restart_and_timing(tmp_path):
    d,s=fixture_data()
    day=str(s.index[-1].date())
    pkg=package(day)
    start=s.open.iloc[-1];stamp=start-pd.Timedelta(seconds=30)
    stale=issue(d.loc[d.index<start-2*ONE],pkg,day,tmp_path,'SHADOW',stamp)
    assert stale['status']=='DATA_UNAVAILABLE' and not events(tmp_path)
    late=issue(d,pkg,day,tmp_path,'SHADOW',start)
    assert late['status']=='DATA_UNAVAILABLE'
    x=issue(d,pkg,day,tmp_path,'SHADOW',stamp)
    assert x['mode']=='SHADOW' and x['status']=='RESEARCH_ONLY'
    with pytest.raises(ValueError):issue(d,pkg,day,tmp_path,'SHADOW',stamp)
    assert len(events(tmp_path))==1 and not settle(d,tmp_path,stamp)
    assert len(settle(d,tmp_path,s.close.iloc[-1]))==1 and not settle(d,tmp_path)
    assert len(events(tmp_path))==2 and monitor(tmp_path)[1]['closed']==1

def test_log_tamper(tmp_path):
    x=dict(forecast_id='test',kind='forecast',date='2024-01-03',mode='REPLAY',p=.6)
    append(tmp_path,x)
    path=tmp_path/'00000001.json'
    v=read(path);v['p']=1.
    save(path,v,replace=True)
    with pytest.raises(ValueError):events(tmp_path)

def test_replay_raw_prefix():
    d,s=fixture_data()
    a=compact(d,s)
    for j in [-1,-2,-4]:
        edge=s.open.iloc[j]-ONE
        b=compact(d[d.index<edge],s.loc[:s.index[j]])
        pd.testing.assert_series_equal(a.iloc[j],b.iloc[-1])

def test_permutation_and_power():
    d=daily()
    v=reordered(np.random.default_rng(SEED),d.sign,d.labels,5)
    assert sorted(v)==sorted(d.sign) and not np.array_equal(v,d.sign)
    a=paired_size(d.sign>0,v>0,d.ord)
    assert a['fixed_n_approx']>0 and a['mde_approx']>0

def test_drawdown_includes_initial():
    x=pd.Series([40000.,47000.,48000.],index=pd.date_range('2025-01-02',periods=3))
    v=equity_stats(x,pd.Timestamp('2024-12-31'))
    assert v['maxdd']==pytest.approx(.20)
    assert v['ret']==pytest.approx(-.04) and v['underwater']==3

