import numpy as np
import pandas as pd
import pytest
from us500.core import ONE,SEED,schedule,save,read
from us500.models import scale
from us500.metrics import stats,hit,paired,block_report
from us500.checks import recount,independent_labels,null_max
from us500.alignment import aligned,information
from us500.extremes import extremes
from us500.history import example_labels
from us500.specs import spec
from us500.walk import Sample
from us500.sequence import path_statistics
from us500.adaptive import expected_improvement
from us500.pools import calibrate
from us500.selective import eligibility_mask
from test_clock import fixture_data

def test_independent_labels():
    d,s=fixture_data()
    a=example_labels(d,s)
    np.testing.assert_equal(a.y.values,independent_labels(d,s).values)
    a=independent_labels(d.drop(s.open.iloc[0]),s)
    assert np.isnan(a.iloc[0])

def test_alignment_causal():
    d,s=fixture_data()
    x=aligned(d,s)
    assert x.clock0_0.notna().all()
    assert x.resol4_0.notna().all() and x.resol8_0.notna().all()
    ts=s.index[-3]
    b=d.copy()
    b.loc[b.index>=s.open.loc[ts]-ONE]*=1.1
    for func in [aligned,extremes,path_statistics]:
        u=func(d,s);v=func(b,s)
        pd.testing.assert_frame_equal(u.loc[:ts],v.loc[:ts])
    assert np.allclose(information(np.ones((4,128))),0)

def test_recount_zero_missing():
    y=np.array([1.,-1.,0.,1.,-1.,1.])
    p=np.array([.5,.4,.7,np.nan,.8,.2])
    s=stats(y,p);a=recount(y,p)
    assert a['hits']==2 and a['acc']==2/6 and a['coverage']==5/6
    assert s['abstain']==s['zero']==1 and s['wrong']==3 and s['misses']==4
    for k in a:assert s[k]==pytest.approx(a[k])
    with pytest.raises(ValueError):recount([np.nan],[.4])

def test_no_hidden_success():
    y=np.tile([1,-1],100)
    P=np.ones(200)
    diff=paired(y,P,P,np.arange(200),B=400)
    assert diff['p']==1. and diff['lo']==diff['hi']==0.
    z=null_max(y,pd.DataFrame({'a':P,'UP':P}),np.arange(200),'a',repeats=32)
    assert z['p_selected']==z['p_any']==1.

def test_fit_training_only():
    a=np.array([[1.,np.nan],[2.,np.nan],[4.,np.nan]])
    b=np.array([[1.,2.],[10.,9.]])
    u,v=scale(a,b);z,r=scale(a,b[:1])
    np.testing.assert_allclose(z,u);np.testing.assert_allclose(v[0],r[0])
    assert np.isfinite(u).all()

def daily():
    s=schedule('2020-03-01','2024-12-31')
    rng=np.random.default_rng(SEED)
    a=pd.DataFrame({'d_1':rng.normal(size=len(s)),'d_2':rng.normal(size=len(s))},index=s.index)
    y=pd.DataFrame({'end_ts':s.close,'issue':s.open-pd.Timedelta(milliseconds=1),
         'ord':np.arange(len(s)),'eligible':True,'y':rng.choice([-1.,1.],size=len(s))},index=s.index)
    y['bps']=y.y*10.
    return Sample(a,y,rng.integers(0,4,len(s)))

@pytest.mark.parametrize('months,step',[(0,1),(3,3),(6,3),(12,1),(24,1),(36,3)])
def test_purge(months,step):
    a=daily()
    a.end_ord+=5
    for t,q in a.folds(months,step):
        assert a.ord[t].max()+6<a.ord[q].min()
        if months:
            base=a.ix[q[0]].to_period('Q' if step==3 else 'M').start_time
            assert a.ix[t].min()>=base-pd.DateOffset(months=months)
    s=spec('X','ridge_logit','d',months,step,penalty=.08)
    u=a.simulate(s)
    i=np.searchsorted(a.ix,pd.Timestamp('2024-05-07'))
    a.sign[i:]*=-1;a.mat[i+1:]*=-4
    v=a.simulate(s)
    np.testing.assert_allclose(u[:i+1],v[:i+1],equal_nan=True)

def test_gate_timing():
    d=daily()
    scores=np.arange(len(d.ix),dtype=float)
    a,_=eligibility_mask(d,scores)
    scores[-10:]=0
    b,_=eligibility_mask(d,scores)
    assert (a[:-10]==b[:-10]).all() and a[d.ix>='2023',0].all()

def test_expected_improvement():
    sites=np.random.default_rng(SEED).normal(size=(50,6))
    result=expected_improvement(sites,list(range(10)),np.linspace(.52,.56,10),count=5)
    assert min(result)>=10 and len(set(result))==5

def test_confidence_keeps_threshold():
    d=daily()
    p=np.linspace(0,1,len(d.ix))
    q=np.array([.2,.4999,.5,.72])
    out=calibrate('magnitude',p,(d.sign>0).astype(float),q)
    assert np.all((q>=.5)==(out>=.5))

def test_write_once(tmp_path):
    p=tmp_path/'plan.json'
    save(p,{'x':1})
    with pytest.raises(FileExistsError):save(p,{'x':2})
    assert read(p)['x']==1

