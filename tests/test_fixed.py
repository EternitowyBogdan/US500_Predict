"""Falsification tests for the owner-requested chronological cut. No personal data in fixtures."""
import numpy as np
import pandas as pd
import pytest
from us500.core import ONE, schedule
from us500.walk import Sample
from us500.history import calendar_features
from us500.specs import initial
from us500.economics import CAPITAL, CASES, paths, simulate
from scripts.fixed_data import split, START, BOUNDARY, FENCE, END
from scripts.fixed_guard import session_calendar, verify_calendar, compare_features
from scripts.fixed_train import masked_train, mode_spec
from scripts.fixed_predict import LockedSample, issue
from scripts.fixed_experiment import (MAIN_FILTERS, period_masks, adapter, PANEL_MARKET)
from scripts.fixed_intraday import relabel
from scripts.fixed_metrics import (needed, distinct, independent_recount, board, selective)
from scripts.fixed_cash import (canonical_signals, slice_stats, compare_exposure, intervals,
                                weekly_full, calendar_roll, summarize, audit_portfolio)


@pytest.fixture()
def history():
    s=schedule(START,'2024-12-31')
    y=pd.DataFrame(index=s.index)
    y['issue']=s.open-pd.Timedelta(milliseconds=1)
    y['open_ts']=s.open
    y['end_ts']=s.close
    y['ord']=np.arange(len(s))
    y['eligible']=True
    y['y']=np.where(y.ord%5<3,1.,-1.)
    y['bps']=y.y*12.
    y['o']=500.
    y['c']=500.+y.y
    X=pd.DataFrame({'A4':y.ord%4,'pa_oc':y.y.shift()},index=s.index)
    return Sample(X,y,(y.ord%2).to_numpy(float))


def blind(history,end=END):
    s=schedule(BOUNDARY,end)
    x=history.x.iloc[20:20+len(s)].copy().set_axis(s.index)
    return LockedSample(history,x,s.open-pd.Timedelta(milliseconds=1))


def test_split_minutes_boundary():
    x=pd.DataFrame({'example':[1,2]},index=pd.DatetimeIndex([FENCE-ONE,FENCE]))
    a,b=split(x)
    assert a.index[-1]<FENCE==b.index[0]
    with pytest.raises(ValueError,match='UTC_MINUTES_REQUIRED'):
        split(pd.concat([x,x.iloc[[-1]]]))
    with pytest.raises(ValueError,match='UTC_MINUTES_REQUIRED'):
        split(x.tz_convert('Europe/Warsaw'))
    with pytest.raises(ValueError,match='SPLIT'):
        split(x.iloc[[1]])


def test_outer_same_fit_for_every_test_session(history):
    z=blind(history)
    for step in (1,3):
        folds=z.folds(0,step)
        assert all(z.ix[q].max()<BOUNDARY for t,q in folds[:-1])
        t,q=folds[-1]
        assert len(t)==len(history.ix)-1
        assert z.ix[t[-1]]==pd.Timestamp('2024-12-30')
        assert set(z.ix[q].year)=={2025,2026}
        assert z.ix[q[0]]==pd.Timestamp('2025-01-02')
        assert z.ix[q[-1]]==END and z.ord[t[-1]]+2==z.ord[q[0]]
        assert not z.labels[q].any() and z.y.y.iloc[q].isna().all()
        assert np.isnan(z.ret[q]).all() and np.isnan(z.terminal[q]).all()
        assert z.y.end_ts.iloc[q].isna().all()
    assert len(list(z.audit_times()))==1
    with pytest.raises(ValueError,match='NO_EXPANDING_TEST'):
        z.folds(0,1,start='2026-01-01')


def test_purge_crossing_label_and_missing_clock(history):
    history.y['end_ord']=history.ord+3
    history.y['end_ts']=history.y.end_ts.shift(-3)
    history.y['eligible']=history.y.end_ts.notna()
    h=Sample(history.x,history.y,history.terminal)
    d=blind(h)
    t,q=d.outer()
    assert d.end_ord[t].max()+2==d.ord[q[0]]
    assert d.end_ts[t].max()<d.issue[q[0]]
    history.y.loc[history.ix[0],'end_ts']=FENCE
    with pytest.raises(ValueError,match='TRAINING_CUT'):
        blind(history)


def test_future_queries_do_not_change_markov(history):
    a=blind(history,'2025-12-31')
    b=blind(history)
    spec=mode_spec(next(s for s in initial() if s['id']=='A4'),'full')
    pa=issue(a,spec)
    pb=issue(b,spec)
    np.testing.assert_array_equal(pa,pb[:len(pa)])
    assert len(a.outer()[0])==len(b.outer()[0])
    assert len(b.outer(6)[0])<len(b.outer()[0])
    assert b.ix[b.outer(6)[0]].min()>=pd.Timestamp('2024-07-01')


def test_reject_foreign_columns_and_earlier_date(history):
    s=schedule(BOUNDARY,'2025-02-01')
    x=history.x.tail(len(s))
    with pytest.raises(ValueError,match='QUERY_AXES'):
        LockedSample(history,x,s.open)
    with pytest.raises(ValueError,match='QUERY_AXES'):
        LockedSample(history,x.set_axis(s.index).assign(outcome=1),s.open)
    with pytest.raises(ValueError,match='ISSUE_CLOCK'):
        LockedSample(history,x.set_axis(s.index),s.open.iloc[::-1])


def test_last_training_day_is_embargoed_for_selection(history):
    prior=history.y.copy()
    d=masked_train(history)
    assert np.isnan(d.sign[-1]) and np.isnan(d.ret[-1]) and np.isnan(d.terminal[-1])
    assert not d.labels[-1]
    pd.testing.assert_frame_equal(history.y,prior)
    assert history.labels[-1]


def test_catalogue_windows_are_explicit():
    specs={s['id']:s for s in initial()}
    assert mode_spec(specs['A5'],'full')['window']==0
    assert mode_spec(specs['A5'],'catalog')['window']==0
    assert mode_spec(specs['A5'],'native')['window']==6
    assert mode_spec(specs['ROLL'],'full')['window']==3
    assert len(set(MAIN_FILTERS))==29
    assert PANEL_MARKET['capital_pln']==50000 and PANEL_MARKET['cases']==['base','stress']
    assert 'scripts/fixed_predict.py' in adapter()


def test_periods_and_denominators():
    mask=period_masks(schedule(BOUNDARY,END).index)
    assert tuple(m.sum() for m in mask.values())==(480,250,230)
    assert not (mask['2025']&mask['2026']).any()
    assert (mask['2025']|mask['2026']).all()
    assert [needed(n) for n in [479,249,230,480]]==[360,187,173,360]
    with pytest.raises(ValueError,match='TEST_YEARS_ONLY'):
        period_masks(pd.date_range('2024-12-31',periods=3))


def test_calendar_constant_despite_truncated_prices():
    s=session_calendar('2025-05-01','2025-07-03')
    assert s.index.max()==pd.Timestamp('2025-09-30')
    f=calendar_features(s).loc[:'2025-07-03']
    assert verify_calendar(f)>5
    changed=f.copy()
    changed.iloc[-1,changed.columns.get_loc('cal_quarter_left')]-=1
    with pytest.raises(ValueError,match='FEATURE_DRIFT'):
        compare_features(f,changed)
    changed.iloc[0,0]=np.nan
    with pytest.raises(ValueError,match='MISSING_PATTERN'):
        compare_features(f,changed)


def test_intraday_exact_end_and_short_session(history):
    s=history.y.loc['2024-07-03':'2024-07-05']
    ix=[s.open_ts.iloc[0]+14*ONE,s.open_ts.iloc[1]+13*ONE,
        s.open_ts.iloc[0]+239*ONE,s.open_ts.iloc[1]+239*ONE]
    raw=pd.DataFrame({'a_close':[502.,504.,507.,499.],'b_close':[501.,503.,506.,498.]},index=ix)
    a=relabel(history,raw,15)
    assert a.y.loc[s.index[0],'y']==1 and pd.isna(a.y.loc[s.index[1],'y'])
    b=relabel(history,raw,240)
    assert pd.isna(b.y.loc[s.index[0],'y']) and b.y.loc[s.index[1],'y']==-1
    assert b.y.end_ts.loc[s.index[1]]==s.open_ts.iloc[1]+240*ONE
    with pytest.raises(ValueError,match='UNREGISTERED_HORIZON'):
        relabel(history,raw,10)


def test_all_days_score_counts_flats_not_missing():
    idx=schedule(BOUNDARY,'2025-03-31').index
    y=pd.Series(np.resize([1.,-1.,1.,0.],len(idx)),index=idx)
    y.iloc[0]=np.nan
    p=pd.DataFrame({'UP':1.,'HIST':.51,'A5':.49,'Z':np.where(y>0,.7,.2)},index=idx)
    cover=y.notna()
    cover.iloc[-1]=False
    table,summary,eligible,t=board(None,p,y,np.arange(len(y)),np.ones(len(y),bool),cover,'Z')
    assert summary['scheduled']==len(y) and summary['n']==len(y)-1
    assert summary['n_complete']==len(y)-2
    assert table.loc['Z','hits']==len(eligible)-summary['flat']
    assert table.at['Z','acc']==table.at['Z','hits']/len(eligible)
    assert table.at['Z','all_sessions']==table.at['Z','hits']/len(y)
    assert summary['distinct']==3 and summary['best']=='Z'
    table.loc['Z','hits']+=1
    with pytest.raises(AssertionError):
        independent_recount(p.loc[eligible],y.loc[eligible],table)


def test_selective_hides_no_losses():
    idx=pd.date_range('2025-01-02',periods=100)
    y=pd.Series([-1.]*60+[1.]*40,index=idx)
    p=pd.DataFrame({'UP':1.,'A5':.2},index=idx)
    gates=pd.DataFrame({'all':True,'some':y>0,'never':False},index=idx)
    spec=pd.DataFrame(dict(sid=gates.columns,id=['UP']*3))
    z=selective(p,gates,spec,y,np.arange(len(y))).set_index('sid')
    assert z.at['some','conditional']==1. and z.at['some','total']==.4
    assert z.at['some','total']==z.at['all','total']
    assert z.at['some','emitted']==40 and not z.at['some','eligible_cond']
    assert z.at['never','total']==0 and np.isnan(z.at['never','conditional'])
    assert z.at['never','conditional_lo']!=z.at['never','conditional_lo']


def test_dedup_includes_missing_outcome_date():
    p=pd.DataFrame(dict(A=[.51,.7,.1],B=[.5,.9,.4],C=[.6,.1,.2]))
    names,reduced=canonical_signals(p)
    assert names==dict(A='A',B='A',C='C') and distinct(p)==2
    assert list(reduced)==['A','C']
    p.loc[1,'C']=np.nan
    with pytest.raises(ValueError,match='EXPECTED_SIGNALS'):
        canonical_signals(p)


def test_year_slice_does_not_reset_account():
    d=schedule('2025-12-29','2026-01-06').index
    ix=intervals(d,pd.Timestamp('2025-12-26'))
    assert ix['2025'][-1]==ix['2026'][0]==pd.Timestamp('2025-12-31')
    curve=pd.Series([50000.,49000.,48000.,47000.,47500.,48000.,49000.],index=ix['both'])
    r=slice_stats(curve,ix['2026'])
    assert r['opening']==47000. and r['balance']==49000.
    assert r['ret']==pytest.approx(49000/47000-1)
    curve.iloc[-1]=np.nan
    with pytest.raises(ValueError,match='UNAVAILABLE'):
        slice_stats(curve,ix['both'])


def test_exposure_reference_uses_known_sessions_only():
    ix=pd.date_range('2025-01-01',periods=32)
    reference=pd.Series(CAPITAL*1.001**np.arange(32),index=ix)
    risk=pd.Series(.2,index=ix[1:])
    risk.iloc[21]=.6
    m=compare_exposure(reference,reference,risk)
    assert m.weight.iloc[:21].isna().all()
    assert m.weight.iloc[21]==pytest.approx(.2)
    assert m.weight.iloc[22]==pytest.approx((.2*20+.6)/21)
    assert m.matched.iloc[21]==pytest.approx(.0002)


def test_weekly_truncated_ends_and_separate_calendar_days():
    ix=schedule('2024-12-31',END).index
    a=pd.Series(CAPITAL*1.001**np.arange(len(ix)),index=ix)
    b=a*0+CAPITAL
    df=weekly_full(a,b)
    assert pd.Timestamp('2025-07-03') in set(df.end)
    assert df.end.iloc[-1]==pd.Timestamp('2026-11-27')
    assert df['edge_52w'].iloc[:51].isna().all()
    assert df['edge_52w'].iloc[51]==pytest.approx((a[df.end.iloc[51]]/a[df.start.iloc[0]]-1.)*100)
    r=calendar_roll(a,b)
    assert np.isnan(r.loc[r.end=='2025-07-11','edge_pp'].iloc[0])
    assert np.isfinite(r.loc[r.end=='2025-07-10','edge_pp'].iloc[0])
    assert r.end.iloc[-1]==END


def test_synthetic_accounts_and_costs(tmp_path):
    s=schedule(BOUNDARY,END)
    base=pd.Timestamp('2024-12-31')
    dates=s.index
    ix=pd.DatetimeIndex([base]).append(dates)
    # Quoted spread 0.4. Bid at the exit is 1002.8 and ask at entry is 1000.2.
    mid=np.ones((len(s),390))*1000.
    mid[:,60:]+=3.
    grid={'b_open':mid-.2,'a_open':mid+.2,'b_low':mid-.3,'a_high':mid+.3}
    params=CASES['base']
    ss={side:paths(grid,s,side,params) for side in (-1,1)}
    clock=np.full((len(s),2),4.)
    book=simulate(dates,clock,np.ones(len(dates)),ss,params)
    qty=book.qty.iloc[0]
    cash=((1002.8-1000.2-.3)-.2)*qty*4.
    assert book.net.iloc[0]==pytest.approx(cash*(1-.0005))
    assert book.exit_min.iloc[0]==385 and book.loc['2025-07-03','exit_min']==150
    bench=pd.Series(CAPITAL,index=ix)
    z=summarize(book,bench,intervals(dates,base),(s.close-s.open)//ONE)
    assert len(z)==3 and z[0]['pnl']==pytest.approx(z[1]['pnl']+z[2]['pnl'])
    assert z[0]['pnl']==pytest.approx(z[0]['gross']-z[0]['costs'])
    assert z[0]['active_period_n']==len(dates)-21
    audit_portfolio('base',book,s,bench,base,tmp_path)
    assert (tmp_path/'weekly.parquet').exists() and (tmp_path/'evidence.json').exists()
    assert pd.read_parquet(tmp_path/'chosen_base.parquet').index.equals(dates)


@pytest.mark.parametrize('bad',[False,True])
def test_prediction_receipt_overlapping_catalogues(tmp_path,history,monkeypatch,bad):
    """The small horizon suite can include controls absent from the main table and vice versa."""
    from scripts import fixed_experiment as exp
    from us500.core import save,read
    lock=dict(test_n=480,selections={m:'A1' for m in exp.MODES},
              filter_keys={m:['A1'] for m in exp.MODES})
    save(tmp_path/'frozen.json',lock)
    monkeypatch.setattr(exp,'verify_freeze',lambda root,deep=False:lock)
    monkeypatch.setattr(exp,'full_tape',lambda root:None)
    example=blind(history)
    monkeypatch.setattr(exp,'assemble',lambda raw,s:(example,pd.DataFrame(index=s.index)))
    monkeypatch.setattr(exp,'train_sample',lambda root:history)
    monkeypatch.setattr(exp,'verify_calendar',lambda x:1)
    monkeypatch.setattr(exp,'batches',lambda root,queries,jobs:({},pd.DataFrame({'fit':[1]})))
    monkeypatch.setattr(exp,'forecast_scale',lambda *args:None)
    def panel(root,d,mode,values,keys):
        d.outer(0)
        frame=pd.DataFrame({'A1':.6,'A2':.3,'BIG':.1},index=d.ix)
        return frame,pd.DataFrame({'chosen':['A1']}),frame.iloc[d.q].gt(.5),pd.DataFrame({'threshold':[.5]})
    monkeypatch.setattr(exp,'forecast_panel',panel)
    def other(root,queries,jobs,out):
        for name in ['t60','t240']:
            pd.DataFrame({'BIG':.1,'A2':.3,'A1':.6},index=queries[0].index).to_parquet(out/(name+'.parquet'))
    monkeypatch.setattr(exp,'predict_other',other)
    def small(root,raw,d,out):
        (out/'other').mkdir()
        for name in ['oc','h01','h04']:
            pd.DataFrame({'SMALL':.9,'A1':.6,'A2':.7 if bad else .3},
                         index=d.ix[d.q]).to_parquet(out/'other'/(name+'.parquet'))
    monkeypatch.setattr(exp,'issue_other',small)
    if bad:
        with pytest.raises(AssertionError):
            exp.predict(tmp_path,1)
        assert not (tmp_path/'predictions/receipt.json').exists()
    else:
        exp.predict(tmp_path,1)
        assert 'other/oc.parquet' in read(tmp_path/'predictions/receipt.json')['files']
    with pytest.raises(ValueError,match='TEST_ALREADY_OPENED'):
        exp.predict(tmp_path,1)


def test_pipeline_order_and_no_overwrite(tmp_path):
    from scripts.fixed_pipeline import commands
    inputs=tmp_path/'inputs'
    (inputs/'quotes').mkdir(parents=True)
    (inputs/'legacy_slots.json').write_text('{}',encoding='utf-8')
    steps=commands(inputs,tmp_path/'results',tmp_path/'export',3)
    assert [args[0] for name,args in steps if name=='fixed_experiment']==['freeze','predict','independent','replay']
    assert [name for name,args in steps][-5:]==['fixed_metrics','fixed_cash','fixed_verify','fixed_db','fixed_view']
    with pytest.raises(FileExistsError):
        commands(inputs,inputs,tmp_path/'export',2)


def test_offline_page_archive_and_fields(tmp_path):
    from scripts.fixed_view import render,table,CASH_FIELDS,VIEW_FIELDS
    import gzip,base64,json,re
    from pathlib import Path
    p=Path(__file__).resolve().parents[1]/'scripts/fixed.html'
    fields=table(pd.DataFrame({'a':[.8,np.nan],'b':['ą','ć']}))
    data=dict(table=fields,x='</script><script>unexpected()</script>')
    html=tmp_path/'example.html'
    render(data,p,html)
    text=html.read_text(encoding='utf-8')
    assert 'unexpected()' not in text and 'connect-src \'none\'' in text
    assert '__FIXED_PAYLOAD__' not in text
    assert len(set(CASH_FIELDS))==len(CASH_FIELDS) and len(set(VIEW_FIELDS))==len(VIEW_FIELDS)
    packed=re.search('id="data"[^>]+>([^<]+)<',text)[1]
    result=json.loads(gzip.decompress(base64.b64decode(packed)))
    assert result==data and result['table']['data'][1][0] is None

@pytest.mark.parametrize('bad',[False,True])
def test_sql_independent_totals_and_corruption(bad):
    import duckdb
    from scripts.fixed_db import insert,recount
    ix=pd.DatetimeIndex(['2025-01-02','2025-01-03','2025-01-06','2026-03-10','2026-03-11'])
    truth=pd.DataFrame(dict(panel='full',session_date=ix,actual=[1.,np.nan,0.,-1.,1.],
                           complete=[True,False,True,True,False]))
    p=pd.DataFrame(dict(panel='full',id='UP',session_date=ix,score=[.50,.90,.70,.70,.80]))
    r=pd.DataFrame(dict(panel='full',id='UP',period=['both','2025','2026'],scheduled=[5,3,2],n=[4,2,2],
                     hits=[2,1,0 if bad else 1],acc=[.5,.5,.5],rate_complete=[1/3,.5,0.]))
    with duckdb.connect(':memory:') as db:
        insert(db,'predictions',p,True)
        insert(db,'outcomes',truth,True)
        insert(db,'ranking',r,True)
        if bad:
            with pytest.raises(ValueError,match='SQL_RECOUNT'):
                recount(db)
        else:
            assert recount(db)==3
            assert db.execute('select count(*) from daily where correct is null').fetchone()[0]==1

def test_independent_reference_unit_reinvestment():
    from scripts.fixed_verify import spy_units
    idx=pd.to_datetime(['2024-12-31','2025-01-02','2025-01-03'])
    nav=pd.DataFrame({'nav_usd':[100.,99.,102.],'distribution_usd':[0.,1.,0.]},index=idx)
    fx=pd.Series([4.,4.5],index=idx[[0,2]])
    levels=spy_units(idx,CAPITAL,nav,fx)
    np.testing.assert_allclose(levels,[50000.,50000.,125.*100./99.*102.*4.5])


def test_ledger_verifier_stressed_spread_and_tampering():
    from scripts.fixed_verify import verify_costs
    from us500.guardian import POLICY
    s=schedule('2025-01-02','2025-01-03')
    ix=s.index
    prices=np.ones((len(s),390))*1000.
    grid={'b_open':prices-.25,'a_open':prices+.25,'b_low':prices-.25,'a_high':prices+.25}
    q=pd.DatetimeIndex([t+k*ONE for t in s.open for k in (1,385)])
    tape=pd.DataFrame({'b_open':999.75,'a_open':1000.25},index=q)
    fx=pd.Series(4.,index=ix)
    for k,mult in [('base',1.),('stress',2.)]:
        mapping={j:paths(grid,s,j,CASES[k]) for j in (1,-1)}
        book=simulate(ix,np.full((2,2),4.),[1,-1],mapping,CASES[k])
        book['canonical']='test'
        assert verify_costs(book,tape,s,fx,POLICY,mult)['positions']==2
        book.loc[ix[0],'net']+=10
        with pytest.raises(AssertionError):
            verify_costs(book,tape,s,fx,POLICY,mult)

def test_model_identifiers_are_preserved_across_export(tmp_path):
    from scripts.fixed_metrics import ordered_registry
    r=pd.DataFrame({'id':['a','b'],'algo':['tree','rule']}).set_index('id')
    p=pd.DataFrame({'b':[.5],'a':[.9]})
    ordered_registry(r,p).to_parquet(tmp_path/'specs.parquet')
    z=pd.read_parquet(tmp_path/'specs.parquet').reset_index()
    assert z.id.tolist()==['b','a'] and z.algo.tolist()==['rule','tree']
    with pytest.raises(ValueError,match='ROSTER'):
        ordered_registry(r,p[['a']])
    with pytest.raises(ValueError,match='ROSTER'):
        ordered_registry(r,p[['a','a']])
