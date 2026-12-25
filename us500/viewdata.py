"""Build a self-contained offline dashboard in Polish. The generated file is private."""
import base64,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from .core import PLAN,ROOT,read,require,save,digest,now,schedule
from .summary import phase
from .metrics import hit
from .selective import GOALS,COVERAGE

FIELDS='id n hits acc coverage balanced tp tn fp fn precision_up precision_down recall_up recall_down f1_up f1_down roc_auc mcc brier log_loss ece lo hi n_eff delta_UP lo_UP hi_UP p_UP delta_A5 p_joint p_adjusted'
SCORES='sid id gate nominal n emitted hits coverage acc selective up_cond matched delta_up delta_timing cond_lo cond_hi total_lo total_hi selected_blocks'
DAYS='date eligible y pre o c bps session_len regime p confidence disagreement spread_in spread_out pre_gap missing_block vote_up mag_med mag_mean range_med range_mean expected_bps predicted directional q05 q95 actual_move actual_range'
OTHER='horizon label id n hits acc balanced brier lo hi delta_up nonoverlap acc_nonoverlap'

def fields(frame,keep=None,records=False):
    df=frame[keep.split()] if keep else frame
    return json.loads(df.to_json(orient='records' if records else 'split',index=False,double_precision=8,date_format='iso',force_ascii=False))

def rows(frame,keep=None):return fields(frame,keep,True)

def binary(p):
    data=p.to_numpy().T
    # Reserve 65535 for a missing reading; preserve every threshold decision in the compact view.
    clipped=(data.clip(0,1)*65534.).round()
    fixed=np.where(data>=.5,np.maximum(clipped,32767.),np.minimum(clipped,32766.))
    fixed=np.where(np.isfinite(data),fixed,65535.).astype('<u2')
    require(np.array_equal((fixed>=32767)&(fixed<65535),data>=.5),'PACKED_DIRECTIONS')
    return base64.b64encode(fixed.tobytes(order='C')).decode('ascii')

def metrics(lab,final,ids):
    name='test' if final else 'development'
    root=lab/'test' if final else lab
    meta=root/'forward' if final else lab/'research/development'
    sel=root/'selective' if final else lab/'research/selective'
    rep=lab/'report'/name
    picks=read(lab/'locked/choices.json')
    key=picks['primary']
    p=pd.read_parquet(meta/'OOF.parquet')
    z=pd.read_csv(meta/'leaderboard.csv',index_col=0)
    require(z.index.equals(ids),'MODEL_ORDER')
    dt=pd.read_parquet(rep/'days.parquet')
    p=p.loc[dt.index,ids]
    include=dt.eligible.to_numpy()
    good=hit(dt.y.values[include],p.values[include])
    require(np.array_equal(good.sum(0),z.hits.values),'VIEW_HITS')
    day=dt.reset_index()
    day['date']=day.date.dt.strftime('%Y-%m-%d')
    for s,k in [('first','open_ts'),('last','end_ts'),('cut','cutoff')]:
        day[s]=day[k].dt.strftime('%H:%M')
    new=read(rep/'receipt.json')
    summary={k:new[k] for k in ['n','calendar','models','distinct_directions','distinct_scores','eligible_predictions']}
    risk=root/'risk'
    perf=pd.read_csv(risk/'performance.csv')
    curves=pd.read_csv(risk/'equity.csv')
    seeds=pd.read_csv(risk/'random.csv')
    random=seeds.loc[seeds.status=='SCENARIO','ret']
    weeks=pd.read_csv(risk/'weeks.csv')
    trades=pd.read_parquet(risk/'trades_base.parquet')
    tc=trades[trades.model==key].reset_index()
    tc['date']=pd.to_datetime(tc.date).dt.strftime('%Y-%m-%d')
    stress=perf[(perf.id==key)|perf['case'].isin(['base','passive'])]
    diagnostics=pd.read_parquet(risk/'raw_direction.parquet')
    raw=diagnostics[(diagnostics.id.isin(['UP','DOWN','A5',key]))]
    choices=read(lab/'horizons/picks.json')
    hz=pd.read_csv(root/'horizons/scores.csv')
    h=hz.loc[hz.apply(lambda t:choices[t.horizon]==t.id,axis=1)].copy()
    h['up_rate']=h.acc-h.delta_up
    sselect=pd.read_csv(sel/'frontier.csv')
    drift=pd.read_csv(rep/'drift.csv')
    streaks=pd.read_csv(rep/'streaks.csv')
    if not streaks.empty:
        streaks=streaks.loc[~streaks.correct].sort_values('n',ascending=False).head(6)
    prob=read(root/'inference.json') if final else read(lab/'locked/development_inference.json')
    proof=read(root/'forward/audit.json') if final else read(lab/'controls/audit.json')
    return dict(summary=summary,days=rows(day,DAYS+' first last cut'),P=binary(p),stat=fields(z.reset_index(),FIELDS),
      ci=prob,select=fields(sselect,SCORES),targets=rows(h,OTHER+' up_rate'),horizons=fields(hz,OTHER),
      performance=rows(stress),equity=fields(curves),weeks=rows(weeks[weeks.model==key],'start end portfolio reference edge_pp gap_pp status'),
      trades=rows(tc,'date signal status qty planned net equity minutes spread_pln slip_pln fee_pln fx_pln'),
      random=rows(random.quantile([.05,.5,.95]).rename('r').reset_index()),raw=rows(raw),
      importance=rows(pd.read_csv((root if final else lab/'locked')/'feature_importance.csv')),
      prices=rows(pd.read_csv(rep/'price_quality.csv')),interval=read(rep/'interval.json'),
      serial=rows(pd.read_csv(rep/'serial.csv')),streak=rows(streaks),proof=proof,
      drift=rows(drift.sort_values('month').groupby('field').tail(1).sort_values('psi',ascending=False)),
      calibration=rows(pd.read_parquet(rep/'calibration.parquet',filters=[('id','=',key)])),
      year=rows(pd.read_csv(rep/'breakdown.csv').query("dimension=='year'"),'tag n hits acc balanced brier'))


def cross(lab,output,final):
    hist=lab/'report'/('history' if final else 'history_development')
    if not (hist/'receipt.json').exists():return
    output['years']=rows(pd.read_csv(hist/'calendar.csv'))
    for tag,name in [('dev','development')]+([('test','test')] if final else []):
        roll=pd.read_csv(hist/('rolling_'+name+'.csv'))
        output[tag]['rolling7']=rows(roll,'date portfolio reference edge_pp status')
    ext=lab/'replication'
    if not final or not (ext/'receipt.json').exists():return
    prob=pd.read_parquet(ext/'forecasts.parquet')
    y=pd.read_parquet(ext/'labels.parquet')
    require(y.index.equals(prob.index),'ALT_KEY')
    source=ext/'provenance.json'
    require(digest(source)==read(ext/'design.json')['source'],'CROSS_FEED_METADATA')
    receipt=read(source)
    output['extqc']={k:receipt[k] for k in ['additional','parts']}
    output['otherYears']=rows(pd.read_csv(hist/'external_calendar.csv'))
    output['common']=rows(pd.read_csv(hist/'same_dates.csv'))
    for tag,name in [('dev','development'),('test','test')]:
        table=pd.read_csv(ext/(name+'.csv'))
        idx=(y.index>='2026') if tag=='test' else (y.index>='2023')&(y.index<'2026')
        frame=prob.loc[idx,list(table.id)]
        good=idx&y.eligible.to_numpy(bool)
        require(np.array_equal(hit(y.y.values[good],prob.loc[good,table.id].values).sum(0),table.hits.values),'ALTERNATIVE_HITS')
        target=y.loc[idx,['y','eligible']].reset_index()
        target['date']=target.date.dt.strftime('%Y-%m-%d')
        output[tag]['external']=dict(stat=fields(table,FIELDS),P=binary(frame),days=rows(target))

def build(lab,html,development_only=False):
    audit=read(lab/'data/audit.json')
    quality={k:audit[k] for k in ['source','data_class','qa','split']}
    for part in ('development','sealed'):
        calendar=pd.read_csv(lab/'data'/part/'calendar.csv')
        missing=calendar[calendar.within_source&~calendar.eligible]
        quality['split'][part]['gaps']=rows(missing,'date has_open has_close observed expected')
        quality['split'][part]['rth']=read(lab/'data'/part/'RTH/status.json')
    proxy='Tickstory' in audit['source']
    quality['alt']=proxy
    quality['tick_n']=sum(v.get('rows',0) for v in audit['inputs'].values() if isinstance(v,dict)) if proxy else None
    quality['clock']=read(lab/'data/same_source.json') if (lab/'data/same_source.json').exists() else None
    meta=lab/'research/development'
    board=pd.read_csv(meta/'leaderboard.csv')
    ids=pd.Index(board.id)
    models=read(meta/'specs.json')
    info=board[['id','title','family','algo','group','window','step','series','seconds','utility','worst','y2023','y2024','y2025']].copy()
    info['params']=[json.dumps(models[k]['params'],ensure_ascii=False,separators=(',',':')) for k in ids]
    info['plan']=[models[k]['seed'] for k in ids]
    versions=read(lab/'locked/choices.json')
    audit=read(lab/'rehearsal/audit.json')
    plan=read(lab/'freeze.json') if (lab/'freeze.json').exists() else {}
    output=dict(transfer=(lab/'transfer.json').exists(),quality=quality,created=now(),models=fields(info),choices=versions,goals=GOALS,
      coverage=COVERAGE,profile=read(ROOT/'profiles/risk.json'),replay=audit,
      stamp=plan.get('timestamp_utc'),checksum=digest(lab/'freeze.json') if plan else None,
      opening=read(lab/'opened.json').get('utc') if not development_only else None,prefix=read(lab/'prefix.json'),
      tests=rows(pd.read_csv(lab/'controls/controls.csv')),maxTest=rows(pd.read_csv(lab/'controls/max_test.csv')),
      dev=metrics(lab,False,ids),test=None if development_only else metrics(lab,True,ids))
    if not development_only:
        require(plan['champions']==versions and read(lab/'test/receipt.json')['manifest']==output['checksum'],'WRONG_MANIFEST')
    cross(lab,output,not development_only)
    template=(ROOT/'us500/app.html').read_text(encoding='utf-8')
    data=json.dumps(output,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    require(template.count('/*REPORT*/')==1,'HTML_TEMPLATE')
    html.parent.mkdir(parents=True,exist_ok=True)
    html.write_text(template.replace('/*REPORT*/',data),encoding='utf-8')
    print('DASHBOARD',html.stat().st_size,digest(html))

if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]),'--dev' in sys.argv)

