"""Assemble a local analytical database from versioned reports and independently recount it.
No remote extension, query text or SQL identifier is supplied by a data provider.
"""
from pathlib import Path
import sys,json,re,os
import numpy as np
import pandas as pd
import duckdb
from us500.core import read,save,now,digest,require,PLAN
from us500.lock import verify,verify_files

def frame(c,name,df,append=False,**attrs):
    require(re.fullmatch('[a-z_]+',name) and df.columns.is_unique,'SQL_KEYS')
    v=df.assign(**attrs) if attrs else df
    c.register('af_current',v)
    try:
        stmt=('INSERT INTO '+name+' BY NAME ' if append else 'CREATE TABLE '+name+' AS ')
        c.execute(stmt+'SELECT * FROM af_current')
    finally:c.unregister('af_current')

def long(c,name,df,col='p_up',key='id',**attrs):
    # Bound peak memory instead of melting millions of observations at once.
    for i in range(0,len(df.columns),192):
        v=df.iloc[:,i:i+192]
        f=pd.DataFrame({'date':np.tile(v.index.values,len(v.columns)),
              key:np.repeat(v.columns.to_numpy(),len(v)),col:v.to_numpy().T.reshape(-1)})
        frame(c,name,f,append=i>0,**attrs)

def catalog(c,lab,registry,order):
    meta=lab/'research/development'
    log=[];plans=[];fold=[]
    for source,sha in read(meta/'plan.json')['base'].items():
        root=lab/'research'/source
        plan=read(root/'plan.json');rec=read(root/'receipt.json')
        require(digest(root/'receipt.json')==sha and rec['plan']==digest(root/'plan.json'),'BROKEN_RECEIPT')
        plans.append(dict(series=source,start_utc=plan['utc'],end_utc=rec['utc'],inputs=plan['data'],
            hash_plan=rec['plan'],hash_receipt=sha,hash_output=rec['pred'],
            mechanism=plan['note'],scheduled=len(plan['specs']),attempted=len(rec['trials'])))
        f=pd.read_csv(root/'folds.csv')
        require((f.embargo>=1).all(),'NO_EMBARGO')
        fold.append(f.assign(series=source))
        for t in rec['trials']:
            log.append(dict(id=t['spec']['id'],series=source,started=t['started'],status=t['status'],seconds=t['seconds'],
                warnings=json.dumps(t.get('warnings',[])),sha=t.get('sha256'),emitted=t.get('emitted')))
    data=[]
    for num,k in enumerate(order,1):
        m=registry[k]
        data.append(dict(id=k,development_rank=num,family=m['family'],series=m['series'],
          algorithm=m['algo'],inputs=m['group'],months=m['window'],refresh_months=m['step'],
          title=m['title'],seed=m['seed'],params=json.dumps(m['params'],ensure_ascii=False),
          recipe=json.dumps(m,ensure_ascii=False),seconds=m['seconds'],status='OK'))
    require(len(data)==len(registry) and set(k['id'] for k in log if k['status']=='OK')==
            set(k for k in registry if registry[k]['series'] not in ['meta','legacy']),'TRIAL_COVERAGE')
    frame(c,'model_registry',pd.DataFrame(data))
    frame(c,'trial_log',pd.DataFrame(log))
    frame(c,'research_stages',pd.DataFrame(plans))
    frame(c,'folds',pd.concat(fold,ignore_index=True))

def compare_tables(lab,phases,alt):
    meta=lab/'research/development'
    picks=read(lab/'locked/choices.json')
    z=pd.read_csv(meta/'leaderboard.csv').set_index('id')
    base=['family','title','algo','group','window','step','series']
    metrics=['n','hits','acc','coverage','balanced','recall_up','recall_down','brier','ece','log_loss',
         'mcc','roc_auc','lo','hi','n_eff','delta_UP','lo_UP','hi_UP','delta_A5','p_joint','p_adjusted']
    out=z[base+['utility','worst','y2023','y2024','y2025']].copy()
    out.insert(0,'primary',out.index==picks['primary'])
    out.insert(0,'dev_rank',np.arange(1,len(out)+1))
    for phase in phases:
        root=meta if phase=='development' else lab/'test/forward'
        b=pd.read_csv(root/'leaderboard.csv',index_col='id')
        out=out.join(b[metrics].add_prefix(phase+'_'))
        if alt:
            t=pd.read_csv(lab/'replication'/(phase+'.csv'),index_col='id')
            out=out.join(t[metrics].add_prefix('oanda_'+phase+'_'))
    return out

def make(lab,dest,final):
    if final:
        verify(lab)
        for folder in ('test','report/test','report/history'):
            receipt=read(lab/folder/'receipt.json')
            verify_files(lab/folder,receipt.get('hashes',receipt.get('measurements',{})))
    meta=lab/'research/development'
    registry=read(meta/'specs.json')
    phases=['development']+(['test'] if final else [])
    latest=lab/'test' if final else lab
    latest_pred=latest/'forward' if final else meta
    latest_sel=latest/'selective' if final else lab/'research/selective'
    key=read(lab/'locked/choices.json')['primary']
    history=lab/'report'/('history' if final else 'history_development')
    alt=final and (lab/'replication/receipt.json').is_file()
    if alt:verify_files(lab/'replication',read(lab/'replication/receipt.json')['files'])
    dest.mkdir(exist_ok=False,parents=True)
    file=dest/'EXPERIMENT_LOG.duckdb'
    c=duckdb.connect(str(file),config={'threads':2,'memory_limit':'2500MB','enable_external_access':False})
    c.execute("SET TimeZone='UTC'")
    c.execute('BEGIN')
    comparison=compare_tables(lab,phases,alt)
    comparison.to_csv(dest/'MODEL_LEADERBOARD.csv',index_label='id')
    comparison.to_csv(dest/'MODELE_PL.csv',sep=';',decimal=',',encoding='utf-8-sig',index_label='id')
    order=comparison.index
    catalog(c,lab,registry,order)
    score=pd.read_parquet(latest_pred/'OOF.parquet')
    require(set(order)==set(score),'REGISTRY')
    ix=score.index[score.index>=PLAN['oos_start']]
    long(c,'probabilities',score.loc[ix,order])
    print(now(),'primary predictions',len(ix)*len(order),flush=True)
    fields=[]
    for name in phases:
        root=lab if name=='development' else lab/'test'
        rep=lab/'report'/name
        verify_files(rep,read(rep/'receipt.json')['measurements'])
        pred=meta if name=='development' else root/'forward'
        sel=lab/'research/selective' if name=='development' else root/'selective'
        weights=lab/'locked' if name=='development' else root
        days=pd.read_parquet(rep/'days.parquet').reset_index()
        for col in days.select_dtypes(include=['category']):days[col]=days[col].astype('string')
        frame(c,'sessions',days,append=name=='test',phase=name)
        fields.append(days.assign(phase=name))
        for table,d in [('segments',pd.read_parquet(rep/'segments.parquet')),
                        ('calibration',pd.read_parquet(rep/'calibration.parquet')),
                        ('attribution',pd.read_csv(weights/'feature_importance.csv')),
                        ('errors_by_group',pd.read_csv(rep/'breakdown.csv',dtype={'tag':str})),
                        ('market_states',pd.read_csv(rep/'serial.csv')),('drift',pd.read_csv(rep/'drift.csv')),
                        ('price_quality',pd.read_csv(rep/'price_quality.csv')),
                        ('horizon_scores',pd.read_csv(root/'horizons/scores.csv')),
                        ('selectivity',pd.read_csv(sel/'frontier.csv')),
                        ('rolling_seven',pd.read_csv(history/('rolling_'+name+'.csv'))),
                        ('risk',pd.read_csv(root/'risk/performance.csv')),('weekly',pd.read_csv(root/'risk/weeks.csv')),
                        ('equity',pd.read_csv(root/'risk/equity.csv')),('random_books',pd.read_csv(root/'risk/random.csv')),
                        ('direction_points',pd.read_parquet(root/'risk/raw_direction.parquet'))]:
            frame(c,table,d,append=name=='test',phase=name)
        for j,trade in enumerate(sorted((root/'risk').glob('trades_*.parquet'))):
            frame(c,'ledger',pd.read_parquet(trade).reset_index(),append=name=='test' or j>0,phase=name)
        z=pd.read_csv(pred/'leaderboard.csv')
        z=z.drop(columns=[v for v in ['seconds','y2023','y2024','y2025'] if v in z])
        frame(c,'scores',z,append=name=='test',phase=name)
    vals=pd.concat(fields,ignore_index=True)
    vals.to_csv(dest/'SESJE_PL.csv',sep=';',decimal=',',encoding='utf-8-sig',index=False)
    require(vals.date.tolist()==ix.tolist(),'INCONSISTENT_HISTORIES')
    frame(c,'choices',pd.read_csv(latest_pred/'choices.csv'))
    frame(c,'daily_effects',pd.read_parquet((lab/'test' if final else lab/'locked')/'local.parquet').reset_index())
    frame(c,'monthly_fits',pd.DataFrame([dict(month=when,id=key,train_start=f['training_start'],last=f['training_last'],
        n=f['n'],cal_n=f['cal_n'],state=json.dumps(f,ensure_ascii=False))
        for when,f in read((lab/'test' if final else lab/'locked')/'champion.json')['months'].items()]))
    decision=pd.read_parquet(latest_sel/'decisions.parquet').loc[ix]
    long(c,'gates',decision,'accepted','sid')
    print(now(),'selective decisions',decision.size,flush=True)
    frame(c,'training_history',pd.read_parquet(history/'historical.parquet').reset_index())
    frame(c,'annual_coverage',pd.read_csv(history/'calendar.csv'))
    for table,file0 in [('technical_replay','rehearsal/reconstruction.csv'),('null_max','controls/max_test.csv'),
         ('negative_controls','controls/controls.csv'),('control_refits','controls/refits.csv')]:
        frame(c,table,pd.read_csv(lab/file0))
    z=pd.read_parquet(latest/'stage/features.parquet')
    frame(c,'features',z.reset_index())
    fit=z.loc[z.index<'2026']
    frame(c,'feature_coverage',pd.DataFrame({'feature':fit.columns,'count':fit.count().values,
          'unique':fit.nunique().values,'missing_rate':fit.isna().mean().values}))
    frame(c,'calendar',pd.concat([pd.read_csv(lab/'data'/name/'calendar.csv') for name in (['development','sealed'] if final else ['development'])],ignore_index=True))
    hbooks=[];events=[]
    for tag in read(lab/'horizons/picks.json'):
        for name in phases:
            h=(lab if name=='development' else lab/'test')/'horizons'
            t=pd.read_parquet(h/(tag+'_targets.parquet'))
            t=t.loc[t.index.isin(ix)]
            t=t.loc[t.index>='2026'] if name=='test' else t.loc[t.index<'2026']
            f=pd.read_parquet(h/(tag+'.parquet')).reindex(t.index)
            events.append(t.reset_index().assign(horizon=tag,phase=name))
            hbooks.append(f.reset_index().melt(id_vars='date',var_name='id',value_name='p_up').assign(horizon=tag,phase=name))
    frame(c,'horizon_events',pd.concat(events,ignore_index=True))
    frame(c,'horizon_probabilities',pd.concat(hbooks,ignore_index=True))
    docs=['data/audit.json','prefix.json','research/development/plan.json','research/selective/plan.json',
          'locked/choices.json','locked/development_inference.json','risk/design.json','horizons/picks.json',
          'controls/audit.json','rehearsal/audit.json','spy.json','fx.json']
    if final:docs+=['freeze.json','test/inference.json','opened.json','test/receipt.json']
    if alt:
        docs+=['replication/design.json','replication/audit.json']
        raw=lab/'replication'
        extra=pd.read_parquet(raw/'forecasts.parquet')
        long(c,'external_probabilities',extra.loc[extra.index>=PLAN['oos_start']])
        extern=pd.read_parquet(raw/'labels.parquet')[['y','eligible','issue','end_ts','ord']]
        frame(c,'external_sessions',extern.loc[extern.index>=PLAN['oos_start']].reset_index())
        frame(c,'external_scores',pd.concat([pd.read_csv(raw/(p+'.csv')).assign(phase=p) for p in phases],ignore_index=True,sort=False))
        frame(c,'external_coverage',pd.read_csv(history/'external_calendar.csv'))
        frame(c,'common_dates',pd.read_csv(history/'same_dates.csv'))
    frame(c,'manifests',pd.DataFrame([dict(path=k,sha256=digest(lab/k),contents=(lab/k).read_text(encoding='utf-8')) for k in docs]))
    c.execute("""CREATE VIEW forecasts AS SELECT s.phase, p.date,p.id,p.p_up,
         CASE WHEN p.p_up IS NULL THEN 'MISSING' WHEN p.p_up>=0.5 THEN 'UP' ELSE 'DOWN' END AS prediction,
         s.issue,s.cutoff,s.end_ts,s.eligible,s.y,
         CASE WHEN NOT s.eligible THEN NULL
              WHEN s.y>0 AND p.p_up>=0.5 OR s.y<0 AND p.p_up<0.5 THEN 1 ELSE 0 END AS hit
         FROM probabilities p JOIN sessions s USING(date)""")
    c.execute("""CREATE VIEW filtered_forecasts AS SELECT s.phase,g.date,g.sid,s.id,g.accepted,
        CASE WHEN NOT g.accepted THEN 'ABSTAIN' WHEN f.p_up>=0.5 THEN 'LONG' ELSE 'SHORT' END AS decision,
        f.eligible,f.y,CASE WHEN NOT f.eligible THEN NULL WHEN g.accepted THEN f.hit ELSE 0 END AS hit
        FROM gates g JOIN sessions e USING(date) JOIN selectivity s ON g.sid=s.sid AND e.phase=s.phase
        JOIN forecasts f ON f.id=s.id AND f.date=g.date""")
    c.execute('COMMIT')
    c.execute('CHECKPOINT')
    c.close()
    proof=check(file,key)
    proof['files']={f.name:digest(f) for f in dest.iterdir() if f.is_file()}
    save(dest/'audit.json',proof)
    print('EXPORTED',proof['matched'],file.stat().st_size,flush=True)

def check(file,key):
    c=duckdb.connect(str(file),read_only=True,config={'threads':2,'enable_external_access':False,'memory_limit':'2500MB'})
    q=lambda sql:c.execute(sql).fetchone()[0]
    matches={}
    for view,table,idcol in [('forecasts','scores','id'),('filtered_forecasts','selectivity','sid')]:
        m=c.execute(f"""WITH recount AS (SELECT {idcol},phase,sum(hit) AS correct,count(hit) AS eligible_n
            FROM {view} GROUP BY 1,2)
            SELECT count(*),sum(eligible_n),sum((coalesce(correct,-1)<>hits OR eligible_n<>n OR hits IS NULL)::INT)
            FROM recount FULL OUTER JOIN {table} USING ({idcol},phase)""").fetchone()
        require(m[2]==0 and m[0]==q('select count(*) from '+table),'SQL_VALIDATION '+table)
        matches[view]=dict(models_periods=m[0],evaluated=m[1])
    require(q('SELECT COUNT(*) FROM sessions WHERE issue>=open_ts OR cutoff>issue OR open_ts>=end_ts')==0,'CLOCK')
    require(q('SELECT COUNT(*) FROM folds WHERE last_target>=first_issue OR embargo<1')==0,'FIT_CLOCK')
    require(q('SELECT COUNT(*) FROM probabilities WHERE p_up IS NULL OR p_up>1 OR p_up<0')==0,'SCORE_DOMAIN')
    require(q('SELECT COUNT(*) FROM probabilities')==q('SELECT COUNT(*) FROM sessions')*q('SELECT COUNT(*) FROM model_registry'),'MISSING_PREDICTIONS')
    require(q('SELECT COUNT(*) FROM (SELECT id,date FROM probabilities GROUP BY 1,2 HAVING count(*)>1)')==0,'DUPLICATES')
    require(q('SELECT COUNT(*) FROM ledger WHERE abs(opening+net-equity)>.00001')==0,'LEDGER_ARITHMETIC')
    if q("select count(*) from information_schema.tables where table_name='external_scores'"):
        m=c.execute("""WITH counts AS (SELECT id, CASE WHEN p.date>='2026-01-01' THEN 'test' ELSE 'development' END AS phase,
            sum(CASE WHEN y>0 AND p_up>=0.5 OR y<0 AND p_up<0.5 THEN 1 ELSE 0 END) AS correct, count(*) AS eligible_n
            FROM external_probabilities p JOIN external_sessions s USING(date) WHERE s.eligible GROUP BY 1,2)
            SELECT count(*),sum(eligible_n),sum((coalesce(correct,-1)<>hits OR eligible_n<>n OR hits IS NULL)::INT)
            FROM counts FULL OUTER JOIN external_scores USING(id,phase)""").fetchone()
        require(m[2]==0 and m[0]==q('SELECT COUNT(*) FROM external_scores'),'ALT_SQL')
        matches['external']=dict(models_periods=m[0],evaluated=m[1])
    info=dict(utc=now(),primary=key,models=q('select count(*) from model_registry'),
        tables=q('select count(*) from information_schema.tables'),matched=matches,
        ledger_rows=q('select count(*) from ledger'),status='MATCH')
    c.close()
    return info

if __name__=='__main__':
    make(Path(sys.argv[1]),Path(sys.argv[2]),'--test' in sys.argv)
