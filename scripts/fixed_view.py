"""Private, network-free report and Polish CSV exports from completed fixed forecasts only."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import math
import numpy as np
import pandas as pd
from us500.core import (now, digest, read, save, require, schedule)
from us500.lock import verify_files
from us500.metrics import direction
from scripts.history_comparison import encode_signs, decode_signs
from scripts.fixed_experiment import (LABELS, HORIZONS, MODES, BOUNDARY, END, PERIODS, PRIMARY, checks, hashes)

VIEW_FIELDS=['id','rank','n','hits','acc','lo','hi','balanced','recall_up','recall_down','brier','roc_auc',
             'up_share','delta_UP','delta_A5','lo_UP','hi_UP','p_adjusted','n_complete','rate_complete']
CASH_FIELDS=['id','ret','pnl','costs','maxdd','exposure','halt','halted','blocked','trades','expectancy',
             'win_rate','gross','pf','sharpe','vol','es05','matched','on_matched','edge_matched','active_period_n',
             'stops','quote_breaks','max_risk','net_ex_best3','slippage','spread','commission','fx_cost',
             'calmar','sortino','cagr','worst','avg_win','avg_loss']
CSV={'rank':'miejsce','selected':'wybrany_przed_testem','title':'opis','family':'rodzina','algo':'metoda',
     'group':'cechy','n':'ocenione_sesje','hits':'trafienia','scheduled':'zaplanowane','required':'prog_75',
     'missing_hits':'brakujace_trafienia','acc':'trafnosc','lo':'CI_dol','hi':'CI_gora','balanced':'zrownowazona',
     'delta_UP':'roznica_wzgledem_UP','delta_A5':'roznica_wzgledem_A5','p_adjusted':'p_skorygowane',
     'rate_complete':'trafnosc_bez_luk','n_complete':'sesje_bez_luk','all_sessions':'trafnosc_kalendarz',
     'recall_up':'czulosc_wzrost','recall_down':'czulosc_spadek','up_share':'udzial_prognoz_wzrostu',
     'roc_auc':'AUC','brier':'Brier','ret':'stopa_netto','maxdd':'max_obsuniecie','pnl':'wynik_PLN',
     'trades':'liczba_transakcji','costs':'koszty_PLN','halted':'blokada','exposure':'ekspozycja'}
EXPORT_FIELDS=['rank','n','scheduled','hits','required','missing_hits','acc','lo','hi','balanced','delta_UP',
               'delta_A5','p_adjusted','recall_up','recall_down','up_share','roc_auc','brier','n_complete',
               'rate_complete','all_sessions']


def table(frame,cols=None,precision=7):
    frame=frame if cols is None else frame[cols]
    require(frame.columns.is_unique,'DUPLICATE_FIELDS')
    view=frame.to_json(orient='split',index=False,double_precision=precision,date_format='iso',force_ascii=False)
    return json.loads(view)


def pl(frame,file,index=False):
    frame.to_csv(file,encoding='utf-8-sig',decimal=',',sep=';',index=index,na_rep='',
                 float_format='%.10f',lineterminator='\r\n')


def periodic(frame,cols=None):
    return {period:table(frame.loc[frame.period==period],cols) for period in PERIODS}


def leaderboard_data(ranking,models,finance=None):
    z=models.set_index('id')[['title','family','algo','group']].rename(columns=CSV)
    primary=ranking[ranking.period=='both'].set_index('id')
    z=z.join(primary[['selected']].rename(columns=CSV),validate='one_to_one')
    for period in PERIODS:
        prefix='razem' if period=='both' else period
        r=ranking[ranking.period==period].set_index('id')
        cols=r[EXPORT_FIELDS].rename(columns=CSV).add_prefix(prefix+'_')
        z=z.join(cols,validate='one_to_one')
        if finance is not None:
            base=finance[(finance.period==period)&(finance.case=='base')].set_index('id')
            stress=finance[(finance.period==period)&(finance.case=='stress')].set_index('id')
            money=base[['ret','pnl','costs','maxdd','exposure','trades','halted']].rename(columns=CSV)
            money['stopa_stres_x2']=stress.ret
            z=z.join(money.add_prefix(prefix+'_'),validate='one_to_one')
    return z.reset_index().sort_values(['razem_miejsce','id'])


def account_curves(path,reference):
    all_paths=[]
    for f in sorted((path/'base').glob('accounts_*.parquet')):
        a=pd.read_parquet(f,columns=['canonical','equity'])
        all_paths.append(a.pivot(columns='canonical',values='equity'))
    df=pd.concat(all_paths,axis=1)
    require(df.columns.is_unique and df.index.equals(reference.index[1:]) and
            np.isfinite(df.values).all(),'CURVES_COMPLETE')
    # Encode differences in whole grosz, not rounded daily returns. Exact books remain in Parquet.
    cents=np.rint(df.values.T*100).astype('int64')
    delta=np.diff(cents,axis=1,prepend=5000000)
    require(np.max(np.abs(delta))<2**31,'ACCOUNT_RANGE')
    payload=base64.b64encode(delta.astype('<i4').tobytes()).decode('ascii')
    decoded=5000000+np.frombuffer(base64.b64decode(payload),dtype='<i4').reshape(delta.shape).cumsum(axis=1)
    np.testing.assert_array_equal(decoded,cents)
    return dict(ids=list(df.columns),values=payload)


def finance_section(root,output):
    path=root/'accounts'
    allrows=pd.read_parquet(path/'all.parquet')
    ref=pd.read_parquet(path/'reference.parquet')
    models=pd.read_parquet(path/'map.parquet')
    weekly=pd.read_parquet(path/'weekly.parquet')
    daily=pd.read_parquet(path/'chosen_base.parquet')
    random=pd.read_parquet(path/'random.parquet')
    stress=allrows.loc[allrows.case.eq('stress')]
    main=allrows.loc[allrows.case.eq('base')]
    proxy=pd.read_parquet(path/'benchmarks.parquet')
    pl(allrows,output/'portfele.csv')
    pl(weekly,output/'tygodnie.csv')
    pl(daily,output/'ksiega_wybranego.csv',True)
    pl(pd.read_parquet(path/'rolling7.parquet'),output/'ruchome_7dni.csv')
    pl(random,output/'kontrole_losowe.csv')
    pl(proxy,output/'odniesienia.csv')
    ref['wybrany']=daily.equity.reindex(ref.index).fillna(50000.)
    pl(ref.rename_axis('data'),output/'kapital_PLN.csv',True)
    required=['id','ret','pnl','costs','maxdd','trades','halted']
    payload=dict(base=periodic(main,CASH_FIELDS),stress=periodic(stress,required),
         reference=table(ref.reset_index(drop=True)),passive=periodic(proxy),
         paths=account_curves(path,ref),ids=dict(zip(models.id,models.canonical,strict=True)),
         controls=periodic(random,['ret','trades','maxdd']),weekly=table(weekly),
         origin=str(ref.index[0].date()),evidence=read(path/'evidence.json'),
         rolling=table(pd.read_parquet(path/'rolling7.parquet')),
         journal=table(daily.reset_index(),['date','equity','net','signal','status','qty','planned','dd']))
    return payload,allrows


def view_inputs(root,target):
    frozen=checks(root)
    score=root/'scores'
    forecast=root/'predictions'
    for k in ('accounts','scores'):
        verify_files(root/k,read(root/k/'receipt.json')['files'])
    plan=read(score/'plan.json')
    require(plan['lock']==read(root/'accounts/design.json')['lock']==digest(root/'frozen.json')
            and plan['pred']==read(root/'accounts/design.json')['predictions']==digest(forecast/'receipt.json'),
            'UNRELATED_RUNS')
    for k,v in plan['guard'].items():
        require(digest(root/(k+'.json'))==v,'GUARD_CHANGE')
    clock=pd.concat([pd.read_csv(x) for x in [forecast/'clock.csv',forecast/'intraday_clock.csv',
                                              forecast/'other/clock.csv']],ignore_index=True)
    require((pd.to_datetime(clock.last_label,utc=True)<pd.Timestamp('2025-01-01',tz='UTC')).all()
            and clock.fits.eq(1).all() and clock.embargo.ge(1).all(),'FINAL_LOCK')
    pl(clock,target/'granice_uczenia.csv')
    fin,accounts=finance_section(root,target)
    independent=pd.read_parquet(root/'independent.parquet')
    signed={'oc':'sesja','t15':'15min','t60':'60min','t240':'240min'}
    theme={}
    summaries={}
    catalog={}
    daily=pd.read_parquet(score/'daily.parquet')
    require(daily.index.equals(independent.index) and daily.index.equals(schedule(BOUNDARY,END).index),'DATES')
    day=daily.copy()
    for k in HORIZONS:
        day['kierunek_'+signed[k]]=independent[k]
    pl(day.rename_axis('data').rename(columns={'truth':'kierunek_sesji','eligible':'oceniono',
             'expected':'plan_minut','observed':'obserwacje','early_close':'krotka_sesja','complete':'kompletna'}),
       target/'dni.csv',True)
    for k in LABELS:
        s=pd.read_parquet(score/(k+'.parquet'))
        summary=read(score/(k+'.json'))
        if k in MODES:
            catalog[k]=pd.read_parquet(score/('specs_'+k+'.parquet')).reset_index()
        md=k if k in MODES else 'full'
        spec=catalog[md]
        combined=leaderboard_data(s,spec,accounts if k==PRIMARY else None)
        pl(combined,target/('ranking_'+k+'.csv'))
        name='oc' if k in MODES else k
        truth=independent[name]
        p=pd.read_parquet(forecast/(k+'.parquet'))
        require(p.index.equals(truth.index) and list(p)==list(spec.id),'VIEW_KEYS')
        z=direction(p.values)
        encoded=encode_signs(z)
        np.testing.assert_array_equal(decode_signs(encoded,len(truth)),z)
        for period in PERIODS:
            mask=truth.notna().values
            if period!='both':
                mask&=truth.index.year==int(period)
            hits=((z[mask]==truth.values[mask,None])&(truth.values[mask,None]!=0)).sum(axis=0)
            rows=s[s.period==period]
            require(list(rows.id)==list(p),'VIEW_ORDER')
            np.testing.assert_array_equal(hits,rows.hits)
        pack=dict(chosen=frozen['selections'][k],meta=summary,ids=md,truth=name,signs=encoded,
                  ranks=periodic(s,VIEW_FIELDS))
        if k in MODES:
            sel=pd.read_parquet(score/(k+'_filters.parquet'))
            pl(sel,target/('selekcja_'+k+'.csv'))
            pack['filters']=periodic(sel,['sid','id','gate','nominal','conditional','coverage','total',
                                   'emitted','hits','conditional_lo','conditional_hi','up_selected','a5_selected'])
        theme[k]=pack
        summaries[k]={p0:{n:x for n,x in m.items() if n not in ['filters','formal','descriptive','max_test']}
                      for p0,m in summary.items()}
    for k in ('horizons','level_stats','months'):
        pl(pd.read_parquet(score/(k+'.parquet')),target/({'horizons':'horyzonty','level_stats':'bledy',
                                                         'months':'miesiace'}[k]+'.csv'))
    pl(pd.read_parquet(score/'levels.parquet'),target/'wyceny.csv',True)
    diagnostics=read(root/'intake.json')
    return dict(version='AF / 24.01',fingerprint=digest(root/'frozen.json'),frozen=frozen['utc'],
         opened=read(root/'opened.json')['utc'],trained=frozen['train_n'],tapes=diagnostics['split'],
         total=diagnostics['quality']['merged'],panels=theme,finance=fin,replay=read(root/'replay.json')['panels'],
         specs={k:table(v,['id','title','algo','family','group','window']) for k,v in catalog.items()},
         dates=[str(x.date()) for x in daily.index],days=table(daily,['expected','observed','early_close',
              'complete','issue_utc','cutoff_utc']),truth=table(independent),clock=table(clock),
         horizons=periodic(pd.read_parquet(score/'horizons.parquet')),
         scale=periodic(pd.read_parquet(score/'level_stats.parquet')),intervals=read(score/'intervals.json'),
         monthly=table(pd.read_parquet(score/'months.parquet')),count=read(score/'receipt.json')['count'],
         prefix=read(root/'prefix_test.json')['checks'],verify=read(root/'independent.json')['ok'],
         failures=read(root/'independent.json')['different'],results=summaries)


def render(doc,template,path):
    raw=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    data=base64.b64encode(gzip.compress(raw,compresslevel=7,mtime=0)).decode('ascii')
    text=template.read_text(encoding='utf-8')
    require(text.count('__FIXED_PAYLOAD__')==1,'TEMPLATE_MARKER')
    path.write_text(text.replace('__FIXED_PAYLOAD__',data),encoding='utf-8')
    return len(raw),len(data)


def run(root,output):
    output.mkdir(exist_ok=False,parents=True)
    doc=view_inputs(root,output)
    save(output/'summary.json',doc['results'])
    source=Path(__file__).with_name('fixed.html')
    raw,packed=render(doc,source,output/'US500_test_2025_2026.html')
    save(output/'delivery.json',dict(utc=now(),source=digest(Path(__file__)),template=digest(source),
         lock=doc['fingerprint'],raw=raw,packed=packed,files=hashes(output)))
    print('Offline HTML',raw,packed,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('run',type=Path)
    a.add_argument('output',type=Path)
    args=a.parse_args()
    run(args.run,args.output)
