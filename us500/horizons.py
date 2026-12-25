"""Secondary tasks use distinct origin clocks, realized endpoints and label embargoes."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ONE,SEAL,PLAN,now,save,read,require,digest,code_hashes,schedule,devbars
from .specs import initial,spec,CORE
from .board import legacy
from .metrics import hit,stats,block_report
from .walk import Sample
from .feature import snapshots
from .adaptive import gp_proposals

LABELS={
 'cc':'Poprzednie zamknięcie → zamknięcie sesji',
 'co':'Poprzednie zamknięcie → otwarcie sesji',
 'oc':'Otwarcie → zamknięcie tej sesji',
 'm05':'Po 5 minutach → zamknięcie',
 'm15':'Po 15 minutach → zamknięcie',
 'm30':'Po 30 minutach → zamknięcie',
 'm60':'Po 60 minutach → zamknięcie',
 'h01':'Otwarcie → po 1 godzinie',
 'h02':'Otwarcie → po 2 godzinach',
 'h04':'Otwarcie → po 4 godzinach',
 'h24':'Otwarcie → dokładnie 24 h UTC',
 's01':'Otwarcie → zamknięcie kolejnej sesji',
 's02':'Otwarcie → zamknięcie za 2 sesje',
 's05':'Otwarcie → zamknięcie za 5 sesji'}
PAST={'cc','co'}

def after_open(raw,s,n):
    hist=snapshots(raw,s.open+n*ONE,n,['a_close','b_close','a_high','b_high','a_low','b_low'])
    last=(hist['a_close']+hist['b_close'])*.5
    initial=(raw.a_open+raw.b_open).reindex(s.open).to_numpy()*.5
    hi=(hist['a_high']+hist['b_high'])*.5
    lo=(hist['a_low']+hist['b_low'])*.5
    r=1e4*np.diff(np.log(np.c_[initial,last]),axis=1)
    spread=hist['a_close']-hist['b_close']
    full=r.sum(1)
    high=hi.max(1);low=lo.min(1)
    f={'openpath_ret':full,'openpath_rv':np.sqrt((r*r).sum(1)),
        'openpath_spread':spread.mean(1),'openpath_last':r[:,-1],
        'openpath_max':np.max(abs(r),axis=1),'openpath_run':np.mean(np.sign(r),axis=1),
        'openpath_pos':(last[:,-1]-low)/(high-low+.01),
        'openpath_width':1e4*np.log(high/low),'openpath_eff':full/(abs(r).sum(1)+.1),
        'openpath_curve':r[:,-(n//2):].sum(1)-r[:,:n//2].sum(1)}
    return pd.DataFrame(f,index=s.index)

def task(raw,s,d,tag):
    require(tag in LABELS and d.ix.equals(s.index),'HORIZON')
    y=d.y.copy()
    X=d.x
    start=y.o.copy();end=y.c.copy()
    issue=y.issue.copy()
    result=s.close.copy()
    maturity=y.ord.copy()
    reference=y.pre.copy()
    if tag in PAST:
        start=y.c.shift()
        start.name='from'
        issue=s.close.shift()+pd.Timedelta(seconds=1)
        reference=start
        if tag=='co':end=y.o;result=s.open+ONE
        y['cutoff']=s.close.shift()
        # Explicit allowlist of earlier regular-session fields. No night observations.
        allowed=['pa_','vol_','trend_','intra_','tec_','lag_','A6_','E11_','S17_','S24_','D16_','D22_']
        X=X[[x for x in X if x in CORE[:5] or x.startswith(tuple(allowed))]]
    elif tag.startswith('m'):
        n=int(tag[1:])
        stamp=s.open+n*ONE
        start=pd.Series(((raw.b_close+raw.a_close)*.5).reindex(stamp-ONE).to_numpy(),index=s.index)
        reference=start
        issue=stamp+pd.Timedelta(seconds=1)
        y['cutoff']=stamp
        X=pd.concat([X,after_open(raw,s,n)],axis=1)
    elif tag.startswith('h'):
        h=int(tag[1:])
        stamp=s.open+pd.Timedelta(hours=h)
        if h<24:
            end=pd.Series(((raw.b_close+raw.a_close)*.5).reindex(stamp-ONE).to_numpy(),index=s.index)
            end=end.where(stamp<=s.close)
            result=stamp
        else:
            end=pd.Series(((raw.b_open+raw.a_open)*.5).reindex(stamp).to_numpy(),index=s.index)
            result=stamp+ONE
            maturity=pd.Series(np.maximum(y.ord.to_numpy()+1,s.open.searchsorted(stamp,side='right')-1),index=s.index)
    elif tag.startswith('s'):
        n=int(tag[1:])
        end=y.c.shift(-n)
        maturity=y.ord+n
        result=s.close.shift(-n)
    y['issue']=issue;y['end_ts']=result;y['end_ord']=maturity
    y['p0']=start;y['p1']=end;y['ref']=reference
    y['y']=np.sign((end-start).round(6))
    y['eligible']=y.y.notna()&issue.notna()&result.notna()&(result>issue)
    y['bps']=1e4*np.log(end/start)
    return Sample(X,y,d.terminal)

def cases(tag):
    past=tag in PAST
    keep=['UP','DOWN','HIST','ROLL','PREV','INV','MOM','MR','MA',*CORE,'D22','S24','S17','D16','E11','F502']
    out=[]
    for s in initial():
        if s['id'] not in keep:continue
        if past:
            if s['group']=='base':s['group']='rth'
            if s['id']=='F502':s['group']='D22+S24+rth'
        out.append(s)
    out.append(spec('RTH','ridge_logit','rth',12,penalty=.25))
    if not past:
        out.append(spec('MEM_01_3_2','ridge_logit','PD19+E11+S17',12,penalty=.20))
        out.append(next(k for k in gp_proposals(0,None,{}) if k['id']=='GPX_2_0001'))
        out.append(spec('NIGHT','ridge_logit','compact',12,penalty=.25))
    if tag.startswith('m'):
        for g in ('openpath','openpath+compact','PD19+E11+S17+openpath'):
            out.append(spec('EARLY_'+str(len(out)),'ridge_logit',g,12,penalty=.25))
    return out

def evaluate(raw,s,source,tag,final=False,previous=None):
    d=task(raw,s,source,tag)
    specs=cases(tag)
    start='2026-01-01' if final else '2022-01-01'
    rows={}
    for sp in specs:
        pr=d.simulate(sp,start=start)
        if previous is not None:
            ix=d.ix<start
            require(previous.index.equals(d.ix[ix]),'SEPARATE_TASK_OOF')
            pr[ix]=previous[sp['id']].to_numpy()
        rows[sp['id']]=pr
    frame,reg=legacy(d,pd.DataFrame(rows,index=d.ix),{})
    if final:
        take=(d.ix>='2026-01-01')&(d.y.issue>=SEAL).to_numpy()
        # The prior-close forecast for the first 2026 session would predate the freeze boundary.
    else:take=(d.ix>='2023-01-01')&(d.ix<'2026-01-01')&(d.y.end_ts<SEAL).to_numpy()
    valid=take&d.labels
    require(valid.sum()>20 and np.isfinite(frame.loc[valid].values).all(),'MISSING_HORIZON')
    accepted=[];last=-1
    for i in np.flatnonzero(valid):
        if d.issue[i]>last:
            accepted.append(i);last=d.end_ts[i]
    accepted=np.asarray(accepted)
    true=d.sign[valid];m=frame.loc[valid]
    H=hit(true,m.to_numpy())
    report=block_report(H,d.ord[valid],size=10,B=4000)
    output=[]
    for j,key in enumerate(m):
        z=stats(true,m[key].to_numpy())
        output.append(dict(horizon=tag,label=LABELS[tag],id=key,**z,
              lo=report['lo'][j],hi=report['hi'][j],n_eff=report['n_eff'][j],
              delta_up=z['acc']-H[:,m.columns.get_loc('UP')].mean(),
              nonoverlap=len(accepted),acc_nonoverlap=hit(d.sign[accepted],frame[key].to_numpy()[accepted]).mean()))
    event=d.y[['issue','cutoff','end_ts','end_ord','eligible','ref','p0','p1','y','bps']].copy()
    event['test']=valid;event['nonoverlap']=event.index.isin(d.ix[accepted])
    return pd.DataFrame(output),frame,event

def run(raw,d,out,prior=None):
    final=prior is not None
    tags=list(LABELS)
    s=schedule(d.ix[0],d.ix[-1])
    out.mkdir(exist_ok=False,parents=True)
    save(out/'plan.json',dict(utc=now(),source=code_hashes(),tasks={t:cases(t) for t in tags},final=final))
    summaries=[]
    for tag in tags:
        prev=pd.read_parquet(prior/(tag+'.parquet')) if final else None
        stats,probs,event=evaluate(raw,s,d,tag,final,prev)
        probs.to_parquet(out/(tag+'.parquet'))
        event.to_parquet(out/(tag+'_targets.parquet'))
        summaries.append(stats)
        print(tag,int(stats.n.iloc[0]),stats.acc.max(),flush=True)
    table=pd.concat(summaries,ignore_index=True)
    table.to_csv(out/'scores.csv',index=False)
    if not final:
        selected=table.sort_values(['acc','balanced','brier'],ascending=[False,False,True]).drop_duplicates('horizon')
        picks=dict(zip(selected.horizon,selected.id))
        prior_plan=out.parent/'transfer.json'
        if prior_plan.exists():
            save(out/'descriptive.json',picks)
            picks=read(prior_plan)['horizons']
            require(all(((table.horizon==h)&(table.id==i)).any() for h,i in picks.items()),'TRANSFER_HORIZON')
        save(out/'picks.json',picks)
    save(out/'receipt.json',dict(utc=now(),checks={p.name:digest(p) for p in out.iterdir() if p.is_file()}))

if __name__=='__main__':
    import sys
    root,folder,out=map(Path,sys.argv[1:4])
    run(devbars(root),Sample.development(folder),out)

