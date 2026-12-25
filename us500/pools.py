"""Adaptive combinations. Predictors supplied to the meta models are earlier OOF outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit,softmax
from sklearn.isotonic import IsotonicRegression
from .core import require,save,read,SEED,digest,now,code_hashes
from .metrics import hit,score_array
from .models import scale,ridge_logit
from .specs import spec,CORE,RULES
from .walk import Sample
from .board import collect,summarize

def groups(reg):
    result={'first':[k for k in reg if k not in RULES or k in ['HIST','ROLL']
                     if reg[k]['series'].endswith('A') or k in ['A7','F501']],
            'full':[k for k in reg if k not in RULES or k in ['HIST','ROLL']],
            'a':CORE+['A7','F501','F502','F502P','HIST'],
            'focus':['PD19','E11','S17','PS26','L44_0_0','L45_0_1','ST00_0_0','ST19_0_1','MEM_00_1_0',
                     'MEM_01_1_2','MEM_01_3_2','ENV_hidden_0_0_2','PATH_20_2','R_PD19_6_200','R_E11_6_200','HIST'],
            'joint':['MEM_00_1_0','MEM_01_3_2','MEM_01_1_2','L44_0_0','L45_0_1','ST19_0_1'],
            'memory':[k for k in reg if 'PD19' in reg[k]['group'] and 'E11' in reg[k]['group']],
            'sobol':[k for k in reg if k.startswith('GPX_') and int(k.split('_')[-1])<16],
            'surrogate':[k for k in reg if k.startswith('GPX_')],
            'anchors':['MEM_01_3_2','MEM_00_1_0','L44_0_0','POT_33_3','GPX_2_0001','CLK_07_2','SAFE_01_5_0','ST19_0_1'],
            'risk':['A1','A3','A5','T19','PD19','E11','S17','D22','F502','L44_0_0','ENV_hidden_0_0_2','HIST']}
    for g,ids in result.items():require(all(k in reg for k in ids),'POOL_SOURCE_'+g)
    return result

def nested_specs():
    out=[]
    for group in ('first','full','memory','sobol','surrogate'):
        for w in [6,12,0]:
            for frame in [1,3]:
                for kind in ['best','best_brier','top7','diverse','winners','halving']:
                    out.append(spec(f'N_{group}_{w}_{frame}_{kind}',kind,group,w,frame,
                                    family='Wybór kroczący',title=group+' · '+kind))
    for group in ('a','focus','joint','risk','anchors'):
        for kind in ['hard','soft','median','bayes','weighted','stack','blend','regime']:
            for w in ([0] if kind in ('hard','soft','median') else [6,12,0]):
                out.append(spec(f'P_{group}_{w}_{kind}',kind,group,w,1,family='Zespoły',title=group+' · '+kind))
    return out

def calibration_specs():
    out=[]
    for i,k in enumerate(['MEM_00_1_0','MEM_01_3_2','MEM_01_1_2','ST00_0_0','L44_0_0','L45_0_1',
                 'N_first_0_3_top7','N_full_0_3_top7','P_focus_0_soft','P_joint_0_median','P_risk_0_stack',
                 'P_joint_12_regime','P_focus_12_bayes','R_PD19_6_200','F502','A5',
                 'GPX_2_0001','P_anchors_0_median','P_anchors_0_soft','N_first_0_3_halving','N_sobol_12_1_top7',
                 'POT_33_3','CLK_07_2','SAFE_01_5_0','P_anchors_12_weighted','N_surrogate_0_3_top7']):
        for kind in ['platt','isotonic','beta','magnitude']:
            for w in [12,0]:
                out.append(spec(f'C_{i:02d}_{kind}_{w}',kind,k,w,1,family='Kalibracja',title=k+' · '+kind))
    return out

def top_picks(scores,source,y,kind,ids,registry):
    if kind=='best':return [int(np.argmax(scores['utility']))]
    if kind=='best_brier':return [int(np.argmin(scores['brier']))]
    rank=np.argsort(-scores['utility'],kind='stable')
    if kind=='top7':return rank[:7].tolist()
    if kind=='winners':
        # Retain candidates surviving an older and a more recent subperiod.
        split=len(y)//2
        old=hit(y[:split],source[:split]).mean(0)
        new=hit(y[split:],source[split:]).mean(0)
        keep=np.argsort(-old,kind='stable')[:max(5,int(np.sqrt(len(ids))))]
        return keep[np.argsort(-new[keep],kind='stable')[:5]].tolist()
    if kind=='halving':
        # Successive pruning on older sections, then a later OOF comparison among survivors.
        indices=np.arange(len(ids))
        for chunk in np.array_split(np.arange(len(y)),4):
            test=source[np.ix_(chunk,indices)]
            quality=.75*hit(y[chunk],test).mean(0)-.25*((test-(y[chunk]>0)[:,None])**2).mean(0)
            take=max(3,int(np.ceil(len(indices)/2)))
            indices=indices[np.argsort(-quality,kind='stable')[:take]]
        return indices[:3].tolist()
    if kind=='diverse':
        selected=[];used=set()
        for j in rank:
            group=registry[ids[j]]['group']
            if group in used:continue
            if selected and np.min(((source[:,selected]>=.5)!=(source[:,[j]]>=.5)).mean(0))<.12:continue
            selected.append(int(j));used.add(group)
            if len(selected)==5:break
        return selected
    raise KeyError(kind)

def score_blend(kind,a,y,q,ctx_a,ctx_q):
    if kind=='hard':return (q>=.5).mean(1)
    if kind=='soft':return q.mean(1)
    if kind=='median':return np.median(q,axis=1)
    if kind in ['weighted','bayes']:
        if kind=='bayes':
            ll=np.log(np.where(y[:,None]>.5,a,1.-a).clip(.01,.99))
            w=softmax(ll.sum(0)*.20)
        else:
            decay=np.exp2(np.arange(-len(a)+1,1)/63)
            w=softmax(-np.sum((a-y[:,None])**2*decay[:,None],axis=0)*.65)
        return q@w
    if kind=='regime':
        wt=np.ones((len(a),len(q)))*.25
        for j in [1,2]:
            ref=np.quantile(ctx_a[:,j],[.3333,.6667])
            wt+=.375*(np.digitize(ctx_a[:,j],ref)[:,None]==np.digitize(ctx_q[:,j],ref)[None,:])
        loss=wt.T@(a-y[:,None])**2
        return (q*softmax(-.18*loss,axis=1)).sum(axis=1)
    if kind in ['stack','blend']:
        A,Q=scale(a,q)
        fitted=ridge_logit(A,y,Q,.35)
        return fitted if kind=='stack' else .5*fitted+.5*q.mean(1)
    raise KeyError(kind)

def calibrate(k,p,y,test):
    p=p.clip(.005,.995);test=test.clip(.005,.995)
    if k=='isotonic':
        z=IsotonicRegression(y_min=.05,y_max=.95,out_of_bounds='clip')
        return .7*z.fit(p,y).predict(test)+.3*test
    if k=='magnitude':
        # Preserve the frozen classification threshold. This affects the scores, not the signs.
        lab=((p>=.5)==y).astype(float)
        A,Q=scale(np.abs(p[:,None]-.5),np.abs(test[:,None]-.5))
        v=ridge_logit(A,lab,Q,.10).clip(.500001,.97)
        return np.where(test>=.5,v,1.-v)
    def transform(u):
        if k=='beta':return np.c_[np.log(u),-np.log(1.-u)]
        return logit(u)[:,None]
    A,Q=scale(transform(p),transform(test))
    return ridge_logit(A,y,Q,.08)

def apply_pools(d,base,reg,specs=None,log=True):
    """Regenerate OOF and future decisions under the same chronological policy."""
    choices=[];reg=dict(reg)
    recipe=nested_specs()+calibration_specs() if specs is None else specs
    inputs=groups(reg) if any(s['family']!='Kalibracja' for s in recipe) else {}
    p={k:base[k].to_numpy() for k in base}
    gates=d.mat[:,d.fields('gates')[0]]
    group_data={key:np.column_stack([p[k] for k in ids]) for key,ids in inputs.items()}
    for group in group_data:
        require(np.isfinite(group_data[group][d.ix>='2022-01-01']).all(),'UNAVAILABLE_OOF')
    # Cache only identical blocks to reduce memory for the large adaptive search.
    local={}
    from time import perf_counter
    for s in recipe:
        tick=perf_counter()
        key=s['id'];k=s['algo'];w=s['window'];g=s['group']
        nested=s['family']=='Wybór kroczący';cal=s['family']=='Kalibracja'
        pred=np.full(len(base),np.nan)
        for t,q in d.folds(w,s['step']):
            sel=t[d.ix[t]>='2022-01-01']
            y=(d.sign[sel]>0).astype(float)
            if cal:
                src=p[g]
                pred[q]=calibrate(k,src[sel],y,src[q]) if len(y)>=75 else src[q]
                continue
            ids=inputs[g];matrix=group_data[g]
            if len(y)<55 or y.std()==0:
                pred[q]=p['HIST'][q]
                continue
            if nested:
                token=(g,w,s['step'],q[0])
                if token not in local:
                    # All inner forecasts were issued before their own outcomes.
                    local[token]=score_array(d.sign[sel],matrix[sel],d.ix.year[sel])
                ix=top_picks(local[token],matrix[sel],d.sign[sel],k,ids,reg)
                pred[q]=matrix[np.ix_(q,ix)].mean(axis=1)
                if log:
                    choices.append(dict(id=key,first=str(d.ix[q[0]].date()),last=str(d.ix[q[-1]].date()),
                         start=str(d.ix[sel[0]].date()),last_mature=str(d.ix[sel[-1]].date()),n=len(sel),
                         choices='|'.join(ids[j] for j in ix)))
            else:
                ctx_a,ctx_q=scale(gates[sel],gates[q])
                pred[q]=score_blend(k,matrix[sel],y,matrix[q],ctx_a,ctx_q)
        require(np.isfinite(pred[d.ix>='2022-01-01']).all(),'META_FORECAST')
        p[key]=pred
        reg[key]=dict(**s,seconds=perf_counter()-tick,series='meta',warnings=[])
    return pd.DataFrame(p,index=d.ix),reg,pd.DataFrame(choices)

def main():
    import sys
    folder=Path(sys.argv[1])
    out=Path(sys.argv[2])
    paths=list(map(Path,sys.argv[3:]))
    d=Sample.development(folder)
    p,reg=collect(d,paths)
    trial=nested_specs()+calibration_specs()
    require(len(trial)+len(reg)<=4096,'BUDGET')
    out.mkdir(exist_ok=False,parents=True)
    save(out/'plan.json',dict(utc=now(),source=code_hashes(),base={f.name:digest(f/'receipt.json') for f in paths},
             meta=trial))
    r,allreg,log=apply_pools(d,p,reg,trial)
    log.to_csv(out/'choices.csv',index=False)
    save(out/'specs.json',allreg)
    r.to_parquet(out/'OOF.parquet')
    print('META',len(r.columns),flush=True)
    z=summarize(d,r,allreg,b=5000)
    z.to_csv(out/'leaderboard.csv')
    save(out/'receipt.json',dict(utc=now(),files={f.name:digest(f) for f in out.iterdir() if f.is_file()}))
    fields=['acc','balanced','brier','worst','y2023','y2024','y2025','lo','hi','p_adjusted','utility']
    print(z[fields].head(6).round(4).to_string())
    print('highest accuracy',z.acc.nlargest(4))
    print('rolling selection',z[z.id.str.startswith('N_')].head(4) if 'id' in z else z.loc[z.index.str.startswith('N_'),fields].head(6))
if __name__=='__main__':main()

