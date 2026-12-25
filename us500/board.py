"""Assemble streamed development forecasts, including two causal legacy ensembles."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import SEAL,PLAN,require,digest,read,save
from .specs import CORE,spec
from .walk import Sample
from .metrics import first_level,hit

def collect(d,stores,check=True):
    cols=[]
    reg={}
    for store in stores:
        plan=read(store/'plan.json')
        done=read(store/'receipt.json')
        if check:
            require(done['plan']==digest(store/'plan.json') and done['pred']==digest(store/'scores.parquet'),'CHECKPOINT_HASH')
        pred=pd.read_parquet(store/'scores.parquet')
        require(pred.index.equals(d.ix),'DATA_MISMATCH')
        cols.append(pred)
        for trial in done['trials']:
            s=trial['spec'];k=s['id']
            if trial['status']!='OK':continue
            require(k not in reg and k in pred,'TRIAL_COLLISION')
            reg[k]=dict(**s,seconds=trial['seconds'],series=store.name,warnings=trial.get('warnings',[]))
    frame=pd.concat(cols,axis=1)
    return legacy(d,frame,reg)

def legacy(d,frame,reg):
    if set(CORE).issubset(frame):
        scores=frame[CORE].to_numpy()
        adapt=np.full(len(scores),np.nan)
        for t,q in d.folds(0,1):
            sel=t[np.isfinite(scores[t]).all(1)][-63:]
            weights=np.full(len(CORE),1./len(CORE))
            if len(sel)>=20:
                loss=np.mean((scores[sel]-(d.sign[sel]>0)[:,None])**2,axis=0)
                ew=np.exp(-4*loss/max(loss.mean(),1e-8))
                weights=.5*weights+.5*ew/ew.sum()
            adapt[q]=scores[q]@weights
        frame['A7']=adapt
        frame['F501']=(frame['D22']+frame['S24'])/2
        for k in ['A7','F501']:
            reg[k]=dict(**spec(k,'legacy_pool',family='A1–A7' if k=='A7' else 'F5'),seconds=0.,series='legacy',warnings=[])
    return frame,reg

def summarize(d,p,reg,b=2500):
    sel=(d.ix>=PLAN['oos_start'])&d.labels&(d.ix<SEAL.tz_localize(None))
    result=first_level(p.loc[sel],d.sign[sel],d.ord[sel],d.ix.year[sel],B=b)
    for yr in [2023,2024,2025]:
        mask=sel&(d.ix.year==yr)
        if mask.any():result['y'+str(yr)]=hit(d.sign[mask],p.loc[mask].to_numpy()).mean(axis=0)
    for f in ['family','title','algo','group','window','step','series','seconds']:
        result[f]=[reg[k][f] for k in result.index]
    return result.sort_values(['utility','acc'],ascending=False,kind='stable')

def main():
    import sys
    d=Sample.development(Path(sys.argv[1]))
    p,reg=collect(d,[Path(k) for k in sys.argv[3:]])
    z=summarize(d,p,reg)
    out=Path(sys.argv[2]);out.mkdir(exist_ok=False,parents=True)
    save(out/'specs.json',reg)
    p.to_parquet(out/'OOF.parquet')
    z.to_csv(out/'leaderboard.csv')
    fields=['acc','balanced','brier','worst','y2023','y2024','y2025','lo','hi','p_adjusted','utility']
    print(z[fields].head(12).round(4).to_string())
    print('most hits',z.acc.nlargest(6))
    print(z.loc[[k for k in ['UP','HIST','A1','A2','A3','A4','A5','A6','A6_GB','A7','D22','S24','F501','F502','F502P'] if k in z.index],fields].round(4).to_string())
if __name__=='__main__':main()

