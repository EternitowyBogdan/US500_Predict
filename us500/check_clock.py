"""Timestamp QA only. No reference prices enter a model. Runs only on development dates."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .core import devbars,digest,require,save,ONE,SEAL,grid,schedule

def compare(d,ext):
    h=(d.a_close+d.b_close)/2
    table=[]
    for offset in (-60,-5,-1,0,1,5,60):
        index=ext.index+offset*ONE
        s=h.reindex(index-ONE)
        prior=h.reindex(index-6*ONE)
        ok=np.isfinite(s.to_numpy())&np.isfinite(prior.to_numpy())&np.isfinite(ext.to_numpy())
        x=np.log(s.to_numpy()[ok]/prior.to_numpy()[ok])
        y=ext.to_numpy()[ok]
        table.append(dict(shift_min=offset,n=int(ok.sum()),correlation=np.corrcoef(x,y)[0,1],
                     sign_agreement=np.mean(np.sign(x)==np.sign(y))))
    return table

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('control',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    d=devbars(args.folder)
    # OANDA diagnostic uses published UTC M5 END times, price inputs never leave this function.
    q=pd.read_csv(args.control,usecols=['ts','close'],parse_dates=['ts'],index_col='ts')
    q=q.loc['2025']
    require(q.index.tz is not None and q.index.is_unique and q.index.max()<SEAL,'REFERENCE_CLOCK')
    s=schedule('2025-01-01','2025-12-31')
    ix=grid(s,5)+5*ONE
    z=q.close.reindex(ix)
    valid=pd.Series(ix,index=ix).diff().eq(5*ONE)
    out=compare(d,np.log(z).diff().where(valid))
    save(args.output,dict(source_sha=digest(args.control),development_year=2025,shifts=out))
    print(out)
if __name__=='__main__':main()

