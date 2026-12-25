"""Remove everything past a chosen real pre-open cutoff and rebuild every input from raw M1."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ONE,schedule,devbars,now,save,digest,require
from .prepare import assemble
from .walk import Sample
from .replay import compare

def verify(raw,original,cut='2025-03-19'):
    calendar=schedule(original.ix[0],cut)
    edge=calendar.open.iloc[-1]-ONE
    current=raw.loc[raw.index<edge]
    rebuilt,_=assemble(current,calendar)
    expected=original.x.loc[rebuilt.ix]
    require(rebuilt.x.columns.equals(expected.columns),'FIELDS_CHANGED')
    missing=(expected.isna()!=rebuilt.x.isna()).sum()
    delta=(expected-rebuilt.x).abs()
    maximum=delta.max()
    require(not missing.any(),'FUTURE_DEPENDENT_MISSINGNESS '+','.join(missing.nlargest(10).index))
    require((delta.fillna(0)<=1e-8*(1.+expected.abs().fillna(0))).all().all(),'FUTURE_INPUT '+','.join(maximum.nlargest(10).index))
    require(pd.isna(rebuilt.y.o.iloc[-1]) and pd.isna(rebuilt.y.c.iloc[-1]),'OPEN_LEAK')
    return dict(cut=str(edge),n=len(rebuilt.x),columns=len(expected.columns),max_error=maximum.max(),
              missing_disagreements=int(missing.sum()),replay=compare(raw,original))

if __name__=='__main__':
    import sys
    lab=Path(sys.argv[1])
    d=Sample.development(lab/'stage')
    report=verify(devbars(lab/'data'),d)
    save(lab/'prefix.json',report)
    print(report)

