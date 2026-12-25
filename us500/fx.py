"""Optional end-of-day accounting marks. No link to features or model selection."""
from pathlib import Path
import argparse
import re,csv
import pandas as pd
import numpy as np
from .core import require,digest,save

def extract(files):
    tab=[]
    for path in sorted(files):
        with path.open(encoding='cp1250',newline='') as f:
            r=csv.reader(f,delimiter=';')
            fields=next(r)
            pos=fields.index('1USD')
            for line in r:
                if not line or not re.fullmatch(r'[0-9]{8}',line[0]):continue
                tab.append((line[0],float(line[pos].replace(',','.'))))
    z=pd.DataFrame(tab,columns=['date','USDPLN'])
    z.date=pd.to_datetime(z.date,format='%Y%m%d')
    require(z.USDPLN.between(1,10).all() and z.date.is_unique,'FX')
    return z.sort_values('date')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('files',type=Path,nargs='+')
    a=p.parse_args()
    x=extract(a.files)
    x.to_csv(a.output,date_format='%Y-%m-%d',mode='x',index=False,lineterminator='\n')
    save(a.output.with_suffix('.json'),dict(source='NBP tabela A',sha=digest(a.output),
         files={p.name:digest(p) for p in a.files},rows=len(x),first=x.date.min(),last=x.date.max()))
    print('NBP',len(x),x.date.min(),x.date.max())

