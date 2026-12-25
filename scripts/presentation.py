"""Add reviewed diagnostic tables to the local, self-contained dashboard."""
from pathlib import Path
import json
import sys
import pandas as pd
from us500.core import digest,read,require
from us500.lock import verify_files
from us500.viewdata import build

def tables(lab):
    extra={}
    for folder,files in [('diagnosis',['weights','fields','sensitivity']),('tick_exits',['sensitivity'])]:
        path=lab/folder
        if not (path/'receipt.json').is_file():continue
        info=read(path/'receipt.json')
        verify_files(path,info['hashes'])
        if folder=='diagnosis':
            require(read(path/'design.json')['protocol']==digest(lab/'freeze.json'),'DIFFERENT_FREEZE')
        elif folder=='tick_exits':
            require(info['source']==digest(lab/'data/audit.json'),'DIFFERENT_TICKS')
        for f in files:
            if (path/(f+'.csv')).exists():
                df=pd.read_csv(path/(f+'.csv'))
                extra[folder+'_'+f]=json.loads(df.to_json(orient='records',double_precision=12))
    return extra

def extend(lab,output):
    build(lab,output,False)
    payload=json.dumps(tables(lab),allow_nan=False,ensure_ascii=True,separators=(',',':')).replace('<','\\u003c')
    base=output.read_text(encoding='utf-8')
    tag='/*EXTRA_FIELDS*/{}'
    require(base.count(tag)==1,'DASHBOARD_FIELDS')
    output.write_text(base.replace(tag,payload),encoding='utf-8')
    print('Extended report',digest(output))

if __name__=='__main__':extend(Path(sys.argv[1]),Path(sys.argv[2]))
