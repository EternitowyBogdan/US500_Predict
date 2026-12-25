"""Add reviewed diagnostic tables to the local, self-contained dashboard."""
from pathlib import Path
import json
import sys, shutil, tempfile
from contextlib import contextmanager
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

@contextmanager
def view_inputs(lab):
    """A shared audit pack may retain only the direction of the control series."""
    meta=lab/'replication'
    if not (meta/'receipt.json').is_file() or (meta/'labels.parquet').exists():
        yield lab
        return
    history=lab/'report/history'
    verify_files(history,read(history/'receipt.json')['hashes'])
    essential=['forecasts.parquet','development.csv','test.csv','design.json','provenance.json']
    registered=read(meta/'receipt.json')['files']
    verify_files(meta,{n:registered[n] for n in essential+['opened.json']})
    require(digest(meta/'design.json')==read(meta/'opened.json')['design'],'UNVERIFIED_DESIGN')
    labels=pd.read_parquet(history/'external.parquet',columns=['y','eligible'])
    require(labels.index.name=='date' and labels.index.is_unique,'NON_UNIQUE_CONTROL')
    # Keep the original label file absent in the archived evidence. The view needs
    # only direction and eligibility. Use a disposable projection, without prices.
    with tempfile.TemporaryDirectory(prefix='us500-view-') as name:
        dest=Path(name)
        allowed={'report','replication','data','research','controls','rehearsal',
                 'locked','risk','horizons','test'}
        for path in lab.rglob('*'):
            rel=path.relative_to(lab)
            if len(rel.parts)>1 and rel.parts[0] not in allowed:continue
            if 'trials' in rel.parts or path.suffix not in ('.csv','.json','.parquet'):continue
            if 'stage' in rel.parts or path.name=='M1.parquet':continue
            if rel.parts[0]=='research' and rel.parts[1] not in ('development','selective'):continue
            if not path.is_file() or path.is_symlink():continue
            dst=dest/rel
            dst.parent.mkdir(exist_ok=True,parents=True)
            try:dst.hardlink_to(path)
            except OSError:shutil.copyfile(path,dst)
        labels.to_parquet(dest/'replication/labels.parquet')
        yield dest

def extend(lab,output,history=None):
    additional=tables(lab)
    if history is not None:
        note=read(history/'receipt.json')
        require(note['source']==digest(lab/'freeze.json'),'HISTORY_SOURCE')
        verify_files(history,note['hashes'])
        extra=read(history/'payload.json')
        table=pd.read_csv(lab/'research/development/leaderboard.csv',usecols=['id'])
        require(extra['order']==table.id.tolist(),'HISTORY_MODEL_ORDER')
        require(len(extra['dates'])==len(extra['truth'])==len(extra['complete']),'HISTORY_DATES')
        additional['whole']=extra
    with view_inputs(lab) as context:
        build(context,output,False)
    payload=json.dumps(additional,allow_nan=False,ensure_ascii=True,separators=(',',':')).replace('<','\\u003c')
    base=output.read_text(encoding='utf-8')
    tag='/*EXTRA_FIELDS*/{}'
    require(base.count(tag)==1,'DASHBOARD_FIELDS')
    output.write_text(base.replace(tag,payload),encoding='utf-8')
    print('Extended report',digest(output))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('html',type=Path)
    p.add_argument('--history',type=Path)
    args=p.parse_args()
    extend(args.run,args.html,args.history)
