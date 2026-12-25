"""Verify an exported research run without training a model or accessing a broker."""
from pathlib import Path
import argparse
import json
from us500.core import read, digest, require, ROOT
from us500.lock import verify
from scripts.export_results import check

def verify_relative(folder,mapping,optional=()):
    found=0
    for name,expected in mapping.items():
        p=folder/name
        require(not Path(name).is_absolute() and p.resolve().is_relative_to(folder.resolve()),'UNSAFE_FILE_NAME')
        if name in optional and not p.exists():continue
        require(p.is_file() and digest(p)==expected,'MISSING_OR_MODIFIED '+name)
        found+=1
    return found

def manifest_file(path):
    doc=read(path)
    require(doc.get('format')=='US500-LOCAL-1' and doc.get('files'),'ARCHIVE_FORMAT')
    return verify_relative(path.parent,doc['files'])

def validate(lab,db=None):
    lock=verify(lab)
    sha=digest(lab/'freeze.json')
    opening=read(lab/'opened.json')
    rec=read(lab/'test/receipt.json')
    require(sha==opening['manifest']==rec['manifest'] and digest(lab/'opened.json')==rec['released'],'MANIFEST_CHAIN')
    require(lock['timestamp_utc']<opening['utc']<=rec['utc'],'CHRONOLOGY')
    key=lock['champions']['primary']
    require(key==read(lab/'test/champion.json')['model'],'DIFFERENT_CHAMPION')
    total=verify_relative(lab/'test',rec['hashes'])
    found={'test':total}
    for path,col in [('report/history','hashes'),('report/development','measurements'),('report/test','measurements'),
                     ('diagnosis','hashes'),('tick_exits','hashes'),('replication','files')]:
        root=lab/path
        if not (root/'receipt.json').is_file():
            require(not path.startswith('report/'),'REPORT_INCOMPLETE')
            continue
        excluded=()
        if path=='replication':
            # No third-party control price series in the distributable package.
            excluded=('labels.parquet','terminal.parquet')
            receipt=read(root/'opened.json')
            require(receipt['freeze']==sha and receipt['design']==digest(root/'design.json'),'EXTERNAL_PLAN')
        mapping=read(root/'receipt.json')[col]
        found[path]=verify_relative(root,mapping,excluded)
        if found[path]!=len(mapping):found[path+' omitted']=sorted(set(k for k in excluded if k in mapping and not (root/k).exists()))
    out=dict(primary=key,manifest=sha,code_files=len(lock['code']),prior_evidence=len(lock['evidence']),verified=found)
    if db is not None:
        audit=read(lab/'wynik/audit.json')
        require(digest(db)==audit['files']['EXPERIMENT_LOG.duckdb'],'DB_CHANGED')
        observed=check(db,key)
        for k in ['primary','models','tables','matched','ledger_rows','status']:
            require(observed[k]==audit[k],'DIFFERENT_DB_'+k)
        out['sql']=observed
    return out

def main():
    parser=argparse.ArgumentParser(description='Kontrola sum plików, chronologii i wyników SQL bez ponownego uczenia.')
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--db',type=Path)
    args=parser.parse_args()
    require(args.run or args.manifest or args.db,'INPUT_REQUIRED')
    if args.manifest:print('ARCHIVE',manifest_file(args.manifest),'MATCH')
    if args.run:print(json.dumps(validate(args.run,args.db),ensure_ascii=False,indent=2))
    elif args.db:
        info=read(args.db.parent/'audit.json')
        require(info['files']['EXPERIMENT_LOG.duckdb']==digest(args.db),'DIFFERENT_DB')
        result=check(args.db,info['primary'])
        require(result['matched']==info['matched'],'SCORES')
        print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
