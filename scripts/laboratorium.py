"""Lokalny przebieg z dwiema stronami rynku. Obliczenia bez połączenia z brokerem."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import argparse,subprocess,sys,shutil,re
from us500.core import ROOT,PLAN,now,read,save,digest,require
from us500.transfer import bind,verify_recipe
from us500.lock import verify

def execute(name,*args):
    print(now(),name,flush=True)
    subprocess.run([sys.executable,'-m',name,*map(str,args)],cwd=ROOT,check=True)

def find_sides(path):
    bids=[];asks=[]
    for f in sorted(path.iterdir()):
        if not f.is_file() or f.name.startswith('.') or f.suffix.lower() not in ('.csv','.zip','.gz'):continue
        matched=[k for k in ('bid','ask') if re.search(r'(?:^|[-_. ])'+k+r'(?:[-_. ]|$)',f.name.lower())]
        if not matched:continue
        require(len(matched)==1,'NAZWA_ZAWIERA_OBIE_STRONY')
        require(not re.search(r'_\d+_z_\d+\.zip$',f.name,re.I),'NAJPIERW_POLACZ_ZIP')
        (bids if matched[0]=='bid' else asks).append(f.resolve())
    require(bids and asks,'POTRZEBNE_BID_I_ASK')
    return bids,asks

def input_proof(package,owners=None,reference=False):
    require(reference!=bool(owners),'WYBIERZ_ZRODLO')
    if reference:return {'copy':digest(package/'data/audit.json')}
    b,a=find_sides(owners)
    return {'bid':[digest(p) for p in b],'ask':[digest(p) for p in a]}

def check_resume(lab,package,owners=None,reference=False):
    """Prevent accidentally reporting an earlier run when the selected files changed."""
    doc=lab/'job.json'
    require(doc.is_file(),'BRAK_DZIENNIKA_PRZEBIEGU')
    require(read(doc)['input']==input_proof(package,owners,reference),'ZMIENIONO_DANE_UZYJ_NOWEGO_KATALOGU')
    for name in ('recipe.json','spy.csv','fx.csv'):
        if (lab/name).exists():
            require(digest(lab/name)==digest(package/name),'INNA_WERSJA_PAKIETU')
    if (lab/'freeze.json').exists():verify(lab)
    if (lab/'wynik/dashboard.html').exists():
        require((lab/'test/receipt.json').is_file() and (lab/'wynik/audit.json').is_file(),'BRAK_RAPORTU')
        note=read(lab/'wynik/audit.json')
        require(read(lab/'test/receipt.json')['manifest']==digest(lab/'freeze.json') and
                note['status']=='MATCH','NIEZGODNY_RAPORT')
        require(all(digest(lab/'wynik'/k)==v for k,v in note['files'].items()),'ZMIENIONO_WYNIKI')
    return True

def copy_file(src,dest):
    require(src.is_file(),'NIEPELNY_PAKIET')
    if dest.exists():
        require(digest(dest)==digest(src),'ISTNIEJACE_INNE_DANE')
        return
    dest.parent.mkdir(exist_ok=True,parents=True)
    with src.open('rb') as f,dest.open('xb') as g:shutil.copyfileobj(f,g,1024*1024)
    require(digest(src)==digest(dest),'BLAD_KOPIOWANIA')

def initial(lab,pack,owners=None,reference=False):
    require(not (lab/'opened.json').exists() and not (lab/'freeze.json').exists(),'PROBA_JUZ_ZAMROZONA')
    inputs=input_proof(pack,owners,reference)
    if owners:b,a=find_sides(owners)
    if lab.exists():
        require((lab/'job.json').is_file() and read(lab/'job.json')['input']==inputs,'INNY_KATALOG')
    else:
        lab.mkdir(parents=True,exist_ok=False)
        save(lab/'job.json',dict(utc=now(),input=inputs,scope='RESEARCH_ONLY'))
    for f in ['fx.csv','fx.json','spy.csv','spy.json','recipe.json']:copy_file(pack/f,lab/f)
    bind(lab,lab/'recipe.json')
    if reference:
        for f in (pack/'data').rglob('*'):
            if f.is_file() and f.suffix in ('.json','.csv','.parquet'):
                copy_file(f,lab/'data'/f.relative_to(pack/'data'))
    elif not (lab/'data/audit.json').exists():execute('us500.ingest',lab/'data','--bid',*b,'--ask',*a)
    details=read(lab/'data/audit.json')
    for split in ('development','sealed'):
        require(split in details['split'],'BRAK_CZESCI_'+split.upper())
        assert_hash=details['split'][split]['sha256']
        require(assert_hash==digest(lab/'data'/split/'M1.parquet'),'NIEZGODNA_SERIA')
        if not (lab/'data'/split/'RTH/status.json').exists():
            execute('us500.bars',lab/'data',split)
    require(details['split']['sealed']['eligible']>20,'ZA_MALO_DNI_TESTU')
    if owners:
        from us500.prepare import check_overlap
        existing=lab/'data/same_source.json'
        if not existing.exists():check_overlap(lab/'data',pack/'data',existing)
        prev=read(existing)
        require(prev['primary']==details['split']['development']['sha256'] and
                prev['reference']==digest(pack/'data/development/M1.parquet'),'NIEZGODNA_KONTROLA_CZASU')
        r=prev['shift']
        require(r['0']['r']>.94 and r['0']['r']==max(t['r'] for t in r.values()),'UNVERIFIED_TIMESTAMP')
    return lab

def prepare(lab,jobs):
    stage=lab/'stage';meta=lab/'research/development'
    if not (stage/'provenance.json').exists():execute('us500.prepare',lab/'data',stage)
    require(read(stage/'provenance.json')['inputs']==digest(lab/'data/development/M1.parquet'),'DANE_ZMIENIONE')
    if not (lab/'prefix.json').exists():execute('us500.prefix',lab)
    if not (lab/'horizons/receipt.json').exists():execute('us500.horizons',lab/'data',stage,lab/'horizons')
    execute('us500.transfer','run',lab,lab/'recipe.json',jobs)
    if not (lab/'rehearsal/receipt.json').exists():execute('us500.evaluate',stage,meta,lab/'rehearsal',jobs)
    if not (lab/'controls/receipt.json').exists():execute('us500.falsify',stage,meta,lab/'controls')
    if not (lab/'risk/receipt.json').exists():execute('us500.economics',lab/'data',stage,meta,lab/'fx.csv',lab/'spy.csv',lab/'risk')
    execute('us500.lock',lab)
    verify(lab)
    print('Zamrożono reguły i manifest. Zachowaj katalog.',flush=True)

def report(lab,final):
    if final:verify(lab)
    for name in ['development']+(['test'] if final else []):
        if not (lab/'report'/name/'receipt.json').exists():
            execute('us500.summary',lab,*(['--test'] if name=='test' else []))
    suffix=['--test'] if final else []
    if not (lab/'report'/('history' if final else 'history_development')/'receipt.json').exists():
        execute('us500.tracking',lab,*suffix)
    out=lab/('wynik' if final else 'rozwoj')
    if not (out/'audit.json').exists():execute('scripts.export_results',lab,out,*suffix)
    if final and not (lab/'diagnosis/receipt.json').exists():
        execute('scripts.diagnosis',lab,lab/'diagnosis')
    if not (out/'dashboard.html').exists():
        if final:execute('scripts.presentation',lab,out/'dashboard.html')
        else:execute('us500.viewdata',lab,out/'dashboard.html','--dev')
    print('Dashboard i tabele zapisane w',out,flush=True)

def run(args):
    lab=args.run.resolve()
    require(lab!=ROOT and lab!=args.package.resolve() and lab!=lab.parent,'WYBIERZ_KATALOG_ROBOCZY')
    require(1<=args.jobs<=6,'JOBS_1_6')
    if args.phase=='check':
        check_resume(lab,args.package.resolve(),args.input,args.reference)
        print('Dane zgodne z zapisanym przebiegiem.',flush=True)
        return
    if args.phase in ('prepare','all'):
        initial(lab,args.package.resolve(),args.input,args.reference)
        prepare(lab,args.jobs)
        if args.phase=='prepare':
            report(lab,False)
            return
    if args.phase in ('test','all'):
        verify(lab)
        require(not (lab/'opened.json').exists() and not (lab/'test').exists(),'TEST_JUZ_OTWARTY')
        execute('us500.final',lab,args.jobs)
    require((lab/'test/receipt.json').exists(),'BRAK_ZAKONCZONEGO_TESTU')
    report(lab,True)

def main():
    p=argparse.ArgumentParser(description='US500. Wyłącznie lokalne badanie kierunku. Nie wysyła zleceń.')
    p.add_argument('--run',type=Path,required=True,help='Nowy katalog badania lub ten sam przy wznowieniu.')
    p.add_argument('--package',type=Path,default=ROOT/'pakiet')
    p.add_argument('--phase',choices=['prepare','test','report','all','check'],default='all')
    p.add_argument('--jobs',type=int,default=3)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--input',type=Path,help='Folder z dwoma plikami BID i ASK w formacie ZIP, GZ lub CSV.')
    g.add_argument('--reference',action='store_true',help='Odtworzenie na oddzielnej parze kwotowań z dołączonego pakietu.')
    run(p.parse_args())

if __name__=='__main__':main()
