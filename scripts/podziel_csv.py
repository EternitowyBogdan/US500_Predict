"""Lokalny podział eksportów USA500IDXUSD na samodzielne ZIP-y z nagłówkiem w każdej części."""
import sys,hashlib,zipfile,io
from pathlib import Path

def split(path,folder,limit=30*1024**2):
    original=hashlib.sha256()
    out=[]
    with path.open('rb') as f:
        header=f.readline()
        if not header.lower().count(b'open') or b'close' not in header.lower():
            raise ValueError('Oczekiwano nagłówka OHLC')
        original.update(header)
        rows=f.readlines()
    def pack(a,b):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            z.writestr(path.stem+f'_{len(out)+1:03d}.csv',header+b''.join(rows[a:b]))
        if buf.tell()>limit:
            if b-a<=1:raise ValueError('Za długa linia CSV')
            mid=(a+b)//2
            pack(a,mid)
            pack(mid,b)
        else:
            p=folder/(path.stem+f'_{len(out)+1:03d}.zip')
            with p.open('xb') as f:f.write(buf.getbuffer())
            out.append(p)
            print(p.name,round(p.stat().st_size/1024**2,2),'MiB')
    pack(0,len(rows))
    original.update(b''.join(rows))
    check=hashlib.sha256(header)
    for p in out:
        with zipfile.ZipFile(p) as z:
            with z.open(z.namelist()[0]) as f:
                if f.readline()!=header:raise ValueError('Nagłówek')
                for block in iter(lambda:f.read(1024**2),b''):check.update(block)
    if original.digest()!=check.digest():raise ValueError('Niezgodność danych po kompresji')
    print(path.name,'OK',original.hexdigest())
    return out

if __name__=='__main__':
    args=list(map(Path,sys.argv[1:]))
    if not args:args=sorted(Path(__file__).parent.glob('usa500idxusd-m1-*.csv'))
    if not args:raise SystemExit('Umieść program obok CSV lub podaj ścieżki jako argumenty.')
    dest=args[0].parent/'US500_ZIP'
    dest.mkdir(exist_ok=True)
    for f in args:split(f,dest)

