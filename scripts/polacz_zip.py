"""Składanie fragmentów utworzonych przez podziel_zip.html. Zachowuje oryginalne archiwa."""
from pathlib import Path
import re, io, zipfile, shutil, tempfile, hashlib, sys

def assemble(paths, dest):
    groups={}
    for p in paths:
        with zipfile.ZipFile(p) as z:
            if len(z.infolist())!=1: raise ValueError('Oczekiwano jednego fragmentu')
            item=z.infolist()[0]
            m=re.fullmatch(r'US500_(ASK|BID)_([0-9]{3})_z_([0-9]{3})[.]part',item.filename)
            if not m or item.file_size>28000000:raise ValueError('Oczekiwano plików z podziel_zip.html')
            key,i,n=m.groups()
            c=groups.setdefault(key,{})
            if int(i) in c:raise ValueError('Powtórzony fragment')
            c[int(i)]=(int(n),p)
    destinations=[]
    for side,parts in groups.items():
        n=max(v[0] for v in parts.values())
        if set(parts)!=set(range(1,n+1)) or any(v[0]!=n for v in parts.values()) or n>40:
            raise ValueError('Niekompletny zestaw '+side)
        dest.mkdir(exist_ok=True,parents=True)
        dst=dest/('US500_'+side+'.zip')
        with tempfile.TemporaryFile(dir=dest) as buf:
            for j in range(1,n+1):
                with zipfile.ZipFile(parts[j][1]) as z:
                    with z.open(z.infolist()[0]) as src:shutil.copyfileobj(src,buf)
            with zipfile.ZipFile(buf) as orig:
                if sum(t.file_size for t in orig.infolist())>650_000_000:raise ValueError('Rozmiar danych')
                if orig.testzip() is not None:raise ValueError('Niepoprawna suma CRC')
            buf.seek(0)
            with dst.open('xb') as f:shutil.copyfileobj(buf,f)
        with dst.open('rb') as f:print(side,dst.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest())
        destinations.append(dst)
    return destinations

if __name__=='__main__':
    assemble([Path(p) for p in sys.argv[2:]],Path(sys.argv[1]))
