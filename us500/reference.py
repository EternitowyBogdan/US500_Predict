"""Read the issuer's NAV and distribution files offline. Ex-date reinvestment, not an official index."""
from pathlib import Path
import re
from datetime import datetime
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import numpy as np
import pandas as pd
from .core import PLAN,schedule,save,digest,require

NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
NAV='navhist-us-en-spy.xlsx'
DIV='spdr-etf-historical-distributions.xlsx'
BASE='https://www.ssga.com/library-content/products/fund-data/etfs/us/'

def rows(path):
    with ZipFile(path) as z:
        require(sum(t.file_size for t in z.infolist())<160_000_000,'WORKBOOK_SIZE')
        lookup=[''.join(v.itertext()) for v in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        with z.open('xl/worksheets/sheet1.xml') as f:
            for _,r in ET.iterparse(f):
                if r.tag!=NS+'row':continue
                out={}
                for c in r.findall(NS+'c'):
                    key=re.sub(r'[0-9]+$','',c.get('r'))
                    v=c.findtext(NS+'v','')
                    out[key]=lookup[int(v)] if c.get('t')=='s' else v
                r.clear()
                yield out

def proxy(folder):
    ix=schedule('2022-12-30',PLAN['last_day']).index
    month='Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()
    it=rows(folder/NAV)
    next(it)
    require(next(it)['B']=='SPY' and next(it)['B']=='NAV','WRONG_FUND')
    observations=[]
    for row in it:
        if not re.fullmatch(r'\d{1,2}-[a-zA-Z]{3}-\d{4}',row.get('A','')):continue
        d,m,y=row['A'].split('-')
        stamp=pd.Timestamp(year=int(y),month=month.index(m)+1,day=int(d))
        if ix[0]<=stamp<=ix[-1]:
            observations.append((stamp,float(row['B'])))
    df=pd.DataFrame(observations,columns=['date','nav_usd']).set_index('date').sort_index()
    require(df.index.equals(ix) and (df.nav_usd>0).all(),'NAV_COVERAGE')
    df['distribution_usd']=0.
    it=rows(folder/DIV)
    layout=next(it)
    require(layout['D']=='EX-DATE' and layout['G']=='DIVIDEND ($)','DISTRIBUTIONS')
    for row in it:
        if row.get('B')!='SPY':continue
        dt=pd.Timestamp(datetime.strptime(row['D'],'%m/%d/%Y'))
        if not ix[0]<dt<=ix[-1]:continue
        require(dt in ix and row['C']=='78462F103' and df.at[dt,'distribution_usd']==0,'DIVIDEND_DATE')
        df.at[dt,'distribution_usd']=sum(float(row.get(k,'') or 0.) for k in 'GHI')
    require(df.distribution_usd.gt(0).groupby(ix.year).sum().tolist()==[0,4,4,4,3],'DIVIDEND_COUNT')
    df['benchmark_usd']=df.nav_usd*(1.+df.distribution_usd/df.nav_usd).cumprod()
    return df
def marks(dates,fx_path):
    z=pd.read_csv(fx_path,index_col='date',parse_dates=['date']).USDPLN
    require(z.index.is_unique and z.index.is_monotonic_increasing and z.between(1,10).all(),'FX_SERIES')
    def fixing(when):
        pos=z.index.searchsorted(when,side='right')-1
        require(pos.min()>=0,'MISSING_FIXING')
        used=z.index[pos]
        require(((when-used).days<=6).all() and (used<=when).all(),'STALE_FIXING')
        return z.to_numpy()[pos],used
    pre,pre_dt=fixing(dates-pd.Timedelta(days=1))
    mark,asof=fixing(dates)
    return pd.DataFrame({'pre_fx':pre,'pre_fixing':pre_dt,'fx':mark,'fixing':asof},index=dates)

def passive(date_index,fx_path,spy_path,initial=50000.):
    df=pd.read_csv(spy_path,index_col='date',parse_dates=['date'])
    require(date_index.isin(df.index).all() and df.index.is_unique,'UNAVAILABLE')
    x=marks(date_index,fx_path)
    level=df.benchmark_usd.loc[date_index].to_numpy()*x.fx
    require(level.notna().all() and (level>0).all(),'UNAVAILABLE')
    return initial*level/level.iloc[0]

if __name__=='__main__':
    import sys
    folder,target=map(Path,sys.argv[1:3])
    table=proxy(folder)
    table.to_csv(target,mode='x',lineterminator='\n')
    save(target.with_suffix('.json'),dict(kind='SPY adjusted NAV TR proxy USD',adjustment='ex-date, NAV',
         issuer={BASE+f:digest(folder/f) for f in [NAV,DIV]},hash=digest(target),n=len(table)))
    print('SPY',len(table),int(table.distribution_usd.gt(0).sum()))

