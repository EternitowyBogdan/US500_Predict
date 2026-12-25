"""Generuj niezależny, lokalny kalkulator ze wskazanej, niezmienionej receptury."""
import sys,json
from pathlib import Path
import pandas as pd
from us500.core import schedule,read,PLAN,START,ONE,require

def parameters(registry):
    s=schedule(PLAN['first_day'],PLAN['last_day'])
    rows=[[str(day.date()),int((z.open-START)//ONE),int((z.close-START)//ONE)] for day,z in s.iterrows()]
    item=read(registry)['GPX_2_0001']
    require(item['group']=='PD19+E11+S17' and item['window']==6 and item['step']==1,'INCOMPATIBLE_SPEC')
    return dict(calendar=rows,point=item['params']['point'])

def render(registry,out):
    base=Path(__file__).parent
    template=(base/'quick.html').read_text(encoding='utf-8')
    data=json.dumps(parameters(registry),separators=(',',':'),allow_nan=False)
    page=template.replace('/*WORKER*/',(base/'quick.js').read_text(encoding='utf-8')).replace('/*INPUTS*/',data)
    out.write_text(page,encoding='utf-8')
if __name__=='__main__':
    render(*map(Path,sys.argv[1:3]))
