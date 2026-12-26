"""Independent, optional SPX cash close comparison. All forecasts stay frozen.

A reference quote observed exactly 24h earlier is required for a direction test.
The OHLC versus M1 question stays separate. Only derived summaries are exported.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import d24_score as study
from us500.core import digest, now, read, require, save
from us500.lock import verify_files

PRICES = 'https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv'
CONTROL = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2025-12-31&coed=2026-12-24'


def closes(path,index):
    source,control = path/'SPX_history.csv',path/'sp500_fred.csv'
    raw = pd.read_csv(source)
    raw['DATE'] = pd.to_datetime(raw.DATE,format='%m/%d/%Y')
    frame = raw.set_index('DATE').SPX.sort_index().loc[index.min():index.max()]
    aux = pd.read_csv(control,parse_dates=['observation_date']).set_index('observation_date').SP500
    require(frame.index.is_unique and aux.index.is_unique and index.is_monotonic_increasing and
            index.is_unique,'CASH_KEYS')
    dates = frame.index.difference(index)
    main = frame.reindex(index)
    check = pd.to_numeric(aux.reindex(index),errors='coerce')
    mask = check.notna()
    require(np.isfinite(main).all() and (main>0).all() and mask.any(),'CASH_GAP')
    require(np.allclose(main[mask],check[mask],rtol=0.,atol=.00001),'CASH_CONTROL')
    return main,dict(primary=PRICES,control=CONTROL,verified=int(mask.sum()),sessions=len(main),
                     excluded=dates.strftime('%Y-%m-%d').tolist(),
                     sources={p.name:digest(p) for p in (source,control)})


def measures(actual,estimate,reference,allow):
    """Distinguish a simple level check from a true 24-hour pair."""
    x = np.asarray(actual,dtype=float)[:,None]
    origin = np.asarray(reference,dtype=float)[:,None]
    mask = np.asarray(allow,dtype=bool)
    y = np.asarray(estimate,dtype=float)
    require(len(x)==len(origin)==len(y)==len(mask) and y.ndim==2 and mask.ndim==1 and
            x.shape==origin.shape==(len(y),1) and np.isfinite(x).all() and (x>0).all() and
            np.isfinite(origin[mask]).all() and (origin[mask]>0).all() and mask.any() and
            (np.isnan(y)|(np.isfinite(y)&(y>0))).all(),'CASH_SHAPE')
    valid = np.isfinite(y)
    e = np.abs(y-x)
    direction = valid&(np.sign(y-origin)==np.sign(x-origin))
    level = valid&(e<=.05*y)
    hits = direction&level
    info = dict(n=len(x),level5=level.sum(0),issued=valid.sum(0),n24=int(mask.sum()),
                up24=int((x[mask]>origin[mask]).sum()),dir24=direction[mask].sum(0),
                green24=hits[mask].sum(0),green_pct=100.*hits[mask].mean(0),
                eligible_issued=valid[mask].sum(0),mae24=np.nanmean(e[mask],axis=0))
    for k,item in [('pts',e),('pct',e*100./y)]:
        for name,fun in [('min',np.nanmin),('max',np.nanmax),('avg',np.nanmean),
                         ('median',np.nanmedian),('std',np.nanstd)]:
            info[k+'_'+name] = fun(item,axis=0)
    return info,hits


def compare(panel,external):
    d = panel.days
    require(external.index.equals(d.index) and
            (d.open_ts-d.issue_o==pd.Timedelta('24h')).all() and
            (d.end_ts-d.issue_c==pd.Timedelta('24h')).all(), 'CASH_CLOCK')
    fo,fc = d.age_min_o.eq(0),d.age_min_c.eq(0)
    joint = fo&fc
    intersect = fc&(d.end_ts.shift()==d.issue_c)
    require(intersect.any() and joint.any() and
            (d.ref_c[intersect]==d.c.shift()[intersect]).all(),'REFERENCE_POINT')
    out = {'id':panel.ids}
    commands = [('open',d.o,panel.opening,d.ref_o,fo),('close',d.c,panel.closing,d.ref_c,fc),
                ('paired',d.c,panel.closing,d.ref_c,intersect),
                ('spx',external,panel.closing,external.shift(),intersect)]
    statuses = {}
    for kind,x,y,start,scope in commands:
        info,statuses[kind] = measures(x,y,start,scope)
        out.update({kind+'_'+k:v for k,v in info.items()})
    out['both_n24'] = int(joint.sum())
    out['both_green24'] = (statuses['open']&statuses['close'])[joint].sum(0)
    return pd.DataFrame(out),dict(calendar=len(d),dual=int(joint.sum()),
               like_for_like=int(intersect.sum()),same_sign=int((np.sign(external.diff()[intersect])==
                                              np.sign(d.c.diff()[intersect])).sum()))


def run(base,sources,partial=False):
    """Supply the Cboe daily file and a FRED control CSV in a separate local folder."""
    dest = base/'cash24'
    dest.mkdir(exist_ok=True,parents=True)
    truth = pd.read_parquet(base/'source/truth.parquet').loc['2026']
    price,provenance = closes(sources,truth.index)
    hashes,counts = {},{}
    for clock,stage in study.EXPERIMENTS:
        if clock!='dual':
            continue
        receipt = base/'tables'/('dual_'+stage)/'issued.json'
        if partial and not receipt.is_file():
            continue
        data = study.fetch(base,'dual',stage)
        original = study.validate(base,'dual',stage)
        metrics,timing = compare(data,price)
        for k in ('open','close'):
            require(np.array_equal(metrics[k+'_green24'],original[k+'_24_green']) and
                    np.array_equal(metrics[k+'_dir24'],original[k+'_24_dir']),'EXACT_DAY_MATCH')
        counts[stage] = timing
        hashes[stage] = digest(receipt)
        metrics.to_parquet(dest/(stage+'.parquet'),compression='zstd',index=False)
    require(partial or len(hashes)==5,'ALL_CASH_STAGES')
    save(dest/('trial.json' if partial else 'ready.json'),dict(utc=now(),source=provenance,
           code=digest(Path(__file__)),summaries=counts,inputs=hashes,
           files={k+'.parquet':digest(dest/(k+'.parquet')) for k in hashes}),replace=True)


def view(base,partial):
    """The main study remains fully runnable if the independent control is absent."""
    root = base/'cash24'
    path = root/('trial.json' if partial else 'ready.json')
    if not path.exists():
        return {}
    meta = read(path)
    require(meta['code']==digest(Path(__file__)) and (partial or len(meta['inputs'])==5),
            'CASH_RECEIPT')
    verify_files(root,meta['files'])
    output = {}
    for stage,h in meta['inputs'].items():
        receipt = base/'tables'/('dual_'+stage)/'issued.json'
        df = pd.read_parquet(root/(stage+'.parquet'))
        require(digest(receipt)==h and df.id.tolist()==study.validate(base,'dual',stage).id.tolist(),
                'CASH_ORDER')
        cols = ['n','level5','pts_avg','n24','up24','dir24','green24','mae24']
        fields = [k+'_'+v for k in ['open','close','paired','spx'] for v in cols]
        output[stage] = df[fields+['both_n24','both_green24']].to_numpy().tolist()
    return dict(results=output,verified=meta['source']['verified'],excluded=meta['source']['excluded'])


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    a.add_argument('sources',type=Path)
    a.add_argument('--partial',action='store_true')
    run(**vars(a.parse_args()))
