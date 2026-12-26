"""Compact, fully offline forecast tables for the Polish dashboard.

Store the exact numerical readout factors and observed update order rather than
rounding 15 million price pairs. Check reconstructed values and status bits
against the independent outputs on disk before publishing the local HTML.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
import zlib
import numpy as np
import pandas as pd
from scripts import (d24_score as score, d24_core as core, d24_pool, d24_vol, d24_levels as head,
                     d24_reference as ref, d24_bridge as bridge, d24_roll, d24_cash)
from us500.core import ROOT, native, digest, read, require, save


def pack(x,fmt='<f8'):
    return base64.b64encode(np.ascontiguousarray(x,dtype=fmt).tobytes()).decode('ascii')


def unpack(value,fmt='<f8'):
    return np.frombuffer(base64.b64decode(value),dtype=fmt)


def code(scores):
    return np.where(np.isnan(scores),0,np.where(scores>=.5,2,1)).astype('uint8')


def records(df):
    return json.loads(df.to_json(orient='values',date_format='iso',double_precision=15))


def integrity(panel):
    v = score.indicators(panel)
    flags = np.zeros_like(v['green'],dtype=np.uint8)
    for k,item in enumerate(['valid','direction','open5','close5','green','close_green',
                             'move_green','return_green']):
        flags |= v[item].astype('uint8')<<k
    return int(zlib.crc32(flags.tobytes()))


def compress(d,stage,prior,scores,clock,err):
    """Export a seed and already-mature residual updates in the exact sequence of fits."""
    start = int(d.ix.searchsorted(core.FIRST))
    z = prior.to_numpy(copy=True)
    if stage=='daily':
        z[start:] = scores
    ok = d.labels & np.isin(d.sign,[-1.,1.]) & np.isfinite(err).all(1)
    first = core.boundary(d,stage,start)
    corr = head.Correction(z.shape[1])
    corr.update(first,z,err,ok)
    ticks = []
    flow = []
    cursor = first
    for _,q in core.folds(d,stage,0,1):
        stop = core.boundary(d,stage,q[0])
        flow.extend((cursor+np.flatnonzero(ok[cursor:stop])).tolist())
        ticks.extend([len(flow)]*len(q))
        cursor = stop
    use = np.asarray(flow,int)
    return dict(raw=pack(code(scores),'u1'),seed=pack(corr.sums),offset=pack(clock.offset_pb),
                mag=pack(clock.mag_pb),anchor=pack(d.y.pre.iloc[start:]),changes=ticks,
                adjust=pack(err[use]),previous=pack(code(z[use]),'u1'),
                last=clock.last_label.dt.strftime('%Y-%m-%d').tolist(),
                n=clock.n.to_list())


def restore(payload,m):
    """Straight-line decoder used as an audit of every pair sent to the browser."""
    n = len(payload['changes'])
    scores = unpack(payload['raw'],'u1').reshape(n,m)
    history = unpack(payload['previous'],'u1').reshape(-1,m)
    err = unpack(payload['adjust']).reshape(-1,2)
    s = unpack(payload['seed']).reshape(2,3,m).copy()
    anchor,offset,mag = [unpack(payload[k]) for k in ('anchor','offset','mag')]
    a = np.empty((n,m))
    b = np.empty_like(a)
    k = 0
    for i,stop in enumerate(payload['changes']):
        while k<stop:
            for j in [0,1]:
                r = (history[k]==j+1).astype(float)
                s[j,0] += r
                s[j,1] += r*err[k,0]
                s[j,2] += r*err[k,1]
            k += 1
        total = s.sum(0)
        centre = total[1:]/np.maximum(1.,total[0])
        diff = (s[:,1:]-s[:,0:1]*centre)/(s[:,0:1]+128.)
        pos = scores[i]==2
        g = offset[i]+np.where(pos,diff[1,0],diff[0,0])
        r = np.expm1(np.log1p(mag[i])+np.where(pos,diff[1,1],diff[0,1]))
        valid = scores[i]!=0
        a[i] = np.where(valid,anchor[i]*np.exp(g/1.e4),np.nan)
        b[i] = a[i]*np.exp(np.where(pos,1.,-1.)*np.maximum(r,.01)/1.e4)
    require(k==len(err)==len(history),'RESIDUAL_SEQUENCE')
    return a,b


def layer(base,d,prior,err,method,stage):
    clock,scores,a,b = head.values(base,method,stage)
    wire = compress(d,stage,prior,scores,clock,err)
    op,cl = restore(wire,scores.shape[1])
    diffs = []
    for expected,actual in [(a,op),(b,cl)]:
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-8,equal_nan=True)
        diffs.append(float(np.nanmax(np.abs(actual-expected))))
    data = score.fetch(base,method,stage)
    test = score.Panel(data.days,data.ids,op,cl)
    require(integrity(data)==integrity(test),'STATUS_WIRE')
    return wire,max(diffs)


def fields(base,method):
    t = pd.read_parquet(base/method/'time.parquet').loc[core.FIRST:].copy()
    for col in ['issue','anchor']:
        if method=='pre' and col=='issue':
            t[col] = t[col].dt.strftime('%Y-%m-%d %H:%M:%S.%f').str[:-3]+' UTC'
        else:
            t[col] = t[col].dt.strftime('%Y-%m-%d %H:%M UTC')
    return records(t[['issue','anchor','age_min','ref']])


def forecasts(base,partial=False):
    packed,checks,hashes,ages,summary = {},{},{},{},{}
    for method in ['close','open','pre']:
        k = 'fixed24' if method=='pre' else 'history'
        if partial and not (base/('pools_'+method)/k/'issued.json').exists():
            continue
        d = core.sample(base,method)
        ages[method] = fields(base,method)
        prior = d24_pool.load(base,method,k)
        err = head.Head(d).residuals()
        for stage in ['fixed24'] if method=='pre' else head.MODES:
            token = method+'_'+stage
            if partial and not (base/'tables'/token/'issued.json').exists():
                continue
            packed[token],checks[token] = layer(base,d,prior,err,method,stage)
            print('READOUT',token,'max point difference',checks[token],flush=True)
    for method,stage in score.EXPERIMENTS:
        token = method+'_'+stage
        if partial and not (base/'tables'/token/'issued.json').exists():
            continue
        hashes[token] = integrity(score.fetch(base,method,stage))
        m = score.validate(base,method,stage)
        summary[token] = pack(m.green,'<u2')
    return dict(tables=packed,clocks=ages,hashes=hashes,overview=summary),checks


def intervals(base,partial):
    file = base/'inference/close_daily/block5.parquet'
    if partial and not file.exists():
        return None
    r = read(file.parent/'issued.json')
    require(digest(file)==r['files'][file.name] and d24_pool.ids(base)==
            pd.read_parquet(file,columns=['id']).id.tolist(),'INTERVAL_KEYS')
    return records(pd.read_parquet(file,columns=['ci_lo','ci_hi','UP_delta_pp','UP_lo_pp',
                      'UP_hi_pp','UP_p_max','UP_simultaneous_lo_pp','A5_delta_pp','A5_p_max']))


def risk_readout(base,partial):
    out = {}
    for stage in head.MODES:
        token = 'bridge_'+stage
        if partial and not (base/'bridge'/stage/'issued.json').exists():
            continue
        p = bridge.load(base,stage)
        c = pd.read_parquet(base/'bridge'/stage/'clock.parquet')
        out[token] = dict(ids=p.ids,opening=pack(p.opening),closing=pack(p.closing),crc=integrity(p),
                          first=p.days.issue_d1.dt.strftime('%Y-%m-%d %H:%M UTC').tolist(),
                          second=p.days.issue_i60.dt.strftime('%Y-%m-%d %H:%M UTC').tolist(),
                          last=c.last_label.dt.strftime('%Y-%m-%d').tolist())
    return out


def variance(base,partial):
    variants = {}
    for stage in ['fixed24','fixed25','monthly']:
        data = {}
        for key in ['I60','D1','D5','D20']:
            if partial and stage!='fixed24':
                path = base/'variance/update'/key/('fixed25' if stage=='fixed25' else '2026-12')
                if not (path/'issued.json').exists():
                    continue
            t,p,l,ratio = d24_roll.load(base,key,stage)
            board = d24_vol.score(t,p,l)
            subset = t.eligible & p.notna().all(1)
            require((subset==t.eligible).all(),'UNEQUAL_RV_SUPPORT')
            daily = []
            if key=='I60':
                a = d24_vol.control_table(t,p,ratio)
                daily = records(a[['actual','eligible','XGB_ok','R2_BASE_ok','OPEN_RATIO_ok','common',
                                   'previous','target','common_strict']])
            levels = l.reindex(columns=p.columns)
            data[key] = dict(daily=daily,table=records(board[['id','hits','n','accuracy','balanced',
                        'coverage','prevalence','brier','qlike','log_rv_mae','variance_both5']]),
                        estimates=pack(levels.to_numpy()),probs=pack(p.to_numpy()),
                        outcomes=pack(t.target.to_numpy()),prior=pack(t.previous.to_numpy()),
                        signals=pack(code(p.to_numpy()),'u1'),actual=records(t[['actual','eligible']]))
        if data:
            variants[stage] = data
    return variants


def paired_results(base,partial):
    dest = base/'matched'
    if partial and not (dest/'audit.json').is_file():
        return {}
    audit = read(dest/'audit.json')
    require(all(digest(dest/k)==v for k,v in audit['files'].items()),'PAIRED_CHECK')
    summary = pd.read_parquet(dest/'scores.parquet')
    intervals = pd.read_parquet(dest/'intervals.parquet')
    out = {}
    for key in ('fixed24','fixed25','monthly'):
        nonoverlap = summary[(summary.stage==key)&(summary.scope=='disjoint')]
        common = intervals[(intervals.stage==key)&(intervals.scope=='common')&(intervals.block==5)]
        require(list(nonoverlap.id)==['XGB','R2_BASE','OPEN_RATIO'] and
                list(common.test)==['accuracy','balanced','vs_R2_BASE','vs_OPEN_RATIO'],'MATCH_ORDER')
        out[key] = dict(disjoint=records(nonoverlap[['n','hits','pct']]),
                        intervals=records(common[['score','lo95','hi95','family_lower','required']]))
    return out


def assemble(base,partial=False):
    forecasts_raw,checks = forecasts(base,partial)
    p = ref.endpoint_table(base)
    cal = p[['open_ts','end_ts','o','c','spx_o','spx_c','clean']].copy()
    for col in ('open_ts','end_ts'):
        cal[col] = cal[col].dt.strftime('%Y-%m-%d %H:%M UTC')
    cal.insert(0,'day',p.index.strftime('%Y-%m-%d'))
    summary = dict(**forecasts_raw,dates=records(cal),models=records(
        d24_pool.catalogue_frame(base)[['id','title','family','algo']]),
        ci=intervals(base,partial),rv=variance(base,partial),bridge=risk_readout(base,partial),
        matched=paired_results(base,partial),cash=d24_cash.view(base,partial))
    if not partial:
        require(len(summary['hashes'])==16 and len(summary['tables'])==11 and
                len(summary['bridge'])==5 and len(summary['rv'])==3 and
                all(len(v)==4 for v in summary['rv'].values()) and len(summary['matched'])==3 and
                summary['ci'] is not None,'RELEASE_COVERAGE')
    return summary,checks


def render(data,output):
    layout = (ROOT/'scripts/d24_layout.html').read_text(encoding='utf-8')
    source = (ROOT/'scripts/d24_dashboard.js').read_text(encoding='utf-8')
    require(layout.count('@@PAYLOAD@@')==layout.count('@@APPLICATION@@')==1 and
            '</script>' not in source,'DASHBOARD_TEMPLATE')
    payload = base64.b64encode(data).decode('ascii')
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(layout.replace('@@PAYLOAD@@',payload).replace('@@APPLICATION@@',source),encoding='utf-8')


def build(base,output,partial=False):
    data,checks = assemble(base,partial)
    raw = json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=native).encode('utf-8')
    compressed = gzip.compress(raw,compresslevel=7,mtime=0)
    folder = base/'dashboard'
    folder.mkdir(exist_ok=True)
    filename = folder/('sample.gz' if partial else 'full.gz')
    filename.write_bytes(compressed)
    save(folder/('sample.json' if partial else 'full.json'),dict(sha=digest(filename),
         bytes=len(compressed),script=digest(Path(__file__)),checks=checks),replace=True)
    print('Packed',len(compressed),flush=True)
    if output:
        render(compressed,output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--cached',action='store_true')
    args = p.parse_args()
    if args.cached:
        name = args.base/'dashboard'/('sample' if args.partial else 'full')
        require(args.output and read(name.with_suffix('.json'))['sha']==digest(name.with_suffix('.gz')),
                'CACHE_HASH')
        render(name.with_suffix('.gz').read_bytes(),args.output)
    else:
        build(args.base,args.output,args.partial)
