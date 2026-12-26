"""Offline release for separate Open and Close forecasts and a 5% change tolerance.

python -m scripts.product24 inputs work_readout --jobs 3
The owner-supplied archives and frozen research checkpoints are private inputs.
"""
from __future__ import annotations

from scripts import d24_run as pipeline  # fixes the thread counts before numerical imports

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import (d24_wire as wire, d24_score as study, d24_vol as ref, fit_rv,
                     sigma24, move24, link24, compare_rv, check24, envelope24)
from us500.core import digest, now, read, require, save, native

RV_METRICS = ['sigma_ok','sigma_ok_pct','sigma_direction','sigma_abs_min','sigma_abs_max',
              'sigma_abs_avg','sigma_abs_median','sigma_abs_std','sigma_relative_n',
              'sigma_relative_min','sigma_relative_max','sigma_relative_avg','sigma_relative_median',
              'sigma_relative_std','rv_ok','mcc','f1','auc','ece','log_sigma_rmse','r2_vs_PERSIST']
SIG_METRICS = ['id','ok','ok_pct','n','paired','direction','direction_pct','ok_paired_pct',
               'abs_min','abs_max','abs_avg','abs_median','abs_std','relative_n','relative_min',
               'relative_max','relative_avg','relative_median','relative_std','complete_n','complete_ok',
               'open_abs_avg','close_abs_avg','magnitude','balanced_pct','direction_paired_pct']


def dates(series):
    return [v.isoformat(sep=" ").replace("+00:00"," UTC") if pd.notna(v) else "" for v in series]


def native_data(base):
    compare_rv.verify(base)
    folder = base/'native24'
    rows = pd.read_parquet(folder/'scores.parquet')
    trio = pd.read_parquet(folder/'trio.parquet')
    trio_days = pd.read_parquet(folder/'dates.parquet')
    data = {}
    for stage in compare_rv.PHASES:
        result = {}
        for key in fit_rv.HORIZONS:
            t,p,l,ratio = fit_rv.load(base,key,stage)
            board = ref.score(t,p,l)
            study_rows = rows[(rows.key==key)&(rows.stage==stage)]
            values = study_rows[study_rows.scope=='2026']
            separate = study_rows[study_rows.scope=='both_disjoint']
            require(values.id.tolist()==board.id.tolist()==separate.id.tolist(),'RV_UI_ORDER')
            extra = values[RV_METRICS].reset_index(drop=True)
            extra['disjoint_n'] = separate.n.to_numpy()
            extra['disjoint_hits'] = separate.hits.to_numpy()
            extra['disjoint_ok'] = separate.sigma_ok.to_numpy()
            daily = []
            if key=='I60':
                a = ref.control_table(t,p,ratio)
                daily = wire.records(a[['actual','eligible','XGB_ok','R2_BASE_ok','OPEN_RATIO_ok','common',
                                   'previous','target','common_strict']])
            table = board[['id','hits','n','accuracy','balanced','coverage','prevalence','brier','qlike',
                           'log_rv_mae','variance_both5']]
            result[key] = dict(daily=daily,table=wire.records(pd.concat([table,extra],axis=1)),
                   estimates=wire.pack(l.reindex(columns=p.columns).to_numpy()),probs=wire.pack(p),
                   outcomes=wire.pack(t.target),prior=wire.pack(t.previous),issue=dates(t.issue),
                   end=t.end.dt.strftime('%Y-%m-%d %H:%M UTC').fillna('').tolist(),
                   signals=wire.pack(wire.code(p.to_numpy()),'u1'),actual=wire.records(t[['actual','eligible']]))
        sub = trio[(trio.stage==stage)&(trio.scope=='common')]
        require(sub.id.tolist()==['XGB','R2_BASE','OPEN_RATIO'],'NATIVE_TRIO_ORDER')
        result['I60']['trio'] = wire.records(sub[['id','n','hits','sigma_ok','sigma_abs_avg','sigma_abs_median']])
        sub = trio_days[trio_days.stage==stage]
        require(sub.session.tolist()==t.index.tolist(),'COMMON_DATES')
        result['I60']['trioDaily'] = wire.records(sub[[f'{id}_{s}' for id in
            ['XGB','R2_BASE','OPEN_RATIO'] for s in ('hat','sigma_ok')]])
        data[stage] = result
    return data


def volatility(base,folder=None):
    folder = folder if folder is not None else base/'move24'
    data = {}
    for stage in sigma24.STAGES:
        target = move24.sigma(base,stage)
        t = target.days
        rank = pd.read_parquet(folder/('sigma_'+stage+'.parquet'))
        require(rank.id.tolist()==target.ids,'SIGMA_ORDER')
        sets = target.values()
        np.testing.assert_array_equal(sets['ok'].sum(0),rank.ok)
        other = pd.read_parquet(folder/('sigma_naive_'+stage+'.parquet')).iloc[0]
        controls = [pd.read_parquet(folder/('sigma_'+k+'_'+stage+'.parquet')) for k in sigma24.CLOCKS]
        aux = controls[0].merge(controls[1],how='inner',on='id',suffixes=('_o','_c'),validate='1:1')
        require(len(aux)==213 and (~aux.has_level_o).sum()==16,'SIGMA_ENDPOINT_MODELS')
        data[stage] = dict(table=wire.records(rank[SIG_METRICS]),
            opening=wire.pack(target.opening),closing=wire.pack(target.closing),
            real=wire.pack(t[['o','c','previous_o','previous_c']]),
            masks=wire.records(t[['can_o','can_c','complete']]),
            aux=wire.records(aux.loc[~aux.has_level_o,['id','n_o','hits_o','n_c','hits_c']]),
            baseline=[int(other.ok),int(other.paired),int(other.direction),float(other.abs_avg)])
    return data


def link(base):
    result = {}
    for s in move24.PHASES:
        p = link24.load(base,s)
        d = p.days
        card = study.Panel(d,p.ids,p.opening,p.closing)
        result['bridge_'+s] = dict(ids=p.ids,opening=wire.pack(p.opening),closing=wire.pack(p.closing),
            crc=wire.integrity(card),first=dates(d.d1_o),second=dates(d.i60_o),
            firstClose=dates(d.d1_c),secondClose=dates(d.i60_c),
            last=d.last_o.dt.strftime('%Y-%m-%d').tolist(),
            lastClose=d.last_c.dt.strftime('%Y-%m-%d').tolist())
    return result


def build(base,output):
    data = base/'dashboard/full.gz'
    require(digest(data)==read(data.with_suffix('.json'))['sha'],'BASE_DASHBOARD')
    info = move24.verify(base)
    view = json.loads(gzip.decompress(data.read_bytes()))
    view['rv'] = native_data(base)
    view['sigma'] = volatility(base)
    view['bridge'] = link(base)
    view['analysis'] = info['analysis']
    envelope24.run(base)
    bounds = pd.read_parquet(base/'feasible24/totals.parquet')
    view['bounds'] = {r.family+'_'+r.stage:[r.n,r.any_hit,r.any_direction,r.any_size,r.convex,r.convex_by_level]
                      for r in bounds.itertuples() if r.sample=='observed'}
    interval = pd.read_parquet(base/'move24/paired_block5_daily.parquet')
    require(interval.id.tolist()==[row[0] for row in view['models']],'PRICE_ID_ORDER')
    view['movementCI'] = wire.records(interval[['ci_lo','ci_hi','simultaneous_lo','simultaneous_hi',
            'A5_delta_pp','A5_lo_pp','A5_hi_pp','A5_simultaneous_lo_pp','A5_p_max','UP_delta_pp','UP_p_max']])
    view['movement'] = {}
    for s in move24.PHASES:
        scores = pd.read_parquet(base/'move24'/('price_'+s+'.parquet'))
        require(scores.id.equals(interval.id),'CHANGE_ORDER')
        view['movement'][s] = wire.pack(scores.ok,'<u2')
    raw = json.dumps(view,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=native).encode()
    compressed = gzip.compress(raw,compresslevel=7,mtime=0)
    target = base/'dashboard/change.gz'
    target.write_bytes(compressed)
    save(target.with_suffix('.json'),dict(sha=digest(target),bytes=len(compressed),
         source=digest(data),movement=digest(base/'move24/issued.json'),script=digest(Path(__file__)),
         bounds=digest(base/'feasible24/issued.json')),
         replace=True)
    wire.render(compressed,output)
    print(now(),'RENDERED',len(compressed),str(output),flush=True)


def extra(inputs,base,output):
    fit_rv.run(inputs,base)
    compare_rv.run(inputs,base)
    sigma24.run(inputs,base)
    link24.run(base)
    move24.run(base)
    check24.run(inputs,base)
    build(base,output)


def main(inputs,base,jobs=3):
    pipeline.main(inputs,base,jobs)
    extra(inputs,base,base/'US500_24H_2026.html')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('inputs',type=Path)
    a.add_argument('base',type=Path)
    a.add_argument('--jobs',type=int,default=3)
    main(**vars(a.parse_args()))
