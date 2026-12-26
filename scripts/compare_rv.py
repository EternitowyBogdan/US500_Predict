"""Separate native variance forecasts and realized-volatility changes.

Keep the historical binary decision, the predicted variance, and the change
between the unannualized standard deviations in different columns.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import (fit_rv, move24, vol_scores, d24_vol, d24_matched,
                     d24_source, vol_measure)
from us500.core import digest, now, read, require, save
from us500.lock import verify_files

PHASES = ('fit26','fixed24','fixed25','monthly')


def levels(t,estimates):
    require(t.index.equals(estimates.index) and t.eligible.all(), 'EVALUATION_LABELS')
    actual = t.target.to_numpy()[:,None]
    previous = t.previous.to_numpy()[:,None]
    values = estimates.to_numpy()
    require(np.isfinite(values).all() and (values>0).all(), 'LEVEL_ESTIMATES')
    sigma = move24.score_change(np.sqrt(actual)-np.sqrt(previous),np.sqrt(values)-np.sqrt(previous))
    rv = move24.score_change(actual-previous,values-previous)
    a = move24.summary(list(estimates),t.index,sigma).set_index('id')
    out = a[['n','ok','ok_pct','direction','direction_pct','magnitude','magnitude_pct','rmse',
             *[k for k in a if k.startswith(('abs_','relative_','signed_'))]]].add_prefix('sigma_')
    out['rv_ok'] = rv['ok'].sum(0)
    out['rv_ok_pct'] = 100.*rv['ok'].mean(0)
    out['rv_abs_mae'] = np.mean(abs(values-actual),axis=0)
    out['sigma_level_ok'] = (abs(np.sqrt(values)-np.sqrt(actual))<=.05*np.sqrt(values)).sum(0)
    r = actual/values
    out['qlike'] = np.mean(r-np.log(r)-1.,axis=0)
    out['log_sigma_mae'] = np.mean(.5*abs(np.log(r)),axis=0)
    out['log_sigma_rmse'] = np.sqrt(np.mean((.5*np.log(r))**2,axis=0))
    for k in ('PERSIST','HAR','R2_BASE'):
        if k in out.index:
            out['r2_vs_'+k] = 1.-move24.ratio(out.log_sigma_rmse**2,out.at[k,'log_sigma_rmse']**2)
    return out


def performance(t,p,l,mask):
    sample = t.loc[mask]
    require(sample.eligible.all() and sample.index.year.min()==sample.index.year.max()==2026,
            'RV_SUBSET')
    q = p.loc[mask].to_numpy()
    y = sample.actual.to_numpy(int)
    scores = pd.DataFrame(vol_scores.classification(y,q), index=p.columns)
    c = np.minimum((10*q).astype(int),9)
    scores['ece'] = sum(abs(np.where(c==i,q-y[:,None],0.).sum(axis=0)) for i in range(10))/len(y)
    scores['calendar'] = len(t)
    scores['eligible'] = int(t.eligible.sum())
    scores['calendar_coverage'] = len(sample)/len(t)
    scores['level'] = scores.index.isin(l.columns)
    result = scores.join(levels(sample,l.loc[mask]))
    ok = p.loc[mask,l.columns].ge(.5).to_numpy()==y[:,None]
    tol = np.abs(sample.target.to_numpy()[:,None]-l.loc[mask].to_numpy())<=.05*l.loc[mask].to_numpy()
    result.loc[l.columns,'class_and_level_5'] = (ok&tol).sum(0)
    result.loc[l.columns,'class_and_change_5'] = (ok&(
        abs(np.sqrt(l.loc[mask].to_numpy())-np.sqrt(sample.target.to_numpy()[:,None]))<=
        .05*abs(np.sqrt(l.loc[mask].to_numpy())-np.sqrt(sample.previous.to_numpy()[:,None])))).sum(0)
    return result.rename_axis('id').reset_index()


def multiplier(base,stage,index):
    folder = base/'variance/update/I60'

    def factor(part):
        file = base/'full_rv/I60' if part=='fit26' else folder/part
        return float(read(file/'issued.json')['fit']['ratio'])

    if stage=='monthly':
        return np.array([factor(k.strftime('%Y-%m')) for k in index])
    return np.full(len(index),factor('replay' if stage=='fixed24' else stage))


def controls(base,t,p,l,sign,op,stage):
    day = d24_vol.control_table(t,p,sign)
    ratio = multiplier(base,stage,day.index)
    predicted = (op*ratio).where(op.gt(0)&day.previous.gt(0))
    derived = predicted.gt(day.previous).astype(float).where(predicted.notna())
    np.testing.assert_array_equal(derived,sign)
    refs = l[['XGB','R2_BASE']].assign(OPEN_RATIO=predicted)
    for k in refs:
        day[k+'_hat'] = refs[k]
        f = np.sqrt(refs[k])-np.sqrt(day.previous)
        d = np.sqrt(day.target)-np.sqrt(day.previous)
        z = move24.score_change(d,f)
        day[k+'_sigma_ok'] = np.where(z['valid'],z['ok']*1.,np.nan)
    day['factor'] = ratio
    day['opening_rv'] = op
    day['session'] = day.index
    day['stage'] = stage
    return day,refs


def matched(daily):
    masks = pd.concat([day.common for day,_ in daily.values()],axis=1)
    common = masks.all(axis=1)
    output = []
    for stage,(day,refs) in daily.items():
        selections = {'common':common,'disjoint':d24_matched.disjoint(day.assign(common=common)),
                      'complete':common & day.common_strict}
        for name,mask in selections.items():
            first = d24_matched.panel_report(day,mask,name)[0].set_index('id')
            level = levels(day.loc[mask],refs.loc[mask])
            combined = first.join(level).reset_index().assign(stage=stage)
            for k in refs:
                require(day.loc[mask,k+'_sigma_ok'].sum()==level.at[k,'sigma_ok'],'SIGMA_COUNT')
            output.append(combined)
    return pd.concat(output,ignore_index=True)


def config(base):
    return dict(code={p.name:digest(p) for p in (Path(__file__),Path(fit_rv.__file__),Path(move24.__file__),
                     Path(d24_matched.__file__),Path(vol_scores.__file__))},
                runs={k:digest(base/'full_rv'/k/'issued.json') for k in vol_measure.HORIZONS},
                control=digest(base/'matched/audit.json'))


def verify(base):
    directory = base/'native24'
    info = read(directory/'issued.json')
    require(info['lock']==digest(directory/'plan.json') and
            read(directory/'plan.json')['config']==config(base),'VOL_RESULTS_ORIGIN')
    verify_files(directory,info['files'])
    return info


def run(inputs,base):
    dest = base/'native24'
    dest.mkdir(exist_ok=True,parents=True)
    spec = config(base)
    if (dest/'issued.json').exists():
        return verify(base)
    if (dest/'plan.json').exists():
        require(read(dest/'plan.json')['config']==spec,'NATIVE_SETTINGS')
    else:
        save(dest/'plan.json',dict(utc=now(),config=spec))
    raw = d24_source.minute_history(inputs,base/'source')
    cal = pd.read_parquet(base/'source/calendar.parquet')
    panel = vol_measure.make_panel(raw,cal)
    rows,days = [],{}
    for k,h in vol_measure.HORIZONS.items():
        expected = vol_measure.labels(panel,k).loc['2026']
        for stage in PHASES:
            t,p,l,ratio = fit_rv.load(base,k,stage)
            pd.testing.assert_frame_equal(t,expected,check_exact=True,check_freq=False)
            old = d24_vol.score(t,p,l)
            if k=='I60':
                days[stage] = controls(base,t,p,l,ratio,panel.opening.rv.loc[t.index],stage)
            for name,mask in vol_scores.subsets(t,h):
                if name in ('both','2025') or not mask.any():
                    continue
                section = performance(t,p,l,mask)
                if name=='2026':
                    for c,f in [('hits','hits'),('balanced','balanced'),('qlike','qlike'),('brier','brier'),
                                ('class_and_level_5','variance_both5'),('log_sigma_mae','log_rv_mae')]:
                        np.testing.assert_allclose(section[c],old[f],rtol=0.,atol=2.e-10,equal_nan=True)
                rows.append(section.assign(stage=stage,key=k,scope=name))
            print(now(),k,stage,'EVALUABLE',int(t.eligible.sum()),flush=True)
    scores = pd.concat(rows,ignore_index=True)
    table = matched(days)
    result = dict(scores=scores,trio=table,dates=pd.concat([d for d,_ in days.values()],ignore_index=True))
    for k,f in result.items():
        f.to_parquet(dest/(k+'.parquet'),compression='zstd',index=False)
    require(spec==config(base),'CHANGE_DURING_ANALYSIS')
    save(dest/'issued.json',dict(utc=now(),lock=digest(dest/'plan.json'),
         files={p.name:digest(p) for p in dest.glob('*.parquet')}))
    print(table.query('scope=="common"')[['id','stage','n','hits','sigma_ok']].to_string(index=False),flush=True)
    return verify(base)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('base',type=Path)
    run(**vars(parser.parse_args()))
