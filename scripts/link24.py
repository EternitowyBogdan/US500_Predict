"""Separate experimental price mappings of two already-issued volatility scores.

Each endpoint uses its own clock. Raw directional scores for a single volatility
model enter a fixed ridge-logit mapping, separately from the price catalogue.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import (d24_bridge as bridge, d24_core as core, d24_levels as levels,
                     d24_vol as ref, fit_rv, move24)
from us500.core import digest, now, read, require, save
from us500.lock import verify_files


def series(base,key,stage):
    rv = ref.archive(base)
    cal = pd.read_parquet(rv/'study/learn'/key/'clock.parquet')
    past = pd.concat([pd.read_parquet(rv/f/'learn'/key/'expanding/prob.parquet')
                      for f in ('study','wave2/study')],axis=1)
    original,held,_ = ref.load(base,key)
    regime = 'monthly' if stage in ('daily','history') else stage
    t,p,_,_ = fit_rv.load(base,key,regime)
    require(past.columns.equals(p.columns) and held.columns.equals(p.columns) and
            t.index.equals(held.loc['2026'].index) and past.index.max().year==2024,'LINK_INPUT')
    data = pd.concat([past,held.loc['2025'],p])
    issued = pd.concat([cal.issue,original.issue]).loc[data.index]
    require(data.index.is_unique and data.index.is_monotonic_increasing,'LINK_ORDER')
    return data,issued


def inputs(d,source):
    a,b = (bridge.previous_issues(x,t,d.y.issue) for x,t in source)
    return a[0],b[0],a[1],b[1]


def config(base):
    return dict(code={p.name:digest(p) for p in (Path(__file__),Path(bridge.__file__),
         Path(move24.__file__),Path(fit_rv.__file__),Path(levels.__file__))},
         source={m:core.input_digests(base,m) for m in ['open','close']},legacy=ref.CHECK,
         clocks={k:digest(base/'full_rv'/k/'issued.json') for k in ['D1','I60']},
         control=digest(base/'bridge/fixed24/issued.json'))


def load(base,stage):
    require(stage in move24.PHASES,'LINK_STAGE')
    path = base/'link24'/stage
    info = read(path/'issued.json')
    require(read(path.parent/'plan.json')['config']==config(base) and
            info['lock']==digest(path.parent/'plan.json') and
            info['in_sample']==(stage=='fit26'),'LINK_MODEL')
    verify_files(path,info['files'])
    clock,a,b = (pd.read_parquet(path/(name+'.parquet')) for name in ('dates','opening','closing'))
    require(a.index.equals(b.index) and a.index.equals(clock.index) and a.columns.equals(b.columns) and
            len(a.columns)==213,'LINK_SHAPE')
    for s,target in [('o','open_ts'),('c','end_ts')]:
        cutoff = clock['issue_'+s]
        require((clock[target]-cutoff==pd.Timedelta(hours=24)).all() and
                (clock['i60_'+s]<=cutoff).all() and (clock['d1_'+s]<=cutoff).all() and
                (stage=='fit26' or (clock['last_'+s]<cutoff).all()), 'LINK_TIME')
    return move24.Panel(clock,list(a),a.to_numpy(),b.to_numpy())


def run(base):
    path = base/'link24'
    path.mkdir(exist_ok=True,parents=True)
    spec = config(base)
    plan = path/'plan.json'
    if plan.exists():
        require(read(plan)['config']==spec,'LINK_RECIPE')
    else:
        save(plan,dict(utc=now(),config=spec))
    if all((path/s/'issued.json').exists() for s in move24.PHASES):
        for stage in move24.PHASES:
            load(base,stage)
        return
    data = {k:core.sample(base,k) for k in ['open','close']}
    history = {}
    chron = [series(base,k,'history') for k in ('D1','I60')]
    for k,d in data.items():
        a,b,_,_ = inputs(d,chron)
        history[k] = bridge.estimate(d,a,b,'history')
    for stage in move24.PHASES:
        dest = path/stage
        if (dest/'issued.json').exists():
            load(base,stage)
            continue
        dest.mkdir(exist_ok=True)
        print(now(),'LINK',stage,'START',flush=True)
        source = [series(base,k,stage) for k in ('D1','I60')]
        day = pd.read_parquet(base/'source/truth.parquet').loc['2026'].copy()
        levels_out = []
        for k,d in data.items():
            s = k[0]
            a,b,issue1,issue2 = inputs(d,source)
            past = history[k]
            if stage=='fixed24':
                # Historical pool inputs through 2024 are common. Match the legacy adapter
                # even for the first 2026 issue by using its exact 2025 path.
                olda,_ = bridge.signal(base,d,'D1')
                oldb,_ = bridge.signal(base,d,'I60')
                pd.testing.assert_frame_equal(a,olda)
                pd.testing.assert_frame_equal(b,oldb)
            p = past.loc[core.FIRST:] if stage=='monthly' else bridge.estimate(d,a,b,stage)
            op,cl,log = levels.predict(d,stage,past,p)
            if stage=='fixed24' and k=='close':
                np.testing.assert_allclose(cl,bridge.load(base,stage).closing,rtol=0.,atol=2.e-8,equal_nan=True)
            ts = d.y.loc[core.FIRST:]
            day['issue_'+s],day['ref_'+s] = ts.issue,ts.pre
            day['anchor_'+s],day['age_min_'+s] = ts.anchor,ts.age_min
            day['d1_'+s],day['i60_'+s] = issue1.loc[day.index],issue2.loc[day.index]
            day['last_'+s] = log.mature
            levels_out.append(pd.DataFrame(op if k=='open' else cl,index=p.index,columns=p.columns))
        a,b = levels_out
        panel = move24.Panel(day,list(a),a.to_numpy(),b.to_numpy())
        out = move24.summary(panel.ids,day.index,panel.values())
        for name,f in [('dates',day),('opening',a),('closing',b),('scores',out)]:
            f.to_parquet(dest/(name+'.parquet'),compression='zstd')
        require(spec==config(base),'LINK_CHANGED')
        save(dest/'issued.json',dict(utc=now(),lock=digest(plan),in_sample=stage=='fit26',
             files={f.name:digest(f) for f in dest.glob('*.parquet')}))
        load(base,stage)
        print(now(),'LINK',stage, 'OK',out.ok.max(),'ISSUED',out.paired.min(),out.paired.max(),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    run(**vars(parser.parse_args()))
