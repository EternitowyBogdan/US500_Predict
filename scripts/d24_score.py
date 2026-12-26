"""One status per model per 2026 session. Inputs are never rounded before scoring."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import d24_levels as levels, d24_core as core, d24_pool
from us500.core import digest, now, read, require, save

DATES = ('close','open','dual','pre')
FOCUS = ('M09','GPX_3_0955','A5','UP','HIST','A4','A6','F501','F502')
TOL = (.1,.25,.5,1.,2.,5.)
EXPERIMENTS = [(k,m) for k in DATES[:-1] for m in levels.MODES]+[('pre','fixed24')]


@dataclass
class Panel:
    days: pd.DataFrame
    ids: list
    opening: np.ndarray
    closing: np.ndarray

    def validate(self):
        require(self.days.index.is_unique and self.days.index.is_monotonic_increasing and
                self.days.eligible.fillna(False).all() and np.isfinite(self.days[['o','c']]).all().all() and
                self.days.index.year.min()==self.days.index.year.max()==2026,
                'EVALUATION_PERIOD')
        require(self.opening.shape==self.closing.shape==(len(self.days),len(self.ids)) and
                len(set(self.ids))==len(self.ids),'PAIR_AXIS')
        require(all(((a>0)|np.isnan(a)).all() and not np.isinf(a).any() for a in
                    [self.opening,self.closing,self.days.o.values,self.days.c.values]),'LEVEL_RANGE')
        return self


def fetch(base,method,stage):
    require((method,stage) in EXPERIMENTS,'EVALUATION_SPEC')
    left,right = ('open','close') if method=='dual' else (method,method)
    truth = pd.read_parquet(base/'source/truth.parquet').loc[core.FIRST:].copy()
    a,_,op,c = levels.values(base,left,stage)
    if left==right:
        b = a
    else:
        b,_,_,c = levels.values(base,right,stage)
    for name,m,fit in [('o',left,a),('c',right,b)]:
        ts = pd.read_parquet(base/m/'time.parquet').loc[core.FIRST:]
        require(ts.index.equals(truth.index) and ts.index.equals(fit.index) and
                (ts.issue==fit.issued).all() and (ts.anchor<=ts.issue).all() and
                (ts.issue<truth.open_ts).all(),'PRICE_ORIGIN')
        if m!='pre':
            anchor = truth.end_ts if m=='close' else truth.open_ts
            require((anchor-ts.issue==pd.Timedelta(hours=24)).all(),'EXACT_24H')
        else:
            require((truth.open_ts-ts.issue==pd.Timedelta(milliseconds=1)).all(),'MORNING_ISSUE')
        if stage!='fit26':
            require((fit.mature<ts.issue).all(),'TEST_LABEL_IN_TRAINING')
        for field in ('issue','anchor','ref','age_min'):
            truth[field+'_'+name] = ts[field]
        for field in ('last_label','mature','n','offset_pb','mag_pb'):
            truth[field+'_'+name] = fit[field]
    return Panel(truth,d24_pool.ids(base),op,c).validate()


def inside(real,predicted,tolerance=.05):
    """Inclusive relative tolerance around the predicted level, valid for signed changes too."""
    half = tolerance*np.abs(predicted)
    return (real>=predicted-half)&(real<=predicted+half)


def indicators(data):
    a,b = data.opening,data.closing
    o,c = data.days.o.to_numpy()[:,None],data.days.c.to_numpy()[:,None]
    valid = np.isfinite(a)&np.isfinite(b)
    move = b-a
    delta = c-o
    ret,actual = 100.*move/a,100.*delta/o
    correct = valid & (np.sign(move)==np.sign(delta))
    op_pass = inside(o,a)
    cl_pass = inside(c,b)
    both = valid & op_pass & cl_pass
    e1,e2 = a-o,b-c
    eo,ec = 100.*abs(e1)/a,100.*abs(e2)/b
    return dict(valid=valid,direction=correct,open5=op_pass,close5=cl_pass,both5=both,
                green=correct&both,close_green=correct&cl_pass,move_green=correct&inside(delta,move),
                return_green=correct&inside(actual,ret),five_points=correct&(abs(e1)<=5)&(abs(e2)<=5),
                move=move,ret=ret,open_error=e1,close_error=e2,open_pct=eo,close_pct=ec,
                pair_pct=np.maximum(eo,ec),pair_pts=np.maximum(abs(e1),abs(e2)),
                move_error=move-delta,return_error=ret-actual)


def moments(out,prefix,x,index):
    count = np.isfinite(x).sum(0)
    require((count>1).all(),'TOO_FEW_LEVELS')
    mean = np.nanmean(x,axis=0)
    sd = np.nanstd(x,axis=0,ddof=0)
    out.update({prefix+'_min':np.nanmin(x,axis=0),prefix+'_max':np.nanmax(x,axis=0),
        prefix+'_avg':mean,prefix+'_median':np.nanmedian(x,axis=0),prefix+'_std':sd,
        prefix+'_std_sample':sd*np.sqrt(count/(count-1))})
    if prefix in ['open_pts','close_pts','pair_pct','move_pts']:
        out[prefix+'_min_date'] = index[np.nanargmin(x,axis=0)]
        out[prefix+'_max_date'] = index[np.nanargmax(x,axis=0)]


def summary(data):
    data.validate()
    z = indicators(data)
    days = data.days
    n = len(days)
    ok = z['green']
    direction,valid = z['direction'],z['valid']
    up,down = (days.c>days.o).to_numpy(),(days.c<days.o).to_numpy()
    fresh = ((days.age_min_o==0)&(days.age_min_c==0)).to_numpy()
    yes = direction[up].sum(0)
    no = direction[down].sum(0)
    out = dict(id=data.ids,n=n,issued=valid.sum(0),abstain=(~valid).sum(0),up_days=up.sum(),
          down_days=down.sum(),flat_days=n-up.sum()-down.sum(),calls_up=(z['move']>0).sum(0),
          calls_down=(z['move']<0).sum(0),up_hits=yes,down_hits=no,
          balanced_pct=50.*(yes/up.sum()+no/down.sum()) if up.any() and down.any() else np.nan,
          coverage_pct=100.*valid.mean(0),green_pct=100.*ok.mean(0),
          direction_pct=100.*direction.mean(0),levels_pct=100.*z['both5'].mean(0),
          dir_only=(direction&~z['both5']).sum(0),levels_only=(z['both5']&~direction).sum(0),
          neither=(valid&~direction&~z['both5']).sum(0),fresh_n=fresh.sum(),
          fresh_green=ok[fresh].sum(0),old_n=(~fresh).sum(),old_green=ok[~fresh].sum(0),
          move_green_pct=100.*z['move_green'].mean(0),return_green_pct=100.*z['return_green'].mean(0))
    for k in ['direction','green','open5','close5','both5','close_green','move_green',
              'return_green','five_points']:
        out[k] = z[k].sum(0)
    for tolerance in TOL:
        out['pass_'+str(tolerance).replace('.','_')] = (direction&(z['pair_pct']<=tolerance)).sum(0)
    require(np.array_equal(out['green'],out['pass_5_0']) and
            np.all(out['green']+out['levels_only']+out['dir_only']+out['neither']==out['issued']),
            'EXCLUSIVE_COUNTS')
    for prefix,v in [
        ('pair_pct',z['pair_pct']),('pair_pts',z['pair_pts']),
        ('open_pct',z['open_pct']),('close_pct',z['close_pct']),
        ('open_pts',abs(z['open_error'])),('close_pts',abs(z['close_error'])),
        ('move_pts',abs(z['move_error'])),('return_pp',abs(z['return_error'])),
        ('open_signed',z['open_error']),('close_signed',z['close_error']),
        ('move_signed',z['move_error']),('return_signed',z['return_error']),
        ('mean_pair_pct',.5*(z['open_pct']+z['close_pct']))]:
        moments(out,prefix,v,days.index)
    for key in ['open','close']:
        y = days[key[0]].to_numpy()[:,None]
        e = z[key+'_error']
        out[key+'_mape_actual'] = np.nanmean(100.*np.abs(e)/y,axis=0)
        out[key+'_rmse'] = np.sqrt(np.nanmean(e*e,axis=0))
        out[key+'_score_n'] = np.isfinite(e).sum(0)
        # Exact quote-to-like-quote comparison. Older quotes are not valid origin prices here.
        ts = days.open_ts if key=='open' else days.end_ts
        f = ((ts-days['issue_'+key[0]]==pd.Timedelta(hours=24)) &
             (days['age_min_'+key[0]]==0)).to_numpy()
        if f.any():
            r = days['ref_'+key[0]].to_numpy()[f,None]
            yhat = data.opening[f] if key=='open' else data.closing[f]
            side = np.sign(yhat-r)==np.sign(y[f]-r)
            out[key+'_24_n'] = int(f.sum())
            out[key+'_24_dir'] = side.sum(0)
            out[key+'_24_green'] = (side & inside(y[f],yhat)).sum(0)
    return pd.DataFrame(out)


def series(data,model):
    j = data.ids.index(model)
    part = Panel(data.days,[model],data.opening[:,j:j+1],data.closing[:,j:j+1])
    z = indicators(part)
    out = data.days.copy()
    out['id'] = model
    out['o_hat'] = part.opening[:,0]
    out['c_hat'] = part.closing[:,0]
    out['move_real'] = out.c-out.o
    out['ret_pct_real'] = 100.*out.move_real/out.o
    for key,value in z.items():
        out[key] = value[:,0]
    out['status'] = np.select([~out.valid,out.green,out.direction,out.both5],
                             ['ABSTAIN','OK','DIRECTION_ONLY','LEVELS_ONLY'],default='MISS')
    return out


def configuration(base,method,stage):
    methods = ('open','close') if method=='dual' else (method,)
    return dict(method=method,stage=stage,score=digest(Path(__file__)),
          receipts={k:digest(base/('levels_'+k)/stage/'issued.json') for k in methods})


def run(base,method,stage):
    source = configuration(base,method,stage)
    dest = base/'tables'/(method+'_'+stage)
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'issued.json').exists():
        validate(base,method,stage)
        return
    if (dest/'plan.json').exists():
        require(read(dest/'plan.json')['config']==source,'SCORE_PLAN')
    else:
        save(dest/'plan.json',dict(utc=now(),config=source))
    data = fetch(base,method,stage)
    result = summary(data)
    result.to_parquet(dest/'scores.parquet',index=False,compression='zstd')
    data.days.to_parquet(dest/'days.parquet')
    require(configuration(base,method,stage)==source,'SCORE_CHANGED')
    save(dest/'issued.json',dict(utc=now(),lock=digest(dest/'plan.json'),
         files={f.name:digest(f) for f in dest.glob('*.parquet')}))
    print(now(),'EVALUATED',method,stage,result.shape,flush=True)


def validate(base,method,stage):
    dest = base/'tables'/(method+'_'+stage)
    receipt = read(dest/'issued.json')
    require(read(dest/'plan.json')['config']==configuration(base,method,stage) and
            receipt['lock']==digest(dest/'plan.json') and
            all(digest(dest/k)==v for k,v in receipt['files'].items()),'TABLE_INTEGRITY')
    result = pd.read_parquet(dest/'scores.parquet')
    require(result.id.tolist()==d24_pool.ids(base),'SUMMARY_ORDER')
    return result


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base',type=Path)
    a.add_argument('method',choices=DATES)
    a.add_argument('stages',nargs='+',choices=levels.MODES)
    args = a.parse_args()
    for stage in args.stages:
        run(args.base,args.method,stage)
