"""Causal prefix checks with a complete published exchange quarter and truncated quotes."""
from pathlib import Path
import argparse
import warnings
import numpy as np
import pandas as pd
from us500.core import (schedule, require, save, read, now, digest, read_bars, ONE)
from us500.prepare import assemble
from us500.replay import compare
from us500.history import calendar_features
from scripts.fixed_data import train_sample, START, BOUNDARY, FENCE, END


def session_calendar(first,cut):
    end=pd.Timestamp(cut)+pd.offsets.QuarterEnd(0)
    return schedule(first,end)


def verify_calendar(actual):
    ix=actual.index
    cal=session_calendar(ix.min(),ix.max())
    end_of_q=cal.index.to_period('Q')
    left=pd.Series(range(len(cal)),index=cal.index).groupby(end_of_q).cumcount(ascending=False)
    np.testing.assert_array_equal(left.loc[ix],actual.cal_quarter_left)
    reference=calendar_features(cal).loc[ix]
    pd.testing.assert_frame_equal(reference,actual[reference.columns],check_dtype=False)
    return len(reference.columns)


def compare_features(expected,observed):
    require(expected.index.equals(observed.index) and expected.columns.equals(observed.columns),'FEATURE_KEYS')
    missing=(expected.isna()!=observed.isna()).sum()
    delta=(expected-observed).abs()
    fail=(delta.fillna(0)>1.e-8*(1.+expected.abs().fillna(0))).any(axis=0)
    require(not missing.any(),'MISSING_PATTERN '+','.join(missing[missing>0].index[:8]))
    require(not fail.any(),'FEATURE_DRIFT '+','.join(fail[fail].index[:8]))
    return dict(observations=len(expected),features=len(expected.columns),max_error=delta.max().max(),
                missing_disagreements=int(missing.sum()))


def prefix(raw,expected,cut):
    # The scheduled calendar may extend past the evaluation date. Price data may not.
    cal=session_calendar(expected.index[0],cut)
    day=pd.Timestamp(cut)
    edge=cal.at[day,'open']-ONE
    tape=raw.loc[raw.index<edge]
    require(tape.index.max()<edge,'M1_CUTOFF')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        d,_=assemble(tape,cal)
    require(not d.y.loc[day:,'o'].notna().any() and not d.y.loc[day:,'c'].notna().any(), 'MISSING_OPEN')
    x=d.x.loc[:day]
    return dict(cut=str(edge),calendar_end=cal.index.max(),prices_end=tape.index.max(),
                **compare_features(expected.loc[:day],x),calendar_fields=verify_calendar(x))


def train_check(root):
    d=train_sample(root)
    raw=read_bars(root/'learn/M1.parquet')
    require(raw.index.max()<FENCE,'PAST_PRICE')
    check=prefix(raw,d.x,'2024-07-03')
    check.update(script=digest(Path(__file__)),utc=now(),independent=compare(raw,d),
                 train_calendar_fields=verify_calendar(d.x))
    save(root/'train_cut.json',check)
    print(check,flush=True)


def test_checks(root):
    from us500.walk import Sample
    require((root/'predictions/receipt.json').is_file(), 'PREDICT_FIRST')
    path=root/'predictions/query.parquet'
    require(digest(path)==read(root/'predictions/receipt.json')['files']['query.parquet'],'QUERY_CHANGED')
    x=pd.concat([train_sample(root).x,pd.read_parquet(path)])
    require(x.index.equals(schedule(START,END).index),'ALL_QUERY_TIMES')
    raw=pd.concat([read_bars(root/k/'M1.parquet') for k in ('learn','blind')])
    out=[]
    for cut in ('2025-01-02','2025-07-03','2025-12-31','2026-03-09','2026-11-27'):
        result=prefix(raw,x,cut)
        out.append(result)
        print(cut,result['max_error'],result['features'],flush=True)
    save(root/'prefix_test.json',dict(utc=now(),calendar_fields=verify_calendar(x),checks=out))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('run',type=Path)
    a.add_argument('--test',action='store_true')
    args=a.parse_args()
    (test_checks if args.test else train_check)(args.run)
