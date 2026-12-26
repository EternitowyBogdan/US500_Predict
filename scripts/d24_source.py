"""Assemble the owner-supplied BID/ASK history and the audited December extension offline."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.vol_sources import START, split_quotes, load_tape
from scripts.vol_extension import (LAST, additional_tape, verify_feed, read_external, list_quotes)
from us500.core import ONE, digest, now, read, require, save, schedule
from us500.history import example_labels
from us500.lock import verify_files


def minute_history(inputs: Path, folder: Path):
    meta = read(folder/'source.json')
    verify_files(folder, meta['parts'])
    verify_files(inputs, meta['sources'])
    earlier = load_tape(folder/'tape', True)
    new = additional_tape(inputs/'later'/'duka', meta['days'])
    require(earlier.index.max() < new.index.min(), 'FEED_OVERLAP')
    return pd.concat([earlier, new])


def names(inputs):
    return {f.relative_to(inputs).as_posix(): digest(f)
            for root in ('quotes', 'rv', 'later') for f in sorted((inputs/root).rglob('*')) if f.is_file()}


def load(inputs, folder):
    folder.mkdir(exist_ok=False, parents=True)
    save(folder/'request.json', dict(utc=now(), sources=names(inputs), calendar='XNYS', end=str(LAST.date())))
    split_quotes(inputs, folder/'tape')
    earlier = load_tape(folder/'tape', True)
    duka = inputs/'later'/'duka'
    overlap = verify_feed(duka, earlier)
    days = list_quotes(duka)
    require(all(x['available'] for x in days), 'NEED_ALL_DECEMBER_QUOTES')
    new = additional_tape(duka, days)
    require(earlier.index.max() < new.index.min(), 'FEED_OVERLAP')
    calendar = schedule(START, LAST)
    require(calendar.index.equals(read_external(inputs).index), 'SOURCE_CALENDAR')
    tape = pd.concat([earlier, new])
    labels = example_labels(tape, calendar)
    labels = labels[['o','c','ao','bo','ac','bc','open_ts','end_ts','ord','y','bps','eligible']]
    require(tape.index.is_monotonic_increasing and tape.index.is_unique, 'M1_CLOCK')
    require((labels.open_ts < labels.end_ts).all(), 'SESSION_HOURS')
    require(labels.loc['2026'].eligible.all(), 'INCOMPLETE_TARGETS')
    labels.to_parquet(folder/'truth.parquet')
    calendar.to_parquet(folder/'calendar.parquet')
    parts = {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    require(names(inputs) == read(folder/'request.json')['sources'], 'SOURCE_CHANGED')
    save(folder/'source.json', dict(utc=now(), days=days, matched=overlap, sources=names(inputs),
          parts=parts, original=len(earlier), extra=len(new), records=len(tape),
          n_2026=int(labels.loc['2026'].eligible.sum()), first=tape.index.min(), last=tape.index.max()))
    print('M1 PAIRS', len(tape), len(calendar), len(labels.loc['2026']), flush=True)


def clock(calendar, method='close'):
    if method == 'pre':
        return calendar.open - pd.Timedelta(milliseconds=1)
    require(method in ('close','open'), 'UNKNOWN_CLOCK')
    return calendar[method] - pd.Timedelta(hours=24)


def anchors(tape, calendar, method='close'):
    """Last actually observed close, never a quote created in an exchange closure."""
    issue = clock(calendar, method)
    require((issue < calendar.open).all() and issue.is_monotonic_increasing, 'ISSUE_BEFORE_OPEN')
    cutoff = issue.dt.floor('min')
    ends = tape.index+ONE
    loc = ends.searchsorted(cutoff, side='right')-1
    # Snap a 5-minute history to a real endpoint at or before issuance.
    grid = np.flatnonzero((ends.minute % 5) == 0)
    pos = ends.take(grid).searchsorted(cutoff, side='right')-1
    require(len(grid) > 0, 'NO_M5')
    ix = calendar.index
    last = pd.Series(ends.take(loc.clip(min=0)), index=ix).where(loc>=0)
    m5 = pd.Series(ends.take(grid[pos.clip(min=0)]), index=ix).where(pos>=0)
    note = tape[['b_close','a_close']].mean(axis=1).to_numpy()[loc.clip(min=0)]
    ref = pd.Series(note,index=ix).where(loc>=0)
    age = (cutoff-last) / ONE
    history = calendar.close.searchsorted(cutoff, side='right')
    previous = pd.Series(pd.DatetimeIndex(calendar.close).take((history-1).clip(min=0)),index=ix).where(history>0)
    require(((last <= cutoff) | last.isna()).all() and
            ((m5 <= last) | m5.isna()).all() and
            ((previous <= cutoff) | previous.isna()).all(), 'FUTURE_ANCHOR')
    require((history<=np.arange(len(ix))).all(), 'FUTURE_SESSION')
    return pd.DataFrame(dict(issue=issue, anchor=last, m5=m5, ref=ref, age_min=age,
                             finished=history, history_end=previous), index=ix)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    load(args.inputs, args.folder)
