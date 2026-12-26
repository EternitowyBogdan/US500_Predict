"""Foreground, forecast-only SHADOW reader. No scheduler installation and no orders.

Run with --watch to keep it open. It observes the actual UTC clock. The separate
shadow_replay module cannot supply timestamps to this process or its journal.
"""
from __future__ import annotations

import os
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_var] = '1'
import argparse
from pathlib import Path
import re
import time
import pandas as pd

from scripts import shadow_compute as compute, shadow_guard as guard
from scripts.shadow_feed import Reader
from scripts.shadow_ledger import Journal, MODELS, checksum, key, lineage, simple, stamp
from scripts.shadow_seed import ROSTER
from us500.core import ONE, read, require, save, schedule

SECOND = pd.Timedelta(seconds=1)
DAY = pd.Timedelta(days=1)


def timeline(asof, initial, last_historical, events):
    """Only allow future/new events. Previously missed windows never refit."""
    lower = max(pd.Timestamp(last_historical)+DAY, initial.tz_localize(None).normalize()-DAY)
    upper = asof.tz_localize(None).normalize()+14*DAY
    cal = schedule(lower, upper)
    items = []
    for day, row in cal.iterrows():
        for kind, (due, end) in compute.slots(row).items():
            if key(day, kind) in events:
                continue
            if due+guard.DELAY < initial:
                continue
            if kind not in MODELS and not any(key(day, k) in events for k in MODELS) and due < asof:
                continue
            items.append((due, day, kind, end))
    return sorted(items)


def clean_reason(exc):
    if isinstance(exc, ValueError) and len(exc.args) == 1 and re.fullmatch('[A-Z0-9_]{2,64}', str(exc)):
        return str(exc)
    return type(exc).__name__


def summary(events):
    times, counts = {}, dict(issued=0, blocked=0, scored=0)
    for k in ROSTER:
        times[k] = {'issued': 0, 'unavailable': 0, 'last': None}
    for record in events.values():
        event = record['data']
        if 'kind' not in event:
            continue
        if event['kind'] in MODELS:
            counts['issued' if event['state'] == 'ISSUED' else 'blocked'] += 1
            for name, pred in event['predictions'].items():
                a = times[name]
                a['issued' if pred['status'] == 'FORECAST' else 'unavailable'] += 1
                a['last'] = record['name']
        if event.get('results'):
            counts['scored'] += 1
    return dict(models=times, **counts)


def preview_allowed(day, row, kind, now, snap, events):
    if kind not in ('OPEN24', 'CLOSE24'):
        return False
    if kind == 'CLOSE24' and key(day, 'OPEN24') not in events:
        return False
    due = compute.slots(row)[kind][0]
    if not now < due or due-now > 4*DAY:
        return False
    # A scheduled XNYS date requires its actual M1. Never freeze ahead of it.
    cal = schedule(due.date()-pd.Timedelta(days=14), due.date())
    return (due.tz_convert('America/New_York').tz_localize(None).normalize() not in cal.index
            and cal.close.iloc[-1] <= snap.latest <= now
            and guard.quote_state(cal, due, snap.latest) == 'CLOSED_LAST_ONLY')


class Shadow:
    def __init__(self, base, home, feed=None, *, report=None, allow_public=False):
        self.home = Path(home)
        self.home.mkdir(exist_ok=True, parents=True)
        self.stage = self.home/'prepared'
        self.stage.mkdir(exist_ok=True)
        folder = Path(feed) if feed else self.home/'quotes'
        if not feed:
            folder.mkdir(exist_ok=True)
        require(folder.is_dir(), 'MISSING_FEED_FOLDER')
        self.reader = Reader(base, folder, self.home/'external', self.home/'feed_marks.json')
        self.journal = Journal(self.home/'shadow.sqlite')
        self.code = self.identity()
        self.start = pd.Timestamp(self.journal.register(self.reader.seed_hash, self.code)['posted'])
        self.last = self.reader.meta['last_session']
        self.report = report
        self.allow_public = allow_public
        self.refresh_at = None
        self.refresh_status = 'LOCAL_EOD'
        self.last_view = None
        self.notice = None

    @staticmethod
    def identity():
        from us500.core import digest
        return checksum([lineage(), digest(Path(__file__).with_name('AlphaFoundryBars.java'))])

    def path(self, day, kind):
        return self.stage/(str(day.date())+'_'+kind+'.json')

    def check_code(self):
        require(self.code == self.identity(), 'RUNTIME_CHANGED')

    def cached(self, day, kind, snapshot, events):
        path = self.path(day, kind)
        if not path.is_file():
            return None
        stage = read(path)
        doc = stage['forecast']
        require(pd.Timestamp(doc['due']) == compute.slots(schedule(day, day).iloc[-1])[kind][0] and
                pd.Timestamp(doc['available']) <= pd.Timestamp(stage['prepared_at']) and
                pd.Timestamp(doc['last_input']) <= pd.Timestamp(stage['prepared_at']), 'STAGE_TIME')
        require(stage['hash'] == checksum(doc) and stage['code'] == self.code and
                doc['kind'] == kind and str(day.date()) == doc['date'] and
                pd.Timestamp(stage['prepared_at']) < pd.Timestamp(doc['due']), 'STAGE_CONFLICT')
        if doc['snapshot'] != snapshot.tag:
            return None
        if kind == 'CLOSE24' and doc.get('open_commitment'):
            require(doc['open_commitment'] == checksum(compute.from_journal(events, day, 'OPEN24')),
                    'OPEN_CHANGED')
        return stage

    def prepare(self, day, kind, snap, events):
        path = self.path(day, kind)
        if path.exists():
            return self.cached(day, kind, snap, events)
        self.check_code()
        doc = compute.prices(day, kind, snap, events, self.last)
        at = stamp()
        if at >= pd.Timestamp(doc['due']) or doc['state'] != 'ISSUED':
            return None
        value = simple(dict(forecast=doc, hash=checksum(doc), code=self.code, prepared_at=at))
        save(path, value)
        return value

    def record(self, day, kind, event):
        self.check_code()
        name = key(day, kind)
        posted = self.journal.append(name, event)
        self.journal.export(self.home/'events.jsonl')
        print(posted['posted'], name, event['state'], posted['hash'][:12], flush=True)

    def publish(self, day, row, kind, snap, events):
        """One atomic journal row per model group, or an explicit missed deadline."""
        due = compute.slots(row)[kind][0]
        if stamp() > due+guard.DELAY:
            return self.record(day, kind, compute.blocked(day, row, kind, 'MISSED_DEADLINE'))
        stage = self.cached(day, kind, snap, events)
        if stage:
            doc = dict(stage['forecast'], prepared_at=stage['prepared_at'], commitment=stage['hash'])
        elif kind == 'I60':
            doc = compute.intraday(day, snap, events)
        else:
            doc = compute.prices(day, kind, snap, events, self.last)
        ready = stamp()
        timing = guard.clock_gate(due, ready, snap.latest, snap.available)
        if timing not in ('ON_TIME', 'WITHIN_GRACE'):
            doc = compute.blocked(day, row, kind, timing, snap)
        else:
            doc.update(timing=timing, arrival_late=bool(snap.available > due), calculated_at=ready.isoformat())
        self.record(day, kind, doc)

    def update_eod(self, now):
        if not self.allow_public or (self.refresh_at is not None and now < self.refresh_at):
            return
        from scripts.shadow_public import refresh
        # The public archive is refreshed pre-session only. It never fetches account data.
        et = now.tz_convert('America/New_York')
        if et.weekday() < 5 and 6 <= et.hour < 9:
            self.refresh_at = now+pd.Timedelta(hours=1)
            try:
                self.refresh_status = refresh(self.reader.base, self.reader.eod)
            except Exception as exc:
                self.refresh_status = 'EOD_BLOCKED_'+clean_reason(exc)

    def plan(self, at, events):
        return timeline(at, self.start, self.last, events)

    def dispatch(self, events, at, plans):
        for due, day, kind, _ in plans:
            if at < due:
                break
            row = compute.calendar_for(day).iloc[-1]
            if kind in MODELS:
                if at > due+guard.DELAY:
                    self.record(day, kind, compute.blocked(day, row, kind, 'MISSED_DEADLINE'))
                    return True
                snap = self.reader.snapshot(due, at)
                quality = guard.quote_state(compute.calendar_for(day), due, snap.latest)
                if (quality not in guard.ACCEPTABLE or
                        (kind == 'I60' and snap.latest != due)) and at < due+guard.DELAY-SECOND:
                    continue
                self.publish(day, row, kind, snap, events)
                return True
            pred = [compute.from_journal(events, day, k) for k in MODELS]
            active = any(item and item['state'] == 'ISSUED' for item in pred)
            if not active:
                doc = compute.skeleton(day, row, kind)
                self.record(day, kind, simple(dict(doc, state='NO_ELIGIBLE_FORECAST', results={})))
                return True
            snap = self.reader.snapshot(due, at)
            doc = compute.result(day, kind, snap, events)
            if doc is None and at-due > 2*DAY:
                doc = simple(dict(compute.skeleton(day, row, kind), state='UNAVAILABLE', results={}))
            if doc is not None:
                self.record(day, kind, doc)
                return True
        return False


    def tick(self):
        at = stamp()
        self.update_eod(at)
        at = stamp()
        events = self.journal.read()
        plans = self.plan(at, events)
        if self.dispatch(events, at, plans):
            return 0.
        snap = self.reader.snapshot(at, at)
        next_slots = []
        active = False
        for due, day, kind, end in plans:
            if len(next_slots) == 10:
                break
            state = 'WAITING' if due > at else 'WAITING_FOR_DATA'
            marker = None
            if (not active and due > at and kind in MODELS and due-at <= 4*DAY and
                    (not next_slots or all(z['kind'] not in MODELS for z in next_slots))):
                row = compute.calendar_for(day).iloc[-1]
                if preview_allowed(day, row, kind, at, snap, events):
                    record = self.prepare(day, kind, snap, events)
                    if record:
                        state = 'PREPARED'
                        marker = record['hash']
                active = True
            next_slots.append(dict(day=str(day.date()), kind=kind, due=due, end=end,
                                   state=state, commitment=marker))
        current = stamp()
        if any(at < k[0] <= current for k in plans):
            return 0.
        today = at.tz_convert('America/New_York').tz_localize(None).normalize()
        sessions = schedule(today-7*DAY, today+7*DAY)
        is_open = bool(((sessions.open <= at) & (sessions.close > at)).any())
        current_age = max(0., (at-snap.latest)/ONE)
        quality = 'CLOSED' if not is_open else ('RECENT_M1' if current_age < 2 else 'STALE_QUOTE')
        status = dict(mode='SHADOW', run='RUNNING', asof=current, start=self.start,
             instrument='USA500IDXUSD', market='OPEN' if is_open else 'CLOSED',
             last_input=snap.latest, source=snap.source, added=snap.rows_added,
             age_minutes=int(current_age), quality=quality, last_mid=compute.anchor_mid(snap),
             eod_status=self.refresh_status, eod_day=str(snap.ext.index[-1].date()),
             eod_vix=snap.ext.VIX.iloc[-1], cboe_asof=str(snap.ext.asof_cboe.iloc[-1].date()),
             code=self.code, seed=self.reader.seed_hash, next=next_slots, history=summary(events),
             decision=guard.DECISION, orders=0, risk_pln=0)
        self.snapshot(status, events)
        future = [(due-current).total_seconds() for due, _, _, _ in plans if due > current]
        due_now = any(0 <= (current-due).total_seconds() < 95 for due, _, _, _ in plans)
        timeout = min([.4 if due_now else (5. if is_open else 60.), *future])
        return max(0., timeout-(stamp()-current).total_seconds())

    def fail_closed(self, fault):
        path = self.home/'state.json'
        try:
            last = read(path) if path.is_file() else {}
        except (ValueError, OSError):
            last = {}
        last.update(mode='SHADOW', run='BLOCKED', quality='UNAVAILABLE', asof=stamp(), fault=fault,
                    decision=guard.DECISION, orders=0, risk_pln=0)
        save(path, last, replace=True)
        if fault != self.notice:
            print(stamp(), 'BLOCKED', fault, flush=True)
            self.notice = fault
            if self.report is not None:
                from scripts.shadow_dashboard import blocked_view
                blocked_view(self.home/'SHADOW.html', fault)
            self.last_view = None

    def snapshot(self, status, events):
        doc = simple(status)
        change = checksum([doc.get(k) for k in ('run', 'market', 'last_input', 'next', 'history',
                                               'fault', 'eod_status')])
        save(self.home/'state.json', doc, replace=True)
        if change != self.notice:
            self.notice = change
            print(doc['asof'], doc['run'], doc.get('market', '-'), doc.get('fault', doc.get('quality')),
                  doc.get('last_input', '-'), doc.get('history', {}).get('issued', 0), flush=True)
        if self.report is not None and (self.last_view != change or not (self.home/'SHADOW.html').exists()):
            from scripts.shadow_dashboard import render
            render(self.report, self.home/'SHADOW.html', doc, events)
            self.last_view = change

    def serve(self, watch):
        from contextlib import closing
        import sqlite3
        with closing(sqlite3.connect(self.home/'worker.lock', timeout=0)) as lease:
            lease.execute('BEGIN EXCLUSIVE')
            print('SHADOW • USA500IDXUSD • NO_TRADE •', ', '.join(ROSTER), flush=True)
            self.journal.export(self.home/'events.jsonl')
            try:
                while True:
                    try:
                        wait = self.tick()
                    except Exception as exc:
                        fault = clean_reason(exc)
                        self.fail_closed(fault)
                        if not watch:
                            raise SystemExit(2) from None
                        wait = 5.
                    if wait == 0.:
                        continue
                    if not watch:
                        return
                    time.sleep(wait)
            except KeyboardInterrupt:
                print(stamp(), 'STOPPED', flush=True)
            finally:
                state = self.home/'state.json'
                if state.exists():
                    d = read(state)
                    if d.get('run') == 'RUNNING':
                        d.update(run='STOPPED' if watch else 'SNAPSHOT', asof=stamp())
                        self.snapshot(d, self.journal.read())


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('seed', type=Path)
    a.add_argument('home', type=Path)
    a.add_argument('--feed', type=Path, help='Local JForex files directory containing paired M1 only.')
    a.add_argument('--trial', type=Path, help='Include the validated historical report in the local dashboard.')
    a.add_argument('--watch', action='store_true', help='Remain in the foreground. Ctrl+C ends the reader.')
    a.add_argument('--public-eod', action='store_true', help='Enable allowlisted external EOD refresh pre-session.')
    args = a.parse_args()
    try:
        worker = Shadow(args.seed, args.home, args.feed, report=args.trial, allow_public=args.public_eod)
        worker.serve(args.watch)
    except Exception as exc:
        print('BLOCKED', clean_reason(exc), flush=True)
        raise SystemExit(2) from None


if __name__ == '__main__':
    main()
