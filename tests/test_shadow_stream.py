"""Synthetic fixtures only. No account data, provider calls or external files."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest

from scripts import shadow_compute as compute, shadow_feed as feed, shadow_guard as guard
from scripts import shadow_ledger as ledger, shadow_live as live
from scripts.shadow_seed import PRICES
from scripts.shadow_six import prefix
from us500.core import ONE, read, schedule

MON = pd.Timestamp('2026-12-28')
TS = pd.Timestamp('2026-12-28 14:30:00Z')
DAY = pd.Timedelta(days=1)


def record(at=TS, delay=1, shift=0.):
    prices = np.array([100, 103, 99, 102, 3, 100.2, 103.2, 99.2, 102.2, 4], float)
    values = [int(at.timestamp()*1000), int((at+ONE).timestamp()*1000)+delay,
              *(prices+shift)]
    return ','.join(map(str, values))


def body(*rows):
    return (','.join(feed.HEADER)+'\n'+'\n'.join(rows)+'\n').encode()


def bars():
    return feed.decode(body(record(), record(TS+ONE)), TS.normalize())


def mock_reader(tmp_path):
    r = object.__new__(feed.Reader)
    r.directory = tmp_path
    r.original = bars().iloc[:1][list(feed.COLUMNS)]
    r.seen, r.cached_files = {}, {}
    r.checkpoint = tmp_path/'receipts.json'
    r.marks = read(r.checkpoint) if r.checkpoint.exists() else {}
    return r


def test_partial_line_not_a_quote():
    raw = body(record())+b'123,456,1'
    assert len(feed.decode(raw, TS.normalize())) == 1
    assert feed.decode(body(record()).splitlines(keepends=True)[0], TS.normalize()) is None


def test_duplicate_idempotence_and_conflict():
    got = feed.decode(body(record(), record(delay=5)), TS.normalize())
    assert len(got) == 1
    assert got.received.iloc[0] == TS+ONE+pd.Timedelta(milliseconds=1)
    with pytest.raises(ValueError, match='M1_CONFLICT'):
        feed.decode(body(record(), record(shift=.01)), TS.normalize())


@pytest.mark.parametrize('bad', [
    record(delay=-1), record(TS+DAY), record(TS+pd.Timedelta(seconds=1)),
    record().replace(',100.2,', ',99.9,'), record().replace(',103.0,', ',100.5,'),
    record().replace(',99.0,', ',nan,'), record().replace(',3.0,', ',0.0,'),
    record().replace(',102.2,', ',inf,'), record()+',123',
])
def test_bad_minutes(bad):
    with pytest.raises(ValueError):
        feed.decode(body(bad), TS.normalize())


def test_strict_header_without_arbitrary_csv(tmp_path):
    (tmp_path/'other.csv').write_text('invalid data')
    assert feed.read_day(tmp_path, TS.normalize()) is None
    with pytest.raises(ValueError):
        feed.decode(body(record()).replace(b'utc_ms', b'other'), TS.normalize())


def test_feed_changes_rejected_across_restart(tmp_path):
    path = tmp_path/'AF_USA500IDXUSD_2026-12-28.csv'
    path.write_bytes(body(record()))
    r = mock_reader(tmp_path)
    assert len(r.fresh(TS+3*ONE)) == 1
    path.write_bytes(body(record(), record(TS+ONE)))
    assert len(r.fresh(TS+3*ONE)) == 2
    assert len(r.fresh(TS+3*ONE)) == 2
    other = mock_reader(tmp_path)
    assert len(other.fresh(TS+3*ONE)) == 2
    path.write_bytes(body(record(), record(TS+ONE, shift=.01)))
    with pytest.raises(ValueError, match='REVISED_FEED'):
        mock_reader(tmp_path).fresh(TS+3*ONE)
    path.rename(tmp_path/'moved.csv')
    with pytest.raises(ValueError, match='REMOVED_FEED'):
        mock_reader(tmp_path).fresh(TS+3*ONE)


def test_late_receipt_excluded(tmp_path):
    path = tmp_path/'AF_USA500IDXUSD_2026-12-28.csv'
    path.write_bytes(body(record(delay=990)))
    worker = mock_reader(tmp_path)
    assert worker.fresh(TS+ONE).empty
    assert len(worker.fresh(TS+ONE+pd.Timedelta(seconds=1))) == 1


def test_m1_cutoff_and_overlap():
    tape = bars()[list(feed.COLUMNS)]
    assert len(prefix(tape, TS+ONE)) == 1
    assert len(prefix(tape, TS+ONE+pd.Timedelta(seconds=59))) == 1
    with pytest.raises(ValueError):
        prefix(tape, TS)
    first = tape.iloc[:1]
    pd.testing.assert_frame_equal(feed.merge(first, tape), tape)
    with pytest.raises(ValueError, match='SEED_CONFLICT'):
        feed.merge(first, tape+.01)
    with pytest.raises(ValueError, match='NO_HISTORICAL_INSERT'):
        feed.merge(tape.iloc[1:], tape)


def make_event():
    row = schedule(MON, MON).iloc[0]
    event = compute.skeleton(MON, row, 'OPEN24')
    event.update(last_input=TS-DAY, available=TS-DAY)
    return compute.wrap(event, {name: dict(status='FORECAST', value=10.)
                               for name in ledger.MODELS['OPEN24']}, 'OBSERVED')


def test_journal_is_atomic_and_scope_separated(tmp_path):
    file = tmp_path/'data.sqlite'
    name = ledger.key(MON, 'OPEN24')
    j = ledger.Journal(file, 'TEST')
    j.register('s', 'v', at=TS-2*DAY)
    event = make_event()
    with pytest.raises(ValueError, match='EARLY_ISSUE'):
        j.append(name, event, at=TS-DAY-ONE)
    with pytest.raises(ValueError, match='MISSED_DEADLINE'):
        j.append(name, event, at=TS-DAY+2*ONE)
    with pytest.raises(ValueError, match='INADMISSIBLE_INPUT'):
        j.append(name, dict(event, last_input=TS), at=TS-DAY)
    with pytest.raises(ValueError, match='PARTIAL_SLOT'):
        j.append(name, dict(event, predictions={}), at=TS-DAY)
    with pytest.raises(ValueError, match='NO_EXECUTION_PATH'):
        j.append(name, dict(event, orders=1), at=TS-DAY)
    assert len(j.read()) == 1
    first = j.append(name, event, at=TS-DAY+ONE)
    other = ledger.Journal(file, 'TEST')
    assert first == other.append(name, event, at=TS)
    assert len(other.read()) == 2
    with pytest.raises(ValueError, match='CONFLICTING_EVENT'):
        other.append(name, dict(event, quality='CHANGED'), at=TS)
    with pytest.raises(ValueError):
        ledger.Journal(file)
    with pytest.raises(ValueError):
        ledger.Journal(file, 'REPLAY')
    j.export(tmp_path/'events.jsonl')
    items = [json.loads(k) for k in (tmp_path/'events.jsonl').read_text().splitlines()]
    assert items[-1]['previous'] == items[0]['hash']


def test_journal_verification(tmp_path):
    f = tmp_path/'events.sqlite'
    journal = ledger.Journal(f)
    with pytest.raises(ValueError, match='WALL_CLOCK_ONLY'):
        journal.register('s', 'v', at=TS)
    journal.register('s', 'v')
    with closing(sqlite3.connect(f)) as db:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE events SET name='x'")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute('DELETE FROM events')
        db.execute('drop trigger fixed_event')
        db.execute("UPDATE events SET name='mutated'")
        db.commit()
    with pytest.raises(ValueError, match='JOURNAL_INTEGRITY'):
        journal.read()


@pytest.mark.parametrize('day,opening,close', [
    ('2026-03-06', '14:30', '21:00'), ('2026-03-09', '13:30', '20:00'),
    ('2026-11-02', '14:30', '21:00'), ('2026-11-27', '14:30', '18:00'),
    ('2026-12-24', '14:30', '18:00'), ('2026-12-28', '14:30', '21:00')])
def test_clock(day, opening, close):
    x = compute.slots(schedule(day, day).iloc[0])
    assert x['OPEN24'] == (pd.Timestamp(day+' '+opening+'Z')-DAY, pd.Timestamp(day+' '+opening+'Z'))
    assert x['CLOSE24'] == (pd.Timestamp(day+' '+close+'Z')-DAY, pd.Timestamp(day+' '+close+'Z'))
    assert x['I60'][0] == x['OPEN24'][1]+60*ONE
    assert x['I60'][1]-x['I60'][0] == 60*ONE


def test_weekend_state_and_timing():
    cal = schedule('2026-12-20', MON)
    assert pd.Timestamp('2026-12-25') not in cal.index
    assert guard.quote_state(cal, TS-DAY, pd.Timestamp('2026-12-24 18:14Z')) == 'CLOSED_LAST_ONLY'
    assert guard.quote_state(cal, TS-DAY, pd.Timestamp('2026-12-24 17:59Z')) == 'STALE_QUOTE'
    assert guard.quote_state(cal, TS, TS-ONE) == 'STALE_QUOTE'
    assert guard.quote_state(cal, TS, TS+ONE) == 'FUTURE_BAR'
    assert guard.quote_state(cal, TS, TS) == 'OBSERVED'
    assert guard.quote_state(cal, TS, pd.NaT) == 'NO_QUOTE'
    assert guard.clock_gate(TS, TS+ONE, TS, TS) == 'WITHIN_GRACE'
    assert guard.clock_gate(TS, TS+2*ONE, TS, TS) == 'MISSED_DEADLINE'
    assert guard.clock_gate(TS, TS-ONE, TS, TS) == 'NOT_DUE'
    assert guard.clock_gate(TS, TS, TS, TS+ONE) == 'FUTURE_DATA'
    assert guard.clock_gate(TS, TS, TS, TS) == 'ON_TIME'
    assert guard.clock_gate(TS, TS, pd.NaT, TS) == 'TIME_UNAVAILABLE'


def test_never_emit_prior_sessions_on_late_start():
    start = TS+5*ONE
    todo = live.timeline(start, start, '2026-12-24', {})
    assert all(t[0] >= start for t in todo)
    assert (TS+60*ONE, MON, 'I60', TS+120*ONE) in todo
    assert live.timeline(TS-2*DAY, TS-2*DAY, '2026-12-24', {})[0][0] == TS-DAY


def test_no_trade_contract_and_reference_values():
    assert all(guard.decision(x)['orders'] == 0 for x in (True, False))
    assert guard.decision(True)['decision'] == guard.decision(False)['decision'] == 'NO_TRADE'
    assert ledger.MODELS['OPEN24'] == (*PRICES, 'F6')
    with pytest.raises(ValueError):
        ledger.Journal(Path('invalid'), 'LIVE')
