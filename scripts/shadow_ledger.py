"""Local append-only SHADOW event journal. SQLite transaction covers one entire slot.

A checksum chain detects an accidental state change. It is not a trusted clock,
a digital signature or protection against a party rewriting the whole journal.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from scripts import shadow_seed as seed, shadow_guard as guard
from us500.core import digest, now, require

DEFAULT_SCOPE = 'SHADOW'
ROOT_HASH = '0'*64
KINDS = ('OPEN24', 'CLOSE24', 'I60', 'HOUR_RESULT', 'DAY_RESULT')
MODELS = {
    'OPEN24': (*seed.PRICES, 'F6'),
    'CLOSE24': (*seed.PRICES, 'F6'),
    'I60': (*seed.RISKS, 'F6'),
}


def simple(x):
    if isinstance(x, dict):
        return {str(k): simple(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [simple(v) for v in x]
    if x is None or x is pd.NaT or x is pd.NA:
        return None
    if isinstance(x, (pd.Timestamp,)):
        return x.isoformat()
    if isinstance(x, np.generic):
        return simple(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def encode(data):
    return json.dumps(simple(data), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def checksum(data):
    return hashlib.sha256(encode(data).encode('utf-8')).hexdigest()


def key(day, kind):
    require(kind in KINDS, 'UNKNOWN_EVENT')
    return str(pd.Timestamp(day).date())+'/'+kind


def stamp():
    return pd.Timestamp(now())


def lineage():
    from scripts.shadow_trial import source
    files = source()
    for item in Path(__file__).parent.glob('shadow*.py'):
        if item.name != 'shadow_dashboard.py':
            files['scripts/'+item.name] = digest(item)
    return checksum(files)


class Journal:
    def __init__(self, path, scope=DEFAULT_SCOPE):
        require(scope in (DEFAULT_SCOPE, 'REPLAY', 'TEST'), 'SHADOW_ONLY')
        self.path = Path(path)
        self.scope = scope
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    serial INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    posted TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    previous TEXT NOT NULL,
                    checksum TEXT NOT NULL UNIQUE
                );
                CREATE TRIGGER IF NOT EXISTS fixed_event BEFORE UPDATE ON events
                BEGIN SELECT RAISE(ABORT,'IMMUTABLE'); END;
                CREATE TRIGGER IF NOT EXISTS keep_event BEFORE DELETE ON events
                BEGIN SELECT RAISE(ABORT,'IMMUTABLE'); END;
            """)
        self.read()

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute('pragma trusted_schema=off')
        db.execute('pragma synchronous=FULL')
        return db

    def checked(self, db):
        chain, previous_time = ROOT_HASH, None
        log = {}
        for serial, name, posted, data, prev, value in db.execute(
                'SELECT serial,name,posted,payload,previous,checksum FROM events ORDER BY serial'):
            item = json.loads(data)
            require(item.get('scope') == self.scope and serial == len(log)+1 and prev == chain and
                    value == checksum([serial, name, posted, item, prev]), 'JOURNAL_INTEGRITY')
            at = pd.Timestamp(posted)
            require(at.tz is not None and (previous_time is None or at >= previous_time), 'TIME_REVERSED')
            log[name] = dict(seq=serial, name=name, posted=posted, data=item, previous=prev, hash=value)
            chain, previous_time = value, at
        return log

    def read(self):
        with closing(self.connect()) as db:
            return self.checked(db)

    def append(self, name, payload, *, at=None):
        require(self.scope != DEFAULT_SCOPE or at is None, 'WALL_CLOCK_ONLY')
        data = simple(dict(payload, scope=self.scope))
        require(data.get('orders') == 0 and data.get('decision') == guard.DECISION,
                'NO_EXECUTION_PATH')
        with closing(self.connect()) as db, db:
            db.execute('begin immediate')
            log = self.checked(db)
            if name in log:
                require(log[name]['data'] == data, 'CONFLICTING_EVENT')
                return log[name]
            previous = next(reversed(log.values())) if log else None
            clock = stamp() if at is None else pd.Timestamp(at)
            require(clock.tz is not None and
                    (not previous or clock >= pd.Timestamp(previous['posted'])), 'WALL_CLOCK_REGRESSION')
            if name == 'INIT':
                require(not previous, 'INITIALIZATION_ORDER')
            else:
                require(previous is not None and name == key(data['date'], data['kind']), 'INVALID_KEY')
                if data['kind'] in MODELS:
                    require(set(data['predictions']) == set(MODELS[data['kind']]), 'PARTIAL_SLOT')
                    require(clock >= pd.Timestamp(data['due']), 'EARLY_ISSUE')
                    if data['state'] == 'ISSUED':
                        lag = clock-pd.Timestamp(data['due'])
                        require(lag <= guard.DELAY, 'MISSED_DEADLINE')
                        require(pd.Timestamp(data['last_input']) <= pd.Timestamp(data['due']) and
                                pd.Timestamp(data['available']) <= clock, 'INADMISSIBLE_INPUT')
                else:
                    require(pd.Timestamp(data['due']) <= clock, 'EARLY_RESULT')
            seq, prev = len(log)+1, previous['hash'] if previous else ROOT_HASH
            posted = clock.isoformat()
            check = checksum([seq, name, posted, data, prev])
            db.execute('insert into events values(?,?,?,?,?,?)', (seq, name, posted, encode(data), prev, check))
            return dict(seq=seq, name=name, posted=posted, data=data, previous=prev, hash=check)

    def register(self, seed_hash, recipe, *, at=None):
        return self.append('INIT', dict(seed=seed_hash, code=recipe, roster=list(seed.ROSTER),
            instrument='USA500IDXUSD', calendar='XNYS', mode=self.scope,
            orders=0, decision=guard.DECISION), at=at)

    def export(self, path):
        out = Path(path)
        tmp = out.with_suffix(out.suffix+'.tmp')
        with tmp.open('w', encoding='utf-8', newline='\n') as f:
            for record in self.read().values():
                f.write(encode(record)+'\n')
        tmp.replace(out)
