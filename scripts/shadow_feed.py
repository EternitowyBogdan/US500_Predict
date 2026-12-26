"""Read only explicitly named, paired M1 files. No login, network or order API."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import shadow_seed as seed
from scripts.shadow_ledger import checksum
from scripts.shadow_six import prefix
from scripts.vol_extension import bi5
from us500.core import ONE, digest, read, require, save
from us500.ingest import check_quotes

COLUMNS = tuple(f'{s}_{k}' for s in ('b', 'a') for k in ('open', 'high', 'low', 'close', 'volume'))
HEADER = ('utc_ms', 'received_ms', *COLUMNS)
STAMP = 'received'
LIMIT = 2*1024*1024


def validate(df, day):
    require(0 < len(df) <= 1440 and tuple(df.columns) == COLUMNS and
            df.index.is_unique and df.index.is_monotonic_increasing and
            str(df.index.tz) == 'UTC' and (df.index.normalize() == day).all() and
            (df.index == df.index.floor('min')).all(), 'INVALID_M1_TIME')
    require(np.isfinite(df.to_numpy()).all() and (df[['a_volume', 'b_volume']] > 0).all().all(),
            'EMPTY_OR_INVALID_M1')
    good, _, bad = check_quotes(df, stop=day+pd.Timedelta(days=1))
    require(len(good) == len(df) and bad.empty, 'BAD_BID_ASK')
    return good


def decode(raw, day):
    """JForex onBar callback. A trailing unfinished record is never consumed."""
    require(isinstance(raw, bytes) and 0 < len(raw) <= LIMIT, 'M1_FILE_SIZE')
    if not raw.endswith(b'\n'):
        raw = raw[:raw.rfind(b'\n')+1]
    require(raw.partition(b'\n')[0].rstrip(b'\r') == ','.join(HEADER).encode('ascii'),
            'BAD_FEED_HEADER')
    if raw.count(b'\n') == 1:
        return None
    require(all(line.count(b',') == len(HEADER)-1 for line in raw.splitlines()), 'BAD_M1_WIDTH')
    try:
        table = pd.read_csv(BytesIO(raw), encoding='ascii', dtype={k: 'float64' for k in COLUMNS},
                            float_precision='round_trip')
        require(list(table) == list(HEADER) and table.utc_ms.dtype == 'int64' and
                table.received_ms.dtype == 'int64', 'BAD_MILLISECONDS')
        ts = pd.DatetimeIndex(pd.to_datetime(table.pop('utc_ms'), unit='ms', utc=True), name='ts').as_unit('ns')
        received = pd.to_datetime(table.pop('received_ms'), unit='ms', utc=True)
        require((pd.DatetimeIndex(received) >= ts+ONE).all(), 'INCOMPLETE_BAR')
    except (ValueError, KeyError, TypeError, UnicodeError, OverflowError) as e:
        raise ValueError('INVALID_QUOTE_RECORD') from e
    table.index = ts
    table[STAMP] = received.to_numpy()
    if not ts.is_unique:
        # Same value delivered twice is idempotent. Never revise an earlier price.
        dup = table.reset_index().drop_duplicates(subset=['ts', *COLUMNS])
        require(dup.ts.is_unique, 'M1_CONFLICT')
        table = table[~table.index.duplicated(keep='first')]
    validate(table[list(COLUMNS)], day)
    return table


def read_day(directory, day):
    name = 'AF_USA500IDXUSD_'+str(day.date())+'.csv'
    path = directory/name
    if not path.exists():
        return None
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= LIMIT, 'UNSAFE_M1_PATH')
    with path.open('rb') as f:
        return decode(f.read(LIMIT+1), day)


def bi5_pair(directory, day):
    """Optional historical repair. Never use a partial pair or pass it off as live."""
    panels = []
    for side in ('BID', 'ASK'):
        path = directory/(str(day.date())+'-'+side+'.bi5')
        require(path.is_file() and not path.is_symlink(), 'BI5_PAIR_MISSING')
        panels.append(bi5(path, day.tz_localize(None), side[0].lower()))
    require(panels[0].index.equals(panels[1].index), 'BI5_MISALIGNED')
    return validate(pd.concat(panels, axis=1)[list(COLUMNS)], day)


def merge(old, tail):
    if tail.empty:
        return old
    require(tail.index.is_unique and tail.index.is_monotonic_increasing and
            tuple(tail.columns) == tuple(old.columns) == COLUMNS, 'FEED_CONTRACT')
    overlap = tail.loc[tail.index <= old.index[-1]]
    if len(overlap):
        require(overlap.index.isin(old.index).all(), 'NO_HISTORICAL_INSERT')
        # Volumes of the original compressed source have float32 precision.
        for k in COLUMNS:
            diff = (overlap[k]-old.loc[overlap.index, k]).abs()
            require((diff <= (1.e-6 if k.endswith('volume') else 1.e-9)).all(), 'SEED_CONFLICT')
    new = tail.loc[tail.index > old.index[-1]]
    return pd.concat([old, new], axis=0) if len(new) else old


def signature(tail):
    if not len(tail):
        return None
    h = hashlib.sha256()
    h.update(tail.index.as_unit('ns').asi8.astype('<i8').tobytes())
    h.update(tail[list(COLUMNS)].to_numpy(dtype='<f8').tobytes())
    h.update(tail[STAMP].array.asi8.astype('<i8').tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Snapshot:
    tape: pd.DataFrame
    ext: pd.DataFrame
    specs: dict
    tag: str
    available: pd.Timestamp
    rows_added: int
    source: str

    @property
    def latest(self):
        return self.tape.index[-1]+ONE


class Reader:
    def __init__(self, base, directory, eod, checkpoint=None):
        self.base = Path(base)
        self.directory = Path(directory)
        self.eod = Path(eod)
        self.seed_hash = digest(self.base/'seed.json')
        self.original, self.ext, self.specs = seed.tables(self.base)
        self.meta = seed.manifest(self.base)
        self.seen = {}
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.marks = read(self.checkpoint) if self.checkpoint and self.checkpoint.exists() else {}
        self.cached_files = {}

    def fresh(self, recorded):
        out = []
        first = self.original.index[-1].normalize()
        current = {}
        changed = False
        loaded = {}
        for day in pd.date_range(first, recorded.normalize(), freq='D'):
            name = str(day.date())
            path = self.directory/('AF_USA500IDXUSD_'+name+'.csv')
            if not path.exists():
                require(day not in self.seen and name not in self.marks, 'REMOVED_FEED')
                continue
            stat = path.stat()
            version = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            require(not path.is_symlink() and path.is_file(), 'UNSAFE_M1_PATH')
            if day in self.seen and self.cached_files.get(day) == version:
                block = self.seen[day]
                current[name] = self.marks[name]
                out.append(block.loc[block[STAMP] <= recorded])
                continue
            block = read_day(self.directory, day)
            if block is None:
                require(day not in self.seen and name not in self.marks, 'REMOVED_FEED')
                continue
            if name in self.marks:
                length, token = self.marks[name]
                require(len(block) >= length and signature(block.iloc[:length]) == token, 'REVISED_FEED')
            current[name] = [len(block), signature(block)]
            changed = True
            loaded[day] = (version, block)
            require((block[STAMP] <= recorded+pd.Timedelta(seconds=2)).all(), 'FUTURE_RECEIPT')
            if day in self.seen:
                prev = self.seen[day]
                require(len(block) >= len(prev) and block.iloc[:len(prev)].equals(prev), 'REVISED_FEED')
            out.append(block.loc[block[STAMP] <= recorded])
        require(set(self.marks) <= set(current), 'FEED_TIME_REGRESSION')
        if changed:
            if self.checkpoint:
                save(self.checkpoint, current, replace=True)
            self.marks = current
            for day, (version, block) in loaded.items():
                self.seen[day] = block
                self.cached_files[day] = version
        return pd.concat(out) if out else None

    def snapshot(self, cutoff, recorded, *, planned=False):
        from scripts.shadow_public import extension
        require(str(cutoff.tz) == str(recorded.tz) == 'UTC' and
                (planned or cutoff <= recorded), 'FUTURE_CUTOFF')
        through = min(cutoff, recorded)
        require(digest(self.base/'seed.json') == self.seed_hash, 'SEED_CHANGED')
        original = prefix(self.original, through)
        tail = self.fresh(recorded)
        ready = pd.Timestamp(self.meta['created'])
        require(ready <= recorded, 'SEED_NOT_YET_KNOWN')
        tape = original
        token = None
        if tail is not None:
            extra = tail.loc[tail.index+ONE <= through]
            if len(extra):
                tape = merge(original, extra[list(COLUMNS)])
                ready = max(ready, extra[STAMP].max())
                token = signature(extra)
        require(tape.index[-1]+ONE <= through and ready <= recorded, 'FUTURE_QUOTE')
        ext, digest_eod, asof = extension(self.ext, self.eod, recorded)
        if asof is not None:
            ready = max(ready, asof)
        tag = checksum([self.seed_hash, token, digest_eod, len(tape), str(tape.index[-1])])
        return Snapshot(tape, ext, self.specs, tag, ready, len(tape)-len(original),
                        'JFOREX_M1' if len(tape) > len(original) else 'VERIFIED_ARCHIVE')
