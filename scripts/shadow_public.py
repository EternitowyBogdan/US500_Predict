"""Optional allowlisted public EOD refresh. No CFD substitution or trading API.

Only plain HTTPS GETs to fixed Cboe, Treasury, BLS and Federal Reserve URLs.
No account details, local files, cookies, headers from a broker or query secrets.
The seed already has the external inputs for the next XNYS session.
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import re
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

from scripts import vol_sources as v
from scripts.shadow_ledger import checksum, simple, stamp
from us500.core import digest, read, require, save, schedule

DATE_FIELDS = ('asof_cboe', 'asof_rates', *('asof_'+k for k in v.EVENTS))
EVENTS = {'CPI': ('cpi.html', r'/news\.release/archives/cpi_(\d{8})\.htm'),
          'JOBS': ('jobs.html', r'/news\.release/archives/empsit_(\d{8})\.htm'),
          'FED': ('fed.html', r'/newsevents/pressreleases/monetary(20\d{6})a\.htm">\s*(?:Statement|HTML)\s*</a>')}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def urls(year):
    require(type(year) is int and 2020 <= year <= 2100, 'PUBLIC_YEAR')
    names = [k+'.csv' for k in v.CBOE]+[a for a, _ in EVENTS.values()]
    data = {k: v.SOURCE[k] for k in names}
    data['y'+str(year)+'.csv'] = v.SOURCE['y2026.csv'].removesuffix('2026')+str(year)
    return data


def fetch(raw, year):
    agent = urllib.request.build_opener(NoRedirect())
    for name, url in urls(year).items():
        with agent.open(url, timeout=15) as result:
            require(result.status == 200 and result.geturl() == url, 'UNEXPECTED_RESPONSE')
            buf = result.read(4_000_001)
            require(0 < len(buf) <= 4_000_000, 'PUBLIC_RESPONSE_SIZE')
        (raw/name).write_bytes(buf)


def parse(raw, previous, day):
    require(previous < day and (day-previous).days <= 5, 'EOD_ORDER')
    row = {'asof_cboe': previous}
    for key in v.CBOE:
        buf = (raw/(key+'.csv')).read_bytes()
        require(len(buf) <= 4_000_000, 'CBOE_SIZE')
        m = pd.read_csv(BytesIO(buf))
        t = pd.to_datetime(m.DATE, format='%m/%d/%Y')
        val = pd.to_numeric(m['CLOSE' if 'CLOSE' in m else key])
        ok = t == previous
        require(int(ok.sum()) == 1 and np.isfinite(val.loc[ok].iloc[0]) and
                val.loc[ok].iloc[0] > 0, 'CBOE_LAG_'+key)
        row[key] = float(val.loc[ok].iloc[0])
    payload = (raw/('y'+str(previous.year)+'.csv')).read_bytes()
    require(len(payload) <= 4_000_000 and b'<!' not in payload, 'UST_XML')
    yields = {}
    for node in ET.fromstring(payload).findall('.//{*}properties'):
        vals = {field.tag.rsplit('}', 1)[-1]: field.text for field in node}
        observed = pd.Timestamp(vals['NEW_DATE'][:10])
        if 0 < (day-observed).days <= 5:
            require(observed not in yields, 'DUPLICATE_RATE')
            yields[observed] = {'Y'+k: float(vals['BC_'+k]) for k in v.RATES}
    require(len(yields), 'MISSING_RATE')
    row['asof_rates'] = max(yields)
    row.update(yields[max(yields)])
    for name, (file, regex) in EVENTS.items():
        html = (raw/file).read_text(encoding='utf-8', errors='replace')
        days = pd.to_datetime(sorted(set(re.findall(regex, html))),
                              format='%Y%m%d' if name == 'FED' else '%m%d%Y')
        past = days[(days < day) & (days >= day-pd.Timedelta(days=95))]
        require(len(past), 'MISSING_EVENT_'+name)
        row['asof_'+name] = past.max()
    return row


def decode(doc, day, previous, columns):
    require(doc['date'] == str(day.date()) and set(doc['values']) == set(columns) and
            set(doc['files']) == set(urls(previous.year)), 'EOD_SCHEMA')
    row = pd.DataFrame([doc['values']], index=pd.DatetimeIndex([day], name='date'))[list(columns)]
    for k in DATE_FIELDS:
        row[k] = pd.to_datetime(row[k])
    for k in set(columns)-set(DATE_FIELDS):
        row[k] = pd.to_numeric(row[k])
        require(np.isfinite(row[k]).all(), 'MISSING_EXTERNAL')
    require(row.asof_cboe.iloc[0] == previous and row[list(DATE_FIELDS)].notna().all().all(), 'EOD_SOURCE')
    v.validate_external(row, row.index)
    return row


def extension(seed, directory, recorded):
    """Only snapshots actually recorded by the local reader can be used."""
    if not directory.exists():
        return seed, None, None
    stamps, parts, records = [], [], []
    days = schedule(seed.index[-1], recorded.tz_convert('America/New_York').date()+pd.Timedelta(days=9)).index
    for previous, day in zip(days[:-1], days[1:], strict=True):
        path = directory/('eod_'+str(day.date())+'.json')
        if not path.exists():
            continue
        require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 50000, 'BAD_EOD')
        doc = read(path)
        captured = pd.Timestamp(doc['recorded'])
        require(captured.tz is not None, 'EOD_TIME')
        if captured > recorded:
            continue
        # A late history file cannot make a missing real-time XGB issue valid.
        table = decode(doc, day, previous, seed.columns)
        parts.append(table)
        stamps.append(captured)
        records.append(digest(path))
    if not records:
        return seed, None, None
    out = pd.concat([seed, *parts])
    v.validate_external(out, out.index)
    return out, checksum(records), max(stamps)


def refresh(base, directory, raw=None):
    """Manual read-only import for the next unobserved, still upcoming I60 session."""
    from scripts.shadow_seed import manifest
    manifest(base)
    recorded = stamp()
    local = recorded.tz_convert('America/New_York').tz_localize(None).normalize()
    cal = schedule(local-pd.Timedelta(days=16), local+pd.Timedelta(days=12))
    i = int((cal.open+pd.Timedelta(hours=1)).searchsorted(recorded, side='right'))
    next_day, prior = cal.index[i], cal.index[i-1]
    require(recorded > cal.close.iloc[i-1], 'PRIOR_SESSION_NOT_OVER')
    seed = pd.read_parquet(base/'external.parquet')
    ext, _, _ = extension(seed, directory, recorded)
    if next_day in ext.index:
        return 'ALREADY_AVAILABLE'
    directory.mkdir(exist_ok=True, parents=True)
    file = directory/('eod_'+str(next_day.date())+'.json')
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        if raw is None:
            raw = Path(tmp)
            fetch(raw, prior.year)
        row = parse(raw, prior, next_day)
        doc = simple(dict(date=str(next_day.date()), recorded=stamp(), values=row,
                          files={k: digest(raw/k) for k in urls(prior.year)}))
        decode(doc, next_day, prior, seed.columns)
        save(file, doc)
    return 'RECORDED'


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base', type=Path)
    a.add_argument('directory', type=Path)
    a.add_argument('--raw', type=Path)
    args = a.parse_args()
    print(refresh(args.base, args.directory, args.raw))
