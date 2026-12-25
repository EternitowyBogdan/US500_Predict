"""Offline CFD and dated public EOD inputs. No account keys, trading or network clients."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
from us500.core import (now, digest, save, read, require, schedule, read_bars)
from us500.ingest import read_side, check_quotes
from us500.lock import verify_files
from scripts.laboratorium import find_sides

START = pd.Timestamp('2020-01-01')
FENCE = pd.Timestamp('2025-01-01')
END = pd.Timestamp('2026-12-01')
VIX1D_LIVE = pd.Timestamp('2023-04-24')
STATES = ('learn', 'blind')
CBOE = ('VIX', 'VIX9D', 'VIX3M', 'VIX6M', 'VIX1Y', 'VIX1D', 'VVIX', 'SKEW',
        'VXN', 'RVX', 'GVZ', 'OVX', 'VXEEM', 'VXD', 'VXTLT')
RATES = ('3MONTH', '2YEAR', '10YEAR', '30YEAR')
EVENTS = ('CPI', 'JOBS', 'FED')
ZONE = 'America/New_York'
SOURCE = {k+'.csv': 'https://cdn.cboe.com/api/global/us_indices/daily_prices/'+k+'_History.csv'
          for k in CBOE}
SOURCE.update({f'y{yr}.csv': 'https://home.treasury.gov/resource-center/data-chart-center/'
               'interest-rates/pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value='+str(yr)
               for yr in range(2020, 2027)})
SOURCE.update({'fed.html': 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm',
               'fed20.html': 'https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm',
               'cpi.html': 'https://www.bls.gov/bls/news-release/cpi.htm',
               'jobs.html': 'https://www.bls.gov/bls/news-release/empsit.htm'})


def cboe(raw, symbol):
    data = pd.read_csv(raw/(symbol+'.csv'))
    day = pd.to_datetime(data.DATE, format='%m/%d/%Y')
    value = pd.to_numeric(data['CLOSE' if 'CLOSE' in data else symbol], errors='raise')
    v = pd.Series(value.to_numpy(float), index=pd.DatetimeIndex(day, name='date'), name=symbol)
    require(v.index.is_unique and v.index.is_monotonic_increasing, 'CBOE_DATES')
    v = v.loc[VIX1D_LIVE if symbol == 'VIX1D' else START:END]
    require(len(v) and np.isfinite(v).all() and (v > 0).all(), 'INVALID_CBOE')
    return v


def treasury(raw):
    rows = []
    for year in range(2020, 2027):
        path = raw/f'y{year}.csv'  # XML payload from Treasury, preserved byte-for-byte
        payload = path.read_bytes()
        require(len(payload) < 4000000 and b'<!' not in payload, 'UST_XML')
        for node in ET.fromstring(payload).findall('.//{*}properties'):
            kv = {field.tag.rsplit('}', 1)[-1]: field.text for field in node}
            day = pd.Timestamp(kv['NEW_DATE'][:10])
            require(day.year == year, 'UST_YEAR')
            if START <= day <= END:
                rows.append(dict(date=day, **{'Y'+k: float(kv['BC_'+k]) for k in RATES}))
    z = pd.DataFrame(rows).set_index('date')
    require(z.index.is_unique and z.index.is_monotonic_increasing and np.isfinite(z).all().all(), 'UST_SERIES')
    return z


def event_dates(raw):
    items = {}
    for key, file, prefix in [('CPI', 'cpi', 'cpi'), ('JOBS', 'jobs', 'empsit')]:
        page = (raw/(file+'.html')).read_text(encoding='utf-8', errors='replace')
        days = set(re.findall(r'/news\.release/archives/'+prefix+r'_(\d{8})\.htm', page))
        items[key] = pd.DatetimeIndex(pd.to_datetime(sorted(days), format='%m%d%Y')).sort_values()
    days = set()
    for file in ('fed20', 'fed'):
        page = (raw/(file+'.html')).read_text(encoding='utf-8', errors='replace')
        days.update(re.findall(r'/newsevents/pressreleases/monetary(20\d{6})a\.htm">\s*(?:Statement|HTML)\s*</a>', page))
    items['FED'] = pd.DatetimeIndex(pd.to_datetime(sorted(days), format='%Y%m%d'))
    return {k: v[(v >= START) & (v <= END)] for k, v in items.items()}


def build_external(raw, out):
    """Use only the previous XNYS date for Cboe. Never fill closed dates with invented quotes."""
    idx = schedule(START, END).index
    sources = {k: digest(raw/k) for k in SOURCE}
    ext = pd.DataFrame(index=idx)
    series = {}
    for k in CBOE:
        x = cboe(raw, k)
        same = x.reindex(idx)
        series[k] = dict(rows=len(x), first=x.index[0], last=x.index[-1], gaps=int(same.isna().sum()))
        ext[k] = same.shift()
    ext['asof_cboe'] = idx.to_series().shift()
    yields = treasury(raw)
    prior = pd.merge_asof(pd.DataFrame({'issue': idx}), yields.reset_index().rename(columns={'date': 'asof_rates'}),
                          left_on='issue', right_on='asof_rates', allow_exact_matches=False,
                          tolerance=pd.Timedelta(days=5)).set_index('issue')
    ext = ext.join(prior)
    events = event_dates(raw)
    for k, days in events.items():
        require(len(days) >= (45 if k == 'FED' else 74), 'EVENT_COVERAGE_'+k)
        # Only releases already made by the end of yesterday. Same-day surprises are unavailable.
        pos = np.searchsorted(days, idx, side='left')-1
        ext['asof_'+k] = pd.Series(days[np.maximum(pos, 0)], index=idx).where(pos >= 0)
    require(ext['VIX'].iloc[1:].notna().all(), 'GAPS_VIX')
    notes = dict(clock='Reported observation / event date < decision date. Conservative next-day eligibility.',
                 provider_publication_time='UNKNOWN', revisions='UNKNOWN',
                 grade='DATED_EOD_APPROXIMATION_NOT_VINTAGE_VERIFIED',
                 vix1d='Back history before live launch excluded',
                 treasury='Previous quoted yield, strict as-of, age <= 5 calendar days. Percentage points.',
                 events='Last CPI, employment situation and FOMC statement releases. No forecasts or consensus.',
                 vix='Cboe EOD index levels in percent. No options chains, no intraday interpolation.')
    out.mkdir(parents=True, exist_ok=False)
    for mode in STATES:
        part = ext.loc[:'2024'] if mode == 'learn' else ext.loc['2025':]
        validate_external(part, part.index)
        part.rename_axis('date').to_csv(out/(mode+'.csv'), date_format='%Y-%m-%d', lineterminator='\n')
    save(out/'provenance.json', dict(utc=now(), notes=notes, series=series, rates=len(yields),
         events={k: len(v) for k, v in events.items()}, source_hashes=sources, urls=SOURCE,
         files={k+'.csv': digest(out/(k+'.csv')) for k in STATES}))


def validate_external(ext, idx):
    require(ext.index.is_unique and ext.index.equals(idx) and idx.is_monotonic_increasing, 'ASOF_INDEX')
    for k in ['asof_cboe', 'asof_rates']+['asof_'+e for e in EVENTS]:
        stamp = ext[k]
        require((stamp.isna() | (stamp < idx)).all(), 'NON_CAUSAL_'+k)
    require((ext['VIX1D'].isna() | (ext.asof_cboe >= VIX1D_LIVE)).all(), 'BACKFILLED_VIX1D')
    require(not ext.loc[ext.asof_cboe.isna(), list(CBOE)].notna().any().any(), 'UNDATED_MARKET')
    age = idx.to_series()-ext.asof_rates
    require((age.isna() | (age <= pd.Timedelta(days=5))).all(), 'STALE_UST')
    require(not ext.loc[age.isna(), ['Y'+k for k in RATES]].notna().any().any(), 'UNDATED_RATES')
    prices = ext[list(CBOE)].to_numpy(float)
    require(np.all(np.isnan(prices) | (np.isfinite(prices) & (prices > 0))), 'EXTERNAL_VALUE')


def external(folder, test=False):
    """The training loader never reads an external test table."""
    meta = read(folder/'provenance.json')
    stages = STATES if test else STATES[:1]
    result = []
    for k in stages:
        path = folder/(k+'.csv')
        require(digest(path) == meta['files'][path.name], 'EXTERNAL_HASH')
        dates = ['date', 'asof_cboe', 'asof_rates']+['asof_'+label for label in EVENTS]
        result.append(pd.read_csv(path, parse_dates=dates, index_col='date'))
    ext = pd.concat(result)
    idx = schedule(START, END if test else FENCE-pd.Timedelta(days=1)).index
    validate_external(ext, idx)
    require(ext.asof_cboe.equals(idx.to_series().shift()), 'CBOE_SESSION')
    return ext


def split_quotes(inputs, out):
    bids, asks = find_sides(inputs/'quotes')
    require(len(bids) == len(asks) == 1, 'ONE_FILE_PER_SIDE')
    sources = {p.name: digest(p) for p in bids+asks}
    meta = read(inputs/'rv/provenance.json')
    verify_files(inputs/'rv', meta['files'])
    b, bi = read_side(bids, 'bid')
    a, ai = read_side(asks, 'ask')
    require(b.index.equals(a.index) and not bi['duplicates'] and not ai['duplicates'] and
            not bi['out_of_order'] and not ai['out_of_order'], 'SIDE_ALIGNMENT')
    data, qa, invalid = check_quotes(pd.concat([b, a], axis=1))
    require(len(data) == len(b) and not len(invalid) and
            data.index.min().date() == START.date() and data.index.max().date() == END.date(), 'QUOTE_PERIOD')
    boundary = FENCE.tz_localize('UTC')
    out.mkdir(parents=True, exist_ok=False)
    shots = {}
    for k in STATES:
        p = out/(k+'.parquet')
        part = data.loc[data.index < boundary] if k == 'learn' else data.loc[data.index >= boundary]
        part.to_parquet(p, compression='zstd')
        shots[p.name] = digest(p)
    save(out/'data.json', dict(utc=now(), raw=sources, bid=bi, ask=ai, qa=qa,
                               sources=digest(inputs/'rv/provenance.json'), tape=shots))


def load_tape(folder, test=False):
    meta = read(folder/'data.json')
    stages = STATES if test else STATES[:1]
    files = [k+'.parquet' for k in stages]
    verify_files(folder, {k: meta['tape'][k] for k in files})
    x = pd.concat([read_bars(folder/k) for k in files])
    require(x.index.is_unique and x.index.is_monotonic_increasing and
            (test or x.index.max() < FENCE.tz_localize('UTC')), 'LEAK_TAPE')
    return x


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['external', 'quotes'])
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    (build_external if args.stage == 'external' else split_quotes)(args.source, args.output)
