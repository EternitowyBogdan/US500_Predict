"""Assemble the five existing, checked reports into one portable offline HTML. No fitting."""
from __future__ import annotations

import argparse
import base64
import csv
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from us500.core import digest, now, read, require, save

PAGES = dict(rv='US500_Laboratorium.html', mw='US500_Markow_i_falki.html',
             rv1='US500_Zmiennosc.html', base='US500_test_2025_2026.html', late='US500_Grudzien.html')
PERIODS = ('both', '2025', '2026')
RV = ('D1', 'I60', 'D5', 'D20')
PRICE = ('full', 't15', 't60', 't240')


def number(v):
    x = float(str(v).replace(',', '.'))
    require(math.isfinite(x), 'NOT_FINITE')
    return x


def integer(v):
    x = number(v)
    require(x.is_integer(), 'COUNT')
    return int(x)


def model(s):
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', s)), 'UNSAFE_ID')
    return s


def bounds(hits, n, plan):
    """Logical extremes only, holding every observed decision fixed. Not a model or a CI."""
    require(all(type(x) is int for x in (hits, n, plan)) and 0 <= hits <= n <= plan and plan > 0,
            'HIT_COUNTS')
    missing = plan-n
    return dict(hits=hits, n=n, plan=plan, missing=missing, accuracy=hits/n if n else None,
                known=hits/plan, ceiling=(hits+missing)/plan, required=(3*plan+3)//4,
                required_valid=(3*n+3)//4 if n else None)


def checked(folder, records, name):
    require(name in records and Path(name).name == name and not any(k in name for k in ('/', '\\')),
            'NOT_LISTED')
    path = folder / name
    require(path.is_file() and not path.is_symlink() and digest(path) == records[name],
            'REPORT_CHANGED '+name)
    return path


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f, delimiter=';')


def single(seq):
    items = list(seq)
    require(len(items) == 1, 'ONE_SELECTION')
    return items[0]


def classify(records, selected, new, baseline, columns):
    """Fixed selection, comparator and historical maximum use the same eligible observations."""
    n, plan, hits, accuracy, balanced = columns
    lookup = {model(row['id']): row for row in records}
    require(len(lookup) == len(records) and len(lookup) > 0, 'ONE_PER_MODEL')
    sizes = {(integer(r[n]), integer(r[plan])) for r in records}
    require(len(sizes) == 1, 'COMMON_DENOMINATOR')
    count, calendar = sizes.pop()
    def entry(key):
        row = lookup[key]
        z = bounds(integer(row[hits]), count, calendar)
        require(count and abs(z['accuracy'] - number(row[accuracy])) < 1.e-8, 'HIT_FRACTION')
        ba = None if row[balanced] in ('', 'N/A') else number(row[balanced])
        require(ba is None or 0 <= ba <= 1, 'BALANCED')
        return dict(id=key, balanced=ba, **z)
    high = max(integer(r[hits]) for r in records)
    maxima = sorted(k for k in lookup if integer(lookup[k][hits]) == high)
    return dict(chosen=entry(selected), other=entry(new), reference=entry(baseline), best=entry(maxima[0]),
                ties=maxima, models=len(lookup))


def summarize_rv(ranking, study, older):
    require(study['locked'][0] == older['frozen'] and study['primary'] == older['choices'],
            'CYCLE_CONFLICT')
    out = {}
    for h in RV:
        for period in PERIODS:
            items = [r for r in ranking if r['horizon'] == h and r['period'] == period]
            first = single(r for r in items if r['direction_original'] == 'True')
            second = single(r for r in items if r['direction_extended'] == 'True')
            require(len(items) == 213 and first['id'] == study['primary'][h]['direction'] and
                    second['id'] == study['extra'][h]['direction'], 'RV_SELECTION')
            out.setdefault(period, {})[h] = classify(
                items, first['id'], second['id'], 'R2_BASE', ('n', 'scheduled', 'hits', 'accuracy', 'balanced'))
            if period == 'both' and first['error_infer'] == 'True':
                # rv2_view.ranking already converts the bootstrap error bounds
                # to accuracy. Only the raw hypotheses table is on the loss scale.
                lo, hi = number(first['error_lo']), number(first['error_hi'])
                require(0 <= lo <= hi <= 1, 'ACCURACY_INTERVAL')
                out[period][h]['chosen']['interval'] = [lo, hi]
    return out


def summarize_price(path, tables, study):
    out = {}
    for h in PRICE:
        items = list(rows(checked(path, tables, 'porownanie_'+h+'.csv')))
        new = study['selection'][h]['choice']
        for period in PERIODS:
            earlier = study['report'][h][period]['chosen_old']
            require({r['id'] for r in items if r['wybrany_przed_testem'] == 'True'} == {new, earlier},
                    'PRICE_SELECTION')
            prefix = ('razem' if period == 'both' else period)+'_'
            columns = [prefix+k for k in ('ocenione_sesje', 'zaplanowane', 'trafienia', 'trafnosc', 'zrownowazona')]
            out.setdefault(period, {})[h] = classify(items, new, earlier, 'A5', columns)
    return out


def equity(curve, records, periods):
    """Match the selected simulated account to its reference on the same closing dates."""
    dates = [r['data'] for r in curve]
    require(dates == sorted(set(dates)) and len(records)+1 == len(dates), 'EQUITY_CLOCK')
    require([r['date'] for r in records] == dates[1:], 'LEDGER_CLOCK')
    reference = [number(r['SPY_NAV_TR']) for r in curve]
    capital = [number(records[0]['opening'])]
    require(abs(capital[0]-reference[0]) < .005, 'DIFFERENT_START')
    for record in records:
        a, b = number(record['opening']), number(record['equity'])
        require(abs(capital[-1]-a) < .005 and abs(a+number(record['net'])-b) < .005, 'LEDGER_NET')
        capital.append(b)
    require(min(capital+reference) > 0, 'EQUITY_POSITIVE')
    result = {}
    for per in PERIODS:
        main = single(r for r in periods if r['period'] == per and r['case'] == 'base')
        stress = single(r for r in periods if r['period'] == per and r['case'] == 'stress')
        a, b = dates.index(main['start']), dates.index(main['end'])
        require(a < b and b-a == integer(main['sessions']) and (main['start'], main['end']) ==
                (stress['start'], stress['end']), 'ACCOUNT_PERIOD')
        for s, name in [(capital, 'ret'), (reference, 'reference')]:
            require(abs((s[b]/s[a]-1)-number(main[name])) < 1.e-8, 'RETURN_MISMATCH')
        require(abs(capital[a]-number(main['opening'])) < .005 and
                abs(capital[b]-number(main['balance'])) < .005, 'ACCOUNT_REPLAY')
        result[per] = dict(start=a, end=b, stress=number(stress['ret']),
                           **{key: number(main[key]) for key in ('ret', 'reference', 'costs', 'maxdd',
                                                                'exposure', 'pnl', 'balance')})
    return dict(periods=result, dates=dates, strategy=capital, reference=reference)


def book(path, tables, key):
    curve = list(rows(checked(path, tables, 'kapital_PLN.csv')))
    records = [r for r in rows(checked(path, tables, 'MW_ksiegi.csv')) if r['canonical'] == key]
    periods = [r for r in rows(checked(path, tables, 'MW_rachunki.csv')) if r['id'] == key]
    return dict(id=key, **equity(curve, records, periods))


def safe_json(payload):
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace(
        '<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026')


def pack(content):
    require(content.startswith(b'<!doctype html>') and b"connect-src 'none'" in content and
            b"form-action 'none'" in content, 'LOCAL_PAGES_ONLY')
    return base64.b64encode(gzip.compress(content, compresslevel=5, mtime=0)).decode('ascii')


def match_locks(seals, base, price, rv):
    require(seals == dict(price=price['extension'], rv=rv['frozen'], base=base['lock']) and
            price['lock'] == base['lock'], 'DIFFERENT_RUNS')


def later_control(summary, comparisons, selected):
    """Keep the original horizon and the separate matched denominator visible together."""
    own = single(r for r in summary if r['horizon'] == 'I60' and r['selected'])
    pair = single(r for r in comparisons if r['id'] == 'OPEN_RATIO')
    require(own['id'] == selected == 'XGB', 'LATE_SELECTION')
    hits, n = integer(own['hits']), integer(own['n'])
    common, a, b = [integer(pair[k]) for k in ('n', 'xgb_hits', 'other_hits')]
    require(0 <= hits <= n and 0 <= common <= n and 0 <= a <= common and 0 <= b <= common
            and 0 <= hits-a <= n-common, 'LATE_PAIR')
    return dict(id=selected, n=n, hits=hits, common=common, primary=a, control=b)


def combine(template, data, pages):
    require(set(pages) == set(PAGES) and template.count('__HUB_DATA__') == 1 and
            "connect-src 'none'" in template and 'sandbox="allow-scripts allow-downloads"' in template,
            'HUB_TEMPLATE')
    out = template.replace('__HUB_DATA__', safe_json(data))
    for k in PAGES:
        token = '__HUB_PAGE_'+k.upper()+'__'
        require(out.count(token) == 1, 'PAGE_SLOT')
        out = out.replace(token, pack(pages[k]))
    return out


def export_table(data, dest):
    header = ('period', 'task', 'horizon', 'role', 'id', 'n', 'hits', 'accuracy', 'balanced', 'plan',
              'missing', 'known', 'ceiling', 'required', 'required_valid')
    with dest.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(header)
        for period in PERIODS:
            for task in ('rv', 'price'):
                for h, row in data[task][period].items():
                    for role in ('chosen', 'other', 'reference', 'best'):
                        r = row[role]
                        values = [period, task, h, role]+[r[k] for k in header[4:]]
                        writer.writerow(['N/A' if x is None else str(x).replace('.', ',') if type(x) is float
                                         else x for x in values])


def deliver(base, mw, first, second, late, study, output):
    from scripts.later_view import verified, payload, render
    folders = [p.resolve() for p in (base, mw, first, second, late, study)]
    require(len(set(folders)) == len(folders) and not output.exists() and
            not any(output.resolve() in (p, *p.parents) or p in output.resolve().parents for p in folders),
            'NEW_OUTPUT_REQUIRED')
    a, b = read(base/'delivery.json'), read(mw/'delivery.json')
    c, d = read(first/'RV_raport.json'), read(second/'RV2_raport.json')
    require(a['lock'] == b['lock'] and d['info']['sql']['differences'] == 0, 'PREVIOUS_STUDY')
    e, frames = verified(study)
    match_locks(e['frozen']['seals'], a, b, c)
    raw = (late/PAGES['late']).read_bytes()
    require(raw.decode('utf-8').replace('\r\n', '\n') == render(payload(e, frames)), 'EXTRA_CHANGED')
    pages = dict(late=raw)
    for k, folder, rec in [('rv', second, d['tables']), ('mw', mw, b['files']),
                            ('rv1', first, c['tables']), ('base', base, a['files'])]:
        pages[k] = checked(folder, rec, PAGES[k]).read_bytes()
    prices = read(checked(mw, b['files'], 'MW_podsumowanie.json'))
    ranking = list(rows(checked(second, d['tables'], 'RV2_Ranking_213.csv')))
    status = Counter(r['status'] for r in rows(checked(second, d['tables'], 'RV2_Katalog_250.csv')))
    require(sum(status.values()) == 250, 'METHOD_COUNT')
    rv = summarize_rv(ranking, d['info'], c)
    price = summarize_price(mw, b['files'], prices)
    account = book(mw, b['files'], price['both']['full']['chosen']['id'])
    for per in PERIODS:
        sizes = {row['chosen']['plan'] for table in (rv, price) for row in table[per].values()}
        period = account['periods'][per]
        require(sizes == {period['end']-period['start']}, 'CALENDAR_CONFLICT')
    later = later_control(frames['directions'].to_dict('records'), frames['paired'].to_dict('records'),
                          rv['both']['I60']['chosen']['id'])
    data = dict(rv=rv, price=price, account=account, trials=d['info']['trials'], states=status, later=later,
                new_days=int(frames['inventory'].available.sum()), late_plan=len(frames['inventory']))
    template = Path(__file__).with_name('research_hub.html')
    html = combine(template.read_text(encoding='utf-8'), data, pages)
    output.mkdir(exist_ok=False, parents=True)
    (output/'ALPHA_FOUNDRY.html').write_bytes(html.encode('utf-8'))
    export_table(data, output/'Zakres_75.csv')
    save(output/'Kontrola.json', dict(utc=now(), template=digest(template), source=digest(Path(__file__)),
        locks=[a['lock'], b['extension'], *d['info']['locked'], digest(study/'frozen.json')],
        pages={k: hashlib.sha256(v).hexdigest() for k, v in pages.items()},
        files={p.name: digest(p) for p in sorted(output.iterdir())}))
    print('Gotowe', output/'ALPHA_FOUNDRY.html')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'mw', 'first', 'second', 'late', 'study', 'output'):
        cli.add_argument(name, type=Path)
    deliver(**vars(cli.parse_args()))
