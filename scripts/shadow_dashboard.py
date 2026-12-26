"""Offline Polish dashboard. All data are embedded. No remote scripts or fonts."""
from __future__ import annotations

import argparse
from functools import lru_cache
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import shadow_trial as trial
from scripts.d24_matched import disjoint, paired, panel_report
from scripts.shadow_guard import market_gate
from scripts.shadow_ledger import Journal, simple
from scripts.shadow_seed import ROSTER
from us500.core import digest, now, read, require
from us500.lock import verify_files


def pack(frame):
    return dict(columns=list(frame), values=[simple(r) for r in frame.itertuples(index=False, name=None)])


def write(target, text):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.html.new')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(target)


def blocked_view(target, fault):
    text = ('<!doctype html><html lang="pl"><meta charset="utf-8"><title>Blokada SHADOW</title>'
            '<h1>ALPHA FOUNDRY · BLOCKED</h1><p>Proces wstrzymał nowe prognozy. Sprawdź dane i dziennik.</p>'
            '<p>NO_TRADE · 0 zleceń</p><p>'+html.escape(str(fault))+'</p><time>'+now()+'</time></html>')
    write(target, text)


def operational_volatility(frame):
    """Descriptive check, outside the registered tests. No forecasts are changed.

    The first-hour gate is known at issue. A missing second-hour label can
    only be excluded when scoring. Real delivery latencies remain unknown.
    """
    gate = frame.apply(market_gate, axis=1).eq('OBSERVED')
    subset = frame.common & gate
    scores, _, pairs = panel_report(frame, subset, 'shadow')
    for name in ('XGB', 'R2_BASE'):
        ratio = frame.target[subset]/frame[name+'_variance'][subset]
        scores.loc[scores.id == name, 'qlike'] = (ratio-np.log(ratio)-1).mean()
    return gate, subset, scores, pairs


def checks(folder):
    files = [folder/'completed.json', folder/'reports/audit.json', folder.parent/'catalog/proof.json',
             folder.parent/'duckdb.json', folder.parent/'full_replay/result.json']
    return tuple(digest(f) if f.exists() else None for f in files)


@lru_cache(maxsize=2)
def historical(folder, tokens):
    z = trial.outputs(folder)
    report = folder/'reports'
    audit = read(report/'audit.json')
    verify_files(report, audit['files'])
    plan = read(folder/'plan.json')
    require(audit['plan'] == digest(folder/'plan.json') and
            audit['raw'] == digest(folder/'completed.json'), 'REPORT_LINEAGE')
    control = read(folder/'completed.json')
    def csv(name):
        return pd.read_csv(report/(name+'.csv'), float_precision='round_trip')
    historical = {name: pack(csv(name)) for name in ['prices', 'risks', 'paired', 'quarterly', 'risk_pairs']}
    p, v, f, u = (z[k] for k in ('prices', 'i60', 'f6', 'update'))
    rv = v.copy()
    rv['disjoint'] = disjoint(v)
    gate, mask, scores, pairs = operational_volatility(v)
    rv['strict'] = mask & v.complete
    rv['live_input'] = gate
    rv['shadow'] = mask
    for name, extra in [('risks', scores), ('risk_pairs', pairs)]:
        historical[name] = pack(pd.concat([csv(name), extra], ignore_index=True))
    rv['ratio_variance'] = rv.multiplier*rv.first_rv
    historical['uncertainty'] = pack(paired(v, 'common', blocks=(10,)))
    day = z['truth'].join(p).join(f.add_prefix('main_')).join(u.add_prefix('late_')).join(rv.add_prefix('rv_'))
    day.index = day.index.strftime('%Y-%m-%d')
    historical['days'] = pack(day.rename_axis('date').reset_index())
    historical['daily'] = pack(csv('daily'))
    historical['proof'] = dict(plan=audit['plan'], created=plan['utc'], completed=control['utc'],
             decision=audit['decision'], numerical=max(control['reconciliation'].values()),
             seed=plan['config']['seed'], packages=plan['config']['packages'], version=plan['config']['protocol']['name'])
    root = folder.parent
    if tokens[2]:
        source = root/'catalog'
        index = read(source/'proof.json')
        require(index['trial'] == tokens[0] and index['dates'] == list(f.index[f.status.eq('OK')].strftime('%Y-%m-%d')),
                'ARCHIVE_DATES')
        verify_files(source, index['files'])
        historical['archive'] = pack(pd.read_parquet(source/'archive.parquet'))
    if tokens[3]:
        outcome = read(root/'duckdb.json')
        require(outcome['plan'] == audit['plan'], 'SQL_CHECK_LINEAGE')
        historical['proof']['sql'] = outcome
    if tokens[4]:
        folder = root/'full_replay'
        result = read(folder/'result.json')
        require(digest(folder/'plan.json') == result['plan'] and
                read(folder/'plan.json')['plan']['run'] == tokens[0] and
                digest(folder/'checks.csv') == result['checks'], 'REPLAY_LEDGER')
        historical['proof']['replay'] = result
    return historical


def view(run, status, events):
    require(status['mode'] == 'SHADOW' and status['decision'] == 'NO_TRADE' and status['orders'] == 0 and
            status['run'] in ('RUNNING', 'SNAPSHOT', 'STOPPED'), 'VIEW_STATE')
    require(events['INIT']['data']['roster'] == list(ROSTER) and
            events['INIT']['data']['seed'] == status['seed'] and
            events['INIT']['data']['code'] == status['code'] and
            all(r['data']['scope'] == 'SHADOW' and r['data']['orders'] == 0 for r in events.values()),
            'VIEW_JOURNAL')
    values = historical(run, checks(run))
    require(values['proof']['seed'] == status['seed'], 'DIFFERENT_SEED')
    return dict(**values, status=status, journal=list(events.values()))


def render(run, out, status, events):
    data = view(Path(run), status, events)
    root = Path(__file__).parent
    template = (root/'shadow_layout.html').read_text(encoding='utf-8')
    js = (root/'shadow_ui.js').read_text(encoding='utf-8')
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    raw = raw.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    require(template.count('@@PAYLOAD@@') == template.count('@@JS@@') == 1, 'TEMPLATE_MISMATCH')
    write(out, template.replace('@@JS@@', js).replace('@@PAYLOAD@@', raw))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    for n in ('trial', 'home', 'output'):
        a.add_argument(n, type=Path)
    opt = a.parse_args()
    require((opt.home/'shadow.sqlite').is_file(), 'NO_JOURNAL')
    state = read(opt.home/'state.json')
    if state['run'] == 'BLOCKED':
        blocked_view(opt.output, state['fault'])
    else:
        render(opt.trial, opt.output, state, Journal(opt.home/'shadow.sqlite').read())
