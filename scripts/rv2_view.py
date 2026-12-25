"""Portable, private comparison of both US500 realized-variance cycles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.rv2_contract import IDS, DEF, registry, POLICY
from scripts.rv2_evaluate import ALL_LEVEL, ALL_SIGN
from scripts.vol_spec import CATALOG
from scripts.vol_measure import HORIZONS
from scripts.vol_catalog import catalogue
from scripts.vol_view import csv, frame_json, serialize
from scripts.vol_diag import check_scores
from scripts.vol_study import files
from us500.core import digest, read, require, save, now
from us500.lock import verify_files

OUTPUT = 'US500_Laboratorium.html'
TABLES = {'levels': 'Poziom', 'directions': 'Kierunek', 'hypotheses': 'Wielokrotnosc',
          'comparisons': 'Porownania', 'spa': 'Globalne', 'dates': 'Daty', 'calibration': 'Kalibracja',
          'catalog': 'Katalog_250', 'cards': 'Modele', 'ranking': 'Ranking_213', 'cv': 'Podzialy',
          'counts': 'Liczebnosci', 'pairs': 'Rozbieznosci', 'selected': 'Wybrane', 'checks': 'Kontrole_I'}


def catalog():
    """Retain the first-cycle classification, and mark explicit matches for the second cycle."""
    source = catalogue().copy()
    source['original'] = source.status
    source['cycle'] = np.where(source.status.isin(['DATA_BLOCKED', 'GATED']), 0, 1)
    ext = registry()
    for i, row in source.iterrows():
        if row.no not in ext:
            continue
        rec = ext[row.no]
        require(row.status == 'HOLD' and row['name'] == rec['name'], 'EXTRA_CATALOG')
        source.loc[i, ['ids', 'cycle', 'note', 'status']] = [rec['id'], 2, rec['note'],
              {'FILTER': 'FEATURE', 'DIRECT': 'MODEL'}.get(rec['role'], rec['role'])]
        if row.no in ('140', '220'):
            source.loc[i, 'data'] = 'Siedem opóźnionych indeksów IV Cboe oraz historia CFD'
        if row.no in ('191', '196', '197'):
            source.loc[i, 'data'] = 'Historia CFD i wcześniejsze dzienne indeksy IV Cboe'
    require(len(source) == 250 and source.no.nunique() == 250 and (source.cycle == 2).sum() == 49,
            'UNIQUE_METHODS')
    return source


def cards():
    items = [dict(id=k, title=v['title'], family=v['group'], cycle=1, note=v['title'],
                  level=k in ALL_LEVEL) for k, v in CATALOG.items()]
    items.append(dict(id=IDS[0], title='Ridge · wspólna baza', cycle=2, family='Kontrola', note=DEF[0], level=True))
    for row in registry().values():
        if row['role'] == 'PROCEDURE':
            continue
        items.append(dict(id=row['id'], title=row['name'], family=row['family'], cycle=2, note=row['note'],
                          level=True))
    require([r['id'] for r in items] == ALL_SIGN, 'ALL_METHOD_CARDS')
    return pd.DataFrame(items)


def ranking(t):
    dirs = t['directions'].query("period in ['both', '2025', '2026']")
    levels = t['levels'].query("period in ['both', '2025', '2026']")
    ids = ['horizon', 'period', 'id']
    d = dirs.rename(columns=dict(earlier='direction_original', selected='direction_extended',
                                 rank='rank_accuracy', gain_base='gain_acc_base'))
    l = levels[ids+['earlier', 'selected', 'rank', 'qlike', 'mae_log', 'rmse_log', 'r2_train', 'r2_har',
                   'pinball', 'interval_hit', 'gain_har', 'gain_base']].rename(columns=dict(
            earlier='level_original', selected='level_extended', rank='rank_qlike', gain_base='gain_qlike_base'))
    cols = ['horizon', 'period', 'cycle', 'id', 'family', 'title']
    frame = d.merge(l, on=ids, how='left', validate='one_to_one').merge(t['cards'][['id', 'title', 'family']],
                       on='id', validate='many_to_one')
    tests = t['hypotheses']
    for name in ('error', 'qlike'):
        temp = tests.loc[tests.metric == name, ['id', 'horizon', 'lo', 'hi', 'infer', 'holm', 'advantage']]
        if name == 'error':
            temp = temp.assign(lo=1.-temp.hi, hi=1.-temp.lo)
        temp = temp.rename(columns={k: name+'_'+k for k in ('lo', 'hi', 'infer', 'holm', 'advantage')})
        frame = frame.merge(temp.assign(period='both'), how='left', on=ids, validate='one_to_one')
    require(len(frame) == len(ALL_SIGN)*12, 'RANK_COVERAGE')
    return frame[cols+[c for c in frame if c not in cols]]


def paired(t, first, second):
    rows, selected, counts = [], [], []
    for h in HORIZONS:
        f = t['forecasts'].query('horizon==@h')
        y = t['dates'].query('horizon==@h').set_index('session_date')
        p = f.pivot(index='session_date', columns='id', values='probability')
        tag = [first[h]['direction'], second[h]['direction'], IDS[0]]
        for k, choice in enumerate([first[h], second[h]], 1):
            lev = f.loc[f.id == choice['level']].set_index('session_date')
            require(p.index.equals(y.index) and lev.index.equals(y.index), 'MATCH_DATE')
            probability = p[choice['direction']]
            up = probability.ge(.5).where(probability.notna())
            selected.append(y.assign(cycle=k, direction_model=choice['direction'], level_model=choice['level'],
                    probability=probability, up=up, correct=up.eq(y.actual).where(y.eligible),
                    forecast_rv=lev.level, forecast_sigma=np.sqrt(lev.level), actual_sigma=np.sqrt(y.target),
                    q05_sigma=np.exp(lev.q05), q50_sigma=np.exp(lev.q50), q95_sigma=np.exp(lev.q95)).reset_index())
        for part in ('both', '2025', '2026'):
            valid = y.eligible.copy()
            if part != 'both':
                valid &= y.index.year == int(part)
            values = p[valid]
            signs = values.ge(.5)
            correct = signs.eq(y.loc[valid, 'actual'], axis=0)
            for a, b in ((tag[0], tag[1]), (tag[0], tag[2]), (tag[1], tag[2])):
                x, z = correct[a], correct[b]
                rows.append(dict(horizon=h, period=part, id_a=a, id_b=b, n=len(x), hits_a=x.sum(), hits_b=z.sum(),
                      both=(x & z).sum(), a_only=(x & ~z).sum(), b_only=(~x & z).sum(),
                      neither=(~x & ~z).sum(), net=x.mean()-z.mean()))
            d = t['directions'].query('horizon==@h and period==@part')
            hit = d.accuracy.ge(.75)
            full = hit & d.balanced.ge(.75)
            counts.append(dict(horizon=h, period=part, n=int(valid.sum()), models=len(d),
                          unique_paths=len(signs.T.drop_duplicates()), accuracy_75=int(hit.sum()),
                          both_75=int(full.sum()), unique_both_75=len(signs[d.loc[full, 'id']].T.drop_duplicates())))
    return pd.DataFrame(rows), pd.concat(selected, ignore_index=True), pd.DataFrame(counts)


def read_data(rv, dest):
    previous = check_scores(rv/'study')
    current = check_scores(dest)
    s = read(dest/'scored.json')
    require(not s['promotion'] and s['previous'] == digest(rv/'study/scored.json') and
            digest(dest/'frozen.json') == (dest/'frozen.sha256').read_text('ascii').strip(), 'NO_PROMOTION')
    meta = read(rv/'diagnostic/diagnostics.json')
    require(meta['scored'] == s['previous'], 'DIAGNOSTIC_VERSION')
    verify_files(rv/'diagnostic', meta['tables'])
    root = dest/'results'
    sql = read(root/'sql.json')
    require(sql['status'] == 'MATCH' and read(root/'label_audit.json')['result'] == 'MATCH', 'SQL_REPLAY')
    t = {name: pd.read_parquet(root/(name+'.parquet')) for name in
         ('levels', 'directions', 'calibration', 'comparisons', 'hypotheses', 'spa', 'dates', 'forecasts')}
    t['cards'], t['catalog'] = cards(), catalog()
    t['checks'] = pd.read_parquet(rv/'diagnostic/checks.parquet')
    t['ranking'] = ranking(t)
    t['pairs'], t['selected'], t['counts'] = paired(t, previous, current)
    folds = []
    for key in HORIZONS:
        path = dest/'learn'/key
        for p in sorted(path.glob('*_20*.json')):
            m = read(p)
            a = m['fit']
            stat = a['states']['latent']
            folds.append(dict(horizon=key, fold=p.stem, train_n=a['n'], issue=a['first_query'],
                last_outcome=a['last_outcome'], embargo=a['embargo'], rhat_q=stat['rhat'][0], rhat_r=stat['rhat'][1],
                network_edges=a['network']['edges'], cpcv=len(read(path/'cpcv.json'))))
    t['cv'] = pd.DataFrame(folds)
    for field in ('directions', 'levels'):
        axis = 'direction' if field == 'directions' else 'level'
        for (h, _), group in t[field].groupby(['horizon', 'period']):
            require(group.n.nunique() == 1 and group[group.earlier].id.tolist() == [previous[h][axis]]
                        and group[group.selected].id.tolist() == [current[h][axis]], 'FROZEN_COMPARISON')
    info = dict(primary=previous, extra=current, sql=sql, trials=POLICY['family'],
                locked=[digest(rv/'study/frozen.json'), digest(dest/'frozen.json')])
    return t, info


def series(t):
    out = {}
    for h in HORIZONS:
        pdays = t['dates'].query('horizon==@h')
        records = t['forecasts'].query('horizon==@h')
        curves = {}
        for typ, ids in [('probability', ALL_SIGN), ('level', ALL_LEVEL)]:
            wide = records.pivot(index='session_date', columns='id', values=typ)[ids]
            require(wide.index.equals(pd.DatetimeIndex(pdays.session_date)), 'CHART_GRID')
            path = wide if typ == 'probability' else np.sqrt(wide)
            v = path.round(9)
            if typ == 'probability':
                v = v.mask((path < .5) & (v >= .5), .499999999)
                require(path.ge(.5).equals(v.ge(.5)), 'CHART_CLASS')
            curves[typ] = json.loads(v.to_json(orient='values', double_precision=10))
            curves[typ+'_ids'] = ids
        out[h] = curves
    return out


def render(t, info):
    keys = ('directions', 'levels', 'hypotheses', 'dates', 'cards', 'comparisons', 'catalog', 'pairs',
            'counts', 'checks', 'spa', 'calibration')
    data = dict(info=info, tables={name: frame_json(t[name]) for name in keys}, curves=series(t))
    template = Path(__file__).with_name('vol.html').read_text(encoding='utf-8')
    js = Path(__file__).with_name('rv2_ui.js').read_text(encoding='utf-8')
    require(template.count('__VOL_DATA__') == 1 and template.count('__VOL_JS__') == 1 and
            "connect-src 'none'" in template and '</script>' not in js, 'TEMPLATE_CONTRACT')
    template = template.replace('RV_ranking.csv', 'RV2_Ranking_213.csv')
    template = template.replace('Prognozy zmienności</title>', 'Porównanie dwóch serii modeli</title>')
    template = template.replace('Zmienność <span>US500</span>', 'Zmienność <span>US500</span> · dwie serie')
    template = template.replace('Czy zmienność wzrośnie względem poprzedniego okresu?',
                                'Kierunek i poziom zmienności. Dwa wybory treningowe na tych samych sesjach.')
    return template.replace('__VOL_JS__', js).replace('__VOL_DATA__', serialize(data))


def deliver(rv, dest, output):
    t, info = read_data(rv, dest)
    html = render(t, info)
    require(not any(x.resolve() in output.resolve().parents for x in (dest, rv)), 'OUTPUT_LOCATION')
    output.mkdir(parents=True, exist_ok=False)
    (output/OUTPUT).write_text(html, encoding='utf-8')
    for key, name in TABLES.items():
        csv(t[key], output/('RV2_'+name+'.csv'))
    save(output/'RV2_raport.json', dict(utc=now(), info=info, tables=files(output), scored=digest(dest/'scored.json')))
    print('RV2_REPORT', output/OUTPUT, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('rv', 'dest', 'output'):
        cli.add_argument(name, type=Path)
    deliver(**vars(cli.parse_args()))

