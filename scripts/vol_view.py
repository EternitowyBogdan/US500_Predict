"""Produce a local, self-contained volatility dashboard and open-format result tables."""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.vol_study import files
from scripts.vol_diag import check_scores
from scripts.vol_catalog import catalogue
from scripts.vol_measure import HORIZONS
from scripts.vol_spec import CATALOG, LEVEL, SIGN
from us500.core import digest, save, read, require, now
from us500.lock import verify_files

# The private run contains all forecasts at double precision in SQL and Parquet.
SUMMARY = {'directions': 'RV_kierunek', 'levels': 'RV_poziom', 'cards': 'RV_modele',
           'catalog': 'Katalog_250', 'counts': 'RV_liczebnosci', 'dates': 'RV_kalendarz',
           'calibration': 'RV_kalibracja', 'hypotheses': 'RV_korekta', 'spa': 'RV_testy_globalne',
           'comparisons': 'RV_porownania', 'ablation': 'RV_wklad_cech', 'checks': 'RV_wrazliwosc',
           'phase': 'RV_fazy', 'intervals': 'RV_przedzialy', 'folds': 'RV_podzialy'}
MAIN = 'US500_Zmiennosc.html'
TEMPLATE = Path(__file__).with_name('vol.html')
JS = Path(__file__).with_name('vol_ui.js')


def frame_json(frame):
    return json.loads(frame.to_json(orient='split', index=False, date_format='iso', double_precision=12,
                                   force_ascii=False))


def prepare(study, diag):
    selection = check_scores(study)
    receipt = read(diag/'diagnostics.json')
    require(receipt['scored'] == digest(study/'scored.json') and
            receipt['status'] == 'POST_HOC' and receipt['meta']['I60']['replay'] == 'MATCH', 'CHECKS_SEAL')
    verify_files(diag, receipt['tables'])
    def load(name):
        folder = diag if name in ('checks', 'phase') else study/'results'
        return pd.read_parquet(folder/(name+'.parquet'))
    frames = {name: load(name) for name in SUMMARY if name != 'catalog'}
    frames['catalog'] = catalogue()
    d, l = frames['directions'], frames['levels']
    require(set(frames['cards'].id) == set(CATALOG) and set(l.id) == set(LEVEL) and set(d.id) == set(SIGN),
            'REPORT_CATALOG')
    for frame, roster, field in [(d, SIGN, 'direction'), (l, LEVEL, 'level')]:
        require(not frame.duplicated(['horizon', 'period', 'id']).any(), 'DUPLICATE_RANKING')
        for (h, _), group in frame.groupby(['horizon', 'period']):
            require(set(group.id) == set(roster) and group.n.nunique() == 1 and
                    group[group.selected].id.tolist() == [selection[h][field]], 'SELECTION_CHANGED')
    db = read(study/'results/sql.json')
    audit = read(study/'results/label_audit.json')
    require(audit['result'] == db['status'] == 'MATCH' and db['differences'] == 0, 'VERIFY_FIRST')
    info = dict(choices=selection, sql=db, label_checks=audit['checks'], phases=receipt['meta'],
                seal=digest(study/'frozen.json'), run=read(study/'frozen.json')['utc'],
                years=[2025, 2026])
    return frames, info


def series(study, dates):
    out = {}
    for h in HORIZONS:
        folder = study/'predictions'/h
        q = dates[dates.horizon == h].set_index('session_date')
        require(q.index.is_unique and q.index.is_monotonic_increasing, 'CLOCK_ORDER')
        bundle = {}
        for file in ('prob', 'level', 'q05', 'q50', 'q95'):
            x = pd.read_parquet(folder/(file+'.parquet'))
            require(x.index.equals(q.index) and list(x) == (SIGN if file == 'prob' else LEVEL), 'PLOT_CLOCK')
            require(x.notna().all(axis=1).equals(q.issued), 'PLOT_COVERAGE')
            if file in ('q05', 'q50', 'q95'):
                v = np.exp(x)
            elif file == 'level':
                v = np.sqrt(x)
            else:
                v = x
            # Rounding for display only. Preserve the exact class across the .5 threshold.
            v = v.astype(np.float64).round(9)
            if file == 'prob':
                v = v.mask((x < .5) & (v >= .5), .499999999)
                require((v.ge(.5) == x.ge(.5)).all().all(), 'PLOT_CLASS_FLIP')
            bundle[file] = {
                col: json.loads(v[col].to_json(orient='values', double_precision=11)) for col in v}
        out[h] = bundle
    return out


def short_table(key, data):
    if key == 'folds':
        data = data.drop(columns=['inner', 'choice', 'warnings'])
    if key == 'dates':
        data = data[['session_date', 'horizon', 'issue', 'end', 'previous', 'target', 'actual',
                     'eligible', 'complete', 'reason', 'issued', 'crosses_year']]
    return frame_json(data)


def payload(study, frames, info):
    return dict(info=info, tables={name: short_table(name, frame) for name, frame in frames.items()},
                series=series(study, frames['dates']))


def serialize(data):
    raw = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode('ascii')


def render(data):
    page = TEMPLATE.read_text(encoding='utf-8')
    ui = JS.read_text(encoding='utf-8')
    require(page.count('__VOL_DATA__') == 1 and page.count('__VOL_JS__') == 1 and
            '</script>' not in ui and "connect-src 'none'" in page, 'OFFLINE_TEMPLATE')
    return page.replace('__VOL_JS__', ui).replace('__VOL_DATA__', serialize(data))


def comparison_table(frames):
    d = frames['directions']
    l = frames['levels']
    hyp = frames['hypotheses']
    keys = ['horizon', 'id']
    a = d[d.period == 'both'][keys+['n', 'scheduled', 'calendar_coverage', 'selected', 'hits', 'accuracy',
                       'balanced', 'prevalence', 'mcc', 'f1', 'auc', 'brier', 'ece', 'rank']]
    a = a.rename(columns={'selected': 'selected_direction', 'rank': 'direction_rank'})
    b = l[l.period == 'both'][keys+['selected', 'qlike', 'mae_log', 'rmse_log', 'r2_train', 'r2_har',
                                     'pinball', 'interval_hit', 'gain_har', 'rank']]
    b = b.rename(columns={'selected': 'selected_level', 'rank': 'level_rank'})
    z = a.merge(frames['cards'], on='id', validate='many_to_one').merge(b, on=keys, how='left', validate='one_to_one')
    for metric, field in [('error', 'accuracy'), ('qlike', 'qlike')]:
        t = hyp[hyp.metric == metric][keys+['infer', 'lo', 'hi', 'holm', 'advantage']].copy()
        if metric == 'error':
            t['lo'], t['hi'] = 1.-t.hi, 1.-t.lo
        t.loc[~t.infer, ['lo', 'hi']] = np.nan
        t = t.rename(columns={k: field+'_'+k for k in ('infer', 'lo', 'hi', 'holm', 'advantage')})
        z = z.merge(t, on=keys, how='left', validate='one_to_one')
    cols = ['horizon', 'id', 'title', 'group', 'selected_direction', 'selected_level']
    return z[cols+[c for c in z if c not in cols]].sort_values(['horizon', 'direction_rank', 'id'])


def csv(frame, path):
    frame.to_csv(path, sep=';', decimal=',', encoding='utf-8-sig', index=False, lineterminator='\n',
                 na_rep='N/A', float_format='%.12g')


def deliver(study, diagnostic, output):
    frames, info = prepare(study, diagnostic)
    html = render(payload(study, frames, info))
    output.mkdir(parents=True, exist_ok=False)
    (output/MAIN).write_text(html, encoding='utf-8')
    for name, filename in SUMMARY.items():
        csv(frames[name], output/(filename+'.csv'))
    csv(comparison_table(frames), output/'RV_ranking.csv')
    forecasts = pd.read_parquet(study/'results/forecasts.parquet')
    chosen = [(h, v['direction'], v['level']) for h, v in info['choices'].items()]
    parts = []
    for h, d, l in chosen:
        table = frames['dates'].query('horizon == @h').set_index('session_date')
        take = forecasts.query('horizon == @h').set_index('session_date')
        a, b = take[take.id == d].probability, take[take.id == l]
        require(a.index.equals(table.index) and b.index.equals(table.index), 'ORIGIN_DATES')
        sign = a.ge(.5).where(a.notna())
        parts.append(table.assign(direction_model=d, level_model=l, probability=a, forecast_up=sign,
                     hit=sign.eq(table.actual).where(table.eligible), forecast_rv=b.level,
                     forecast_sigma=np.sqrt(b.level), actual_sigma=np.sqrt(table.target),
                     sigma_p05=np.exp(b.q05), sigma_p50=np.exp(b.q50), sigma_p95=np.exp(b.q95)).reset_index())
    csv(pd.concat(parts, ignore_index=True), output/'RV_prognozy_wybrane.csv')
    save(output/'RV_raport.json', dict(utc=now(), frozen=info['seal'], choices=info['choices'],
                                    scored=digest(study/'scored.json'), tables=files(output)))
    print('OFFLINE_RV', output/MAIN)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'diagnostic', 'output'):
        cli.add_argument(name, type=Path)
    deliver(**vars(cli.parse_args()))
