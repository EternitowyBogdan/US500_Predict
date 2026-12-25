"""Static Polish report with all prediction records and paired opening-hour controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from scripts.vol_later_scores import audit
from scripts.vol_spec import CATALOG
from scripts.vol_view import csv
from scripts.mw_models import TITLES
from us500.core import digest, require, read
from us500.lock import verify_files

NAMES = {
    'paired': 'Porownanie', 'control_dates': 'Kontrole_godzina', 'directions': 'Kierunek_RV',
    'levels': 'Poziom_RV', 'price': 'Kierunek_ceny', 'price_dates': 'Sciezki_ceny',
    'dates': 'Daty_RV', 'forecasts': 'Prognozy_RV', 'inventory': 'Dostepnosc',
    'overlap': 'Zgodnosc'
}


def verified(experiment):
    state = {}
    for step in ('frozen', 'opened', 'issued', 'scored'):
        state[step] = read(experiment/(step+'.json'))
    require(digest(experiment/'frozen.json') == (experiment/'frozen.sha256').read_text('ascii').strip(),
            'EXTRA_HASH')
    for prev, key in [('frozen', 'opened'), ('opened', 'issued'), ('issued', 'scored')]:
        require(state[key][prev] == digest(experiment/(prev+'.json')) and
                state[prev]['utc'] < state[key]['utc'], 'EXTRA_ORDER')
    require(state['scored']['status'] == 'INSUFFICIENT_DATA' and
            state['scored']['replay'] == 'MATCH', 'EXTRA_AUDIT')
    verify_files(experiment/'issued', state['issued']['files'])
    verify_files(experiment/'results', state['scored']['files'])
    frames = {name: pd.read_parquet(experiment/'results'/(name+'.parquet')) for name in NAMES}
    audit(frames)
    return state, frames


def payload(state, data):
    def records(df):
        return json.loads(df.to_json(orient='records', date_format='iso', double_precision=14))
    def paths(df):
        values = {}
        for (h, code), f in df.groupby(['horizon', 'id'], sort=False):
            f = f.sort_values('date')
            require(list(f.date.dt.strftime('%Y-%m-%d')) == data['inventory'].session.tolist(), 'DATE_ORDER')
            part = f[['eligible', 'actual', 'score', 'correct']].copy()
            if 'target' in f:
                part = f[['eligible', 'actual', 'score', 'correct', 'target', 'previous', 'level']]
            a = values.setdefault(h, {})
            a[code] = json.loads(part.to_json(orient='values', double_precision=14))
        return values
    tags = {k: v['title'] for k, v in CATALOG.items()}
    tags.update(TITLES)
    tags.update(UP='Zawsze wzrost', OPEN_RATIO='Proporcja pierwszej godziny',
                OPEN_LOGIT='Logit z dwóch zmiennych', XGB_NO_EOD='XGB bez danych zewnętrznych')
    charts = paths(data['forecasts'])
    charts.update(paths(data['price_dates']))
    charts['I60'].update(paths(data['control_dates'])['I60'])
    require(len(charts) == 8 and len(data['inventory']) == 17, 'LATER_REPORT_DATES')
    summary = {k: records(data[k]) for k in ('paired', 'inventory', 'overlap', 'directions', 'levels', 'price')}
    return dict(**summary, paths=charts, titles=tags, fresh=state['scored']['fresh_pairs'],
                checks=sum(f['comparisons'] for f in state['issued']['checks'].values()))


def render(p):
    template = Path(__file__).with_name('later.html').read_text(encoding='utf-8')
    require(template.count('__EXTRA_DATA__') == 1 and "connect-src 'none'" in template, 'LOCAL_TEMPLATE')
    raw = json.dumps(p, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return template.replace('__EXTRA_DATA__', raw.replace('<', r'\u003c').replace('>', r'\u003e'))


def deliver(experiment, output):
    state, data = verified(experiment)
    page = render(payload(state, data))
    require(experiment.resolve() not in output.resolve().parents, 'OUTPUT_OUTSIDE_EXPERIMENT')
    output.mkdir(parents=True, exist_ok=False)
    (output/'US500_Grudzien.html').write_text(page, encoding='utf-8')
    for name in NAMES:
        csv(data[name], output/('Grudzien_'+NAMES[name]+'.csv'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('experiment', type=Path)
    cli.add_argument('output', type=Path)
    deliver(**vars(cli.parse_args()))

