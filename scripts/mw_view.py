"""Self-contained Polish report for the fixed base study and its separately sealed extension."""
from pathlib import Path
import argparse
import base64
import tempfile
import numpy as np
import pandas as pd

from scripts.fixed_experiment import PERIODS, period_masks, hashes
from scripts.fixed_view import (view_inputs, table, periodic, pl, render, leaderboard_data, VIEW_FIELDS,
                                CASH_FIELDS)
from scripts.history_comparison import encode_signs, decode_signs
from scripts.mw_study import confirm, TARGETS, IDS, TITLES, GROUPS, PROTOCOL
from us500.core import read, digest, save, now, require
from us500.lock import verify_files
from us500.metrics import direction

KEYS = {key: 'mw_'+key for key in TARGETS}
MAIN = 'US500_Markow_i_falki.html'


def family_catalogue():
    groups = {'M': 'Łańcuchy Markowa', 'W': 'Transformaty falkowe', 'X': 'Markow × falki'}
    return pd.DataFrame([dict(id=k, title=TITLES[k], family=groups[k[0]], group=GROUPS[k[0]],
                              algo='HMM' if k[:1] == 'M' and int(k[1:]) >= 13 else 'MW-'+k,
                              window=0, step=0, series='MW') for k in IDS])


def append_accounts(doc, base, extra):
    """Match the original cash module. Preserve every individual book to one grosz."""
    cash = doc['finance']
    old = pd.read_parquet(base/'accounts/all.parquet')
    add = pd.read_parquet(extra/'accounts.parquet')
    joint = pd.concat([old, add], ignore_index=True)
    require(not joint.duplicated(['period', 'case', 'id']).any(), 'ACCOUNT_ID')
    for scenario in ('base', 'stress'):
        fields = CASH_FIELDS if scenario == 'base' else cash[scenario]['both']['columns']
        cash[scenario] = periodic(joint.loc[joint.case == scenario], fields)
    ledger = pd.read_parquet(extra/'books_base.parquet')
    curves = ledger.pivot(columns='canonical', values='equity')[IDS]
    require(list(curves.index.strftime('%Y-%m-%d')) == doc['dates'] and curves.notna().all().all(), 'NAV_DATES')
    paths = cash['paths']
    require(not set(IDS).intersection(paths['ids']), 'PATH_ID')
    cents = np.rint(curves.to_numpy().T*100).astype('int64')
    delta = np.diff(cents, axis=1, prepend=5000000)
    require(np.max(np.abs(delta)) < 2**31, 'NAV_OVERFLOW')
    decoded = base64.b64decode(paths['values'], validate=True)+delta.astype('<i4').tobytes()
    paths['values'] = base64.b64encode(decoded).decode('ascii')
    paths['ids'] += IDS
    cash['ids'].update({k: k for k in IDS})
    x = np.frombuffer(decoded, dtype='<i4').reshape(len(paths['ids']), -1)
    np.testing.assert_array_equal(x[-len(IDS):].cumsum(axis=1)+5000000, cents)
    return joint


def compare_panels(doc, base, dest, results, y, financial, output):
    spec = pd.read_parquet(base/'scores/specs_full.parquet').reset_index()
    spec = pd.concat([spec, family_catalogue()], ignore_index=True)
    require(spec.id.is_unique, 'ID_COLLISION')
    doc['specs']['expanded'] = table(spec, ['id', 'title', 'algo', 'family', 'group', 'window'])
    for k in TARGETS:
        pm = pd.read_parquet(dest/'predictions'/(k+'.parquet'))
        base_p = pd.read_parquet(base/'predictions'/(k+'.parquet'))
        p = pd.concat([base_p, pm], axis=1)
        require(p.index.equals(y.index) and list(p) == list(spec.id), 'MERGE_ORDER')
        raw = direction(p.values)
        encoded = encode_signs(raw)
        np.testing.assert_equal(decode_signs(encoded, len(y)), raw)
        previous = pd.read_parquet(base/'scores'/(k+'.parquet'))
        added = results[results.horizon == k]
        scores = pd.concat([previous, added], ignore_index=True)
        scores['p_adjusted'] = (scores.p_joint*PROTOCOL['family_size']).clip(upper=1.)
        scores['rank'] = scores.groupby('period').hits.rank(ascending=False, method='min').astype(int)
        scores['confirmed'] = (scores.p_adjusted < .05) & (
            scores[['lo_'+z for z in ('UP', 'HIST', 'A5')]].min(axis=1) > 0)
        truth = doc['panels'][k]['truth']
        choice = doc['mw']['choices'][k]['choice']
        payload = dict(chosen=choice, meta={}, ids='expanded', truth=truth, signs=encoded,
                       ranks=periodic(scores, VIEW_FIELDS+['coverage', 'abstain']))
        for period, mask in period_masks(y.index).items():
            part = scores.loc[scores.period == period].copy()
            valid = mask & y[truth].notna().values
            v = y[truth].values[valid]
            actual = ((raw[valid] == v[:, None]) & (v[:, None] != 0)).sum(0)
            require(list(part.id) == list(p), 'SCORE_ORDER')
            np.testing.assert_array_equal(part.hits.values, actual)
            ties = sorted(part.id[part['rank'] == 1].tolist())
            original = doc['panels'][k]['chosen']
            payload['meta'][period] = dict(
                chosen=choice, old_choice=original, best=ties[0], ties=ties, scheduled=int(mask.sum()),
                models=len(p.columns), n=len(v), required=int(part.required.iloc[0]),
                hits75=int((part.hits >= part.required).sum()), confirmed=int(part.confirmed.sum()),
                distinct=len(np.unique(raw[valid].T, axis=0)), better_up=int((part.delta_UP > 0).sum()),
                better_a5=int((part.delta_A5 > 0).sum()))
        doc['panels'][KEYS[k]] = payload
        merged = leaderboard_data(scores, spec, financial if k == 'full' else None)
        merged['badanie'] = np.where(merged.id.isin(IDS), 'MW', 'BAZA')
        merged['wybrany_w_rodzinie_MW'] = merged.id.isin(doc['mw']['choices'][k]['by_family'].values())
        merged['pula_korekty'] = PROTOCOL['family_size']
        pl(merged, output/('porownanie_'+k+'.csv'))


def extension(doc, base, dest, output):
    choices = confirm(base, dest)
    results = dest/'results'
    record = read(dest/'scored.json')
    verify_files(results, record['files'])
    require(record['sealed'] == digest(dest/'frozen.json'), 'RESULT_CONTRACT')
    verify_files(dest/'sensitivity', read(dest/'sensitivity.json')['files'])
    require(read(dest/'sensitivity/plan.json')['baseline'] == digest(dest/'scored.json'), 'DIAGNOSTIC_LINK')
    truth = pd.read_parquet(base/'independent.parquet')
    stats = pd.read_parquet(results/'scores.parquet')
    alt = pd.read_parquet(dest/'sensitivity/alternative.parquet')
    families = pd.read_parquet(results/'families.parquet')
    controls = pd.read_parquet(results/'controls.parquet')
    evidence = read(results/'evidence.json')
    weeks = pd.read_parquet(results/'weekly.parquet')
    books = pd.read_parquet(results/'books_base.parquet')
    portfolio = pd.read_parquet(results/'accounts.parquet')
    coverage = pd.read_csv(dest/'predictions/coverage.csv')
    pl(coverage, output/'MW_jakosc.csv')
    pl(pd.read_csv(dest/'predictions/clock.csv'), output/'MW_granice.csv')
    z = stats.merge(alt[['id', 'period', 'horizon', 'threshold', 'accuracy', 'hits', 'balanced', 'recall_up',
                          'recall_down', 'strict_n', 'strict_base_hits', 'strict_base_a5_hits', 'changed']],
                    on=['id', 'period', 'horizon'], suffixes=('', '_alt'), validate='one_to_one')
    for t, name in [(stats, 'wyniki'), (families, 'rodziny'), (controls, 'kontrole'),
                    (alt, 'prog_dodatkowy'), (portfolio, 'rachunki'), (weeks, 'tygodnie')]:
        pl(t, output/('MW_'+name+'.csv'))
    pl(books, output/'MW_ksiegi.csv', True)
    panels = []
    for k in TARGETS:
        v = pd.read_parquet(dest/'predictions'/(k+'.parquet'))
        signed = pd.DataFrame(direction(v.values), index=v.index, columns=v.columns)
        signed.insert(0, 'realizacja', truth['oc' if k == 'full' else k])
        signed.insert(0, 'horyzont', k)
        panels.append(signed)
    pl(pd.concat(panels).rename_axis('data'), output/'MW_kierunki.csv', True)
    doc['mw'] = dict(choices=choices, families=table(families), score=table(z), week=table(weeks),
                     summary=evidence, info=GROUPS, sizes=KEYS, ids=IDS, coverage=table(coverage),
                     correction=PROTOCOL['family_size'], audit=read(results/'database_audit.json'),
                     replay=read(dest/'replay.json')['checks'], hash=digest(dest/'frozen.json'),
                     frozen=read(dest/'frozen.json')['utc'], opened=read(dest/'opened.json')['utc'])
    financial = append_accounts(doc, base, results)
    compare_panels(doc, base, dest, stats, truth, financial, output)
    return doc



def template():
    html = Path(__file__).with_name('fixed.html').read_text(encoding='utf-8')
    js = Path(__file__).with_name('mw_ui.js').read_text(encoding='utf-8')
    require(html.count('/*__STUDY_EXTENSION__*/') == 1 and '</script' not in js.lower(), 'MW_TEMPLATE')
    return html.replace('/*__STUDY_EXTENSION__*/', js)


def run(base, dest, output):
    output.mkdir(exist_ok=False, parents=True)
    doc = extension(view_inputs(base, output), base, dest, output)
    save(output/'summary.json', doc['results'])
    save(output/'MW_podsumowanie.json', dict(selection=doc['mw']['choices'], report=doc['mw']['summary'],
         joint={k: doc['panels'][KEYS[k]]['meta'] for k in TARGETS}))
    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp)/'preview.html'
        file.write_text(template(), encoding='utf-8')
        size, packed = render(doc, file, output/MAIN)
    here = Path(__file__).parent
    files = ('fixed.html', 'fixed_view.py', 'mw_view.py', 'mw_ui.js')
    save(output/'delivery.json', dict(utc=now(), lock=doc['fingerprint'], extension=doc['mw']['hash'],
         source={f: digest(here/f) for f in files}, raw=size, packed=packed, files=hashes(output)))
    print('MW_DASHBOARD', size, packed, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    cli.add_argument('extension', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    run(args.base, args.extension, args.output)

