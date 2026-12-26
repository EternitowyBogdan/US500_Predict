"""Synthetic fixtures only. No observation from a historical study is needed."""
import base64
import csv
import gzip
import json
from pathlib import Path
import re
import pytest

from scripts import research_hub as hub


@pytest.mark.parametrize('bad', [
    (-1, 0, 3), (4, 3, 5), (1, 5, 3), (0, 0, 0), (False, 1, 5), (1, 2.5, 3)])
def test_bad_denominator(bad):
    with pytest.raises(ValueError, match='HIT_COUNTS'):
        hub.bounds(*bad)


def test_no_observations_is_not_a_zero_score():
    result = hub.bounds(0, 0, 7)
    assert result['accuracy'] is None and result['required_valid'] is None
    assert (result['known'], result['ceiling']) == (0., 1.)
    assert result['required'] == 6


def test_limits_keep_original_hits_and_round_target_up():
    z = hub.bounds(6, 8, 11)
    assert z['accuracy'] == .75 and z['known'] == 6/11 and z['ceiling'] == 9/11
    assert z['required'] == 9 and z['required_valid'] == 6
    assert z['missing'] == 3
    assert hub.bounds(7, 9, 9)['known'] == hub.bounds(7, 9, 9)['ceiling']


def sample():
    return [dict(id=k, n=4, plan=5, hits=int(v), accuracy=str(v/4).replace('.', ','),
                 balanced='' if v == 0 else str(v/4)) for k, v in [('Z', 2), ('C', 0), ('Y', 3), ('D', 3)]]


def classify(rows):
    return hub.classify(rows, 'Z', 'Y', 'C', ('n', 'plan', 'hits', 'accuracy', 'balanced'))


def test_best_is_descriptive_and_never_used_for_selection():
    r = classify(sample())
    assert r['chosen']['id'] == 'Z' and r['other']['id'] == 'Y'
    assert r['ties'] == ['D', 'Y'] and r['best']['accuracy'] == .75
    assert r['reference']['accuracy'] == 0 and r['reference']['balanced'] is None


def test_summary_preserves_accuracy_scale_of_rv2_export(monkeypatch):
    monkeypatch.setattr(hub, 'RV', ('D1',))
    selection = {'D1': {'direction': 'old'}}
    study = dict(locked=['seal'], primary=selection, extra={'D1': {'direction': 'new'}})
    first = dict(frozen='seal', choices=selection)
    ids = ['old', 'new', 'R2_BASE'] + [f'S{i}' for i in range(210)]
    rows = [dict(horizon='D1', period=p, id=k, direction_original=str(k == 'old'),
                 direction_extended=str(k == 'new'), n='10', scheduled='12', hits='8',
                 accuracy='0,8', balanced='0,77', error_infer='True',
                 error_lo='0,61', error_hi='0,92') for p in hub.PERIODS for k in ids]
    r = hub.summarize_rv(rows, study, first)
    assert r['both']['D1']['chosen']['interval'] == [.61, .92]
    assert 'interval' not in r['2025']['D1']['chosen']
    rows[0]['error_infer'] = 'False'
    assert 'interval' not in hub.summarize_rv(rows, study, first)['both']['D1']['chosen']
    rows[0].update(error_infer='True', error_hi='0,35')
    with pytest.raises(ValueError, match='ACCURACY_INTERVAL'):
        hub.summarize_rv(rows, study, first)


def test_extra_hour_uses_matched_control_dates_not_the_original_sample_size():
    summary = [dict(horizon='I60', id='XGB', n=7, hits=5, selected=True)]
    pair = dict(id='OPEN_RATIO', n=5, xgb_hits=3, other_hits=4)
    test = hub.later_control(summary, [pair], 'XGB')
    assert (test['n'], test['hits'], test['common'], test['primary'], test['control']) == (7, 5, 5, 3, 4)
    with pytest.raises(ValueError, match='LATE_PAIR'):
        hub.later_control(summary, [dict(pair, xgb_hits=2)], 'XGB')
    with pytest.raises(ValueError, match='LATE_SELECTION'):
        hub.later_control(summary, [pair], 'DIFFERENT')


def test_extra_hour_accepts_unavailable_without_division_by_zero():
    summary = [dict(horizon='I60', id='XGB', n=0, hits=0, selected=True)]
    pair = [dict(id='OPEN_RATIO', n=0, xgb_hits=0, other_hits=0)]
    assert hub.later_control(summary, pair, 'XGB')['n'] == 0


@pytest.mark.parametrize('col,value', [
    ('n', 3), ('plan', 7), ('hits', '0,5'), ('accuracy', '0,25'), ('balanced', 'NaN'),
    ('id', '=sum(A1)'), ('id', 'C'), ('id', '<script>')])
def test_unfair_or_unsafe_input_is_rejected(col, value):
    data = sample()
    data[0][col] = value
    with pytest.raises(ValueError):
        classify(data)


def test_round_trip_embedded_html_without_external_files():
    template = Path(hub.__file__).with_name('research_hub.html').read_text(encoding='utf-8')
    pages = {k: ("<!doctype html><meta content=\"connect-src 'none'; form-action 'none'\">"+k+
                 '<script>const text="żółć";</script>').encode() for k in hub.PAGES}
    hostile = dict(title='</script><script>window.bad=true</script>&')
    html = hub.combine(template, hostile, pages)
    assert 'sandbox="allow-scripts allow-downloads"' in html
    assert 'allow-same-origin' not in html and '__HUB_' not in html
    assert 'http://' not in html and 'https://' not in html and 'fetch(' not in html
    assert hostile['title'] not in html
    assert json.loads(re.search('id="study">(.*?)</script>', html).group(1)) == hostile
    for k, v in pages.items():
        packed = re.search('id="file-'+k+'">(.*?)</script>', html).group(1)
        assert gzip.decompress(base64.b64decode(packed, validate=True)) == v
    pages.pop('base')
    with pytest.raises(ValueError, match='TEMPLATE'):
        hub.combine(template, {}, pages)
    with pytest.raises(ValueError, match='LOCAL_PAGES_ONLY'):
        hub.pack(b'<!doctype html>missing restrictions')


def test_mixed_studies_or_mutation_blocked(tmp_path):
    base = dict(lock='x')
    price = dict(extension='q', lock='x')
    rv = dict(frozen='s')
    seals = dict(price='q', base='x', rv='s')
    hub.match_locks(seals, base, price, rv)
    for k in seals:
        with pytest.raises(ValueError, match='DIFFERENT_RUNS'):
            hub.match_locks({**seals, k: 'other'}, base, price, rv)
    f = tmp_path/'demo.csv'
    f.write_bytes(b'a')
    hashes = {f.name: hub.digest(f)}
    assert hub.checked(tmp_path, hashes, f.name) == f
    f.write_bytes(b'b')
    with pytest.raises(ValueError, match='REPORT_CHANGED'):
        hub.checked(tmp_path, hashes, f.name)
    with pytest.raises(ValueError, match='NOT_LISTED'):
        hub.checked(tmp_path, {'../demo.csv': 'a'}, '../demo.csv')


def book_data():
    dates = ['2024-12-31', '2025-01-02', '2026-01-02']
    curve = [dict(data=d, SPY_NAV_TR=x) for d, x in zip(dates, [100, 120, 108])]
    records = [dict(date=dates[1], opening=100, equity=105, net=5),
               dict(date=dates[2], opening=105, equity=84, net=-21)]
    accounts = []
    for per, start, end, a, b, money, capital in [
            ('both', 0, 2, -.16, .08, 100, 84), ('2025', 0, 1, .05, .2, 100, 105),
            ('2026', 1, 2, -.2, -.1, 105, 84)]:
        for case in ('base', 'stress'):
            accounts.append(dict(period=per, start=dates[start], end=dates[end], sessions=end-start,
                                 ret=a, reference=b, opening=money, balance=capital, case=case, costs=0.,
                                 maxdd=0., exposure=.25, pnl=capital-money))
    return curve, records, accounts


def test_calendar_matches_the_two_books_and_years_compound():
    result = hub.equity(*book_data())
    stats = result['periods']
    assert stats['both']['ret'] == pytest.approx((1+stats['2025']['ret'])*(1+stats['2026']['ret'])-1)
    assert result['strategy'] == [100, 105, 84] and result['reference'] == [100, 120, 108]
    assert stats['2026']['start'] == 1


@pytest.mark.parametrize('group,i,key,x', [
    (0, 0, 'SPY_NAV_TR', 99), (0, 1, 'data', '2025-01-03'), (0, 2, 'SPY_NAV_TR', 107),
    (1, 0, 'net', 2), (1, 1, 'opening', 101), (2, 0, 'ret', .02), (2, 1, 'end', '2025-01-02')])
def test_reconciliation_of_portfolio_and_time_basis(group, i, key, x):
    parts = book_data()
    parts[group][i][key] = x
    with pytest.raises(ValueError):
        hub.equity(*parts)


def test_all_roles_exported_without_imputation_or_overwrite(tmp_path):
    data = {k: {p: {'H': classify(sample())} for p in hub.PERIODS} for k in ('rv', 'price')}
    dest = tmp_path/'test.csv'
    hub.export_table(data, dest)
    with dest.open(encoding='utf-8-sig') as f:
        data = csv.DictReader(f, delimiter=';')
        rows = list(data)
    template = Path(hub.__file__).with_name('research_hub.html').read_text(encoding='utf-8')
    columns = re.search(r'const columns=\[(.*?)\];', template).group(1).replace("'", '').split(',')
    assert data.fieldnames == ['period', 'task', 'horizon', 'role', *columns]
    assert len(rows) == 24 and rows[2]['balanced'] == 'N/A'
    assert (rows[0]['n'], rows[0]['plan'], rows[0]['accuracy']) == ('4', '5', '0,5')
    with pytest.raises(FileExistsError):
        hub.export_table(data, dest)
