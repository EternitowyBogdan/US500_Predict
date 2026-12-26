"""Synthetic checks of report arithmetic, controls and reproducible offline use."""
import base64
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts.vol_catalog import catalogue
from scripts.vol_diag import contrast, open_rules, phase_table, check_scores
from scripts.vol_pipeline import commands
from scripts.vol_spec import CATALOG, LEVEL, SIGN
from scripts.vol_view import frame_json, render, serialize, comparison_table
from us500.core import digest, save


def test_catalog_is_typed_not_a_training_count():
    frame = catalogue()
    assert frame.no.tolist() == [f'{n:03}' for n in range(1, 251)]
    assert frame.name.is_unique
    assert len(frame.family.unique()) == 13
    assert all(set(s.split()) <= set(CATALOG) for s in frame.ids)
    assert frame.loc[frame.no.isin(['166', '190']), 'status'].eq('GATED').all()
    assert frame.loc[frame.status == 'DATA_BLOCKED', 'ids'].eq('').all()
    assert len(SIGN) == 164 and len(LEVEL) == 148


def test_embedded_report_remains_offline_and_no_html_injection():
    doc = {'value': 'średnia </script><script>window.alert(1)</script>', 'x': None}
    encoded = serialize(doc)
    assert json.loads(gzip.decompress(base64.b64decode(encoded)).decode()) == doc
    report = render(doc)
    assert "connect-src 'none'" in report and "default-src 'none'" in report
    assert 'window.alert' not in report and '__VOL_' not in report
    assert report.count(encoded) == 1
    assert 'script src=' not in report and 'fetch(' not in report


def test_chart_preserves_missing_values():
    d = pd.DataFrame({'a': [1., np.nan, 0.], 'b': [None, 'ż', '<']})
    a = frame_json(d)
    assert a['data'] == [[1., None], [None, 'ż'], [0., '<']]
    assert a['columns'] == ['a', 'b']


def test_all_phases_have_calendar_offsets_even_with_a_gap():
    frame = pd.DataFrame({'eligible': [True, False, True, True, True, True, False, True]})
    hit = pd.Series([1., np.nan, 1., 0., 0., 1., np.nan, 1.])
    result = phase_table(frame, hit, 2)
    assert [x['n'] for x in result] == [2, 1, 1, 2]
    assert [x['hits'] for x in result] == [1, 1, 1, 1]
    assert all(x['step'] == 4 for x in result)


def test_paired_differences_count_missing_open_as_unavailable():
    idx = pd.bdate_range('2025-01-02', periods=60)
    t = pd.DataFrame({'actual': np.arange(len(idx)) % 2, 'eligible': True, 'complete': True}, index=idx)
    base = t.actual.astype(float)
    ref = pd.DataFrame({'op': base.copy()})
    ref.iloc[0, 0] = np.nan
    ref.iloc[2, 0] = 1.
    t.loc[idx[5], 'eligible'] = False
    r = contrast(base, ref, t, 1)[0]
    assert r['n'] == 58 and r['base_hits'] == 58 and r['hits'] == 57
    assert r['delta'] == pytest.approx(1/58) and r['won'] == 1 and r['lost'] == 0


def test_opening_rules_exclude_immature_label_and_missing_interval():
    idx = pd.bdate_range('2024-08-01', periods=100)
    train = idx[:96]
    op = pd.Series(1.+np.arange(len(idx)) % 5, index=idx)
    y = pd.DataFrame({'issue': train, 'end': train+pd.Timedelta(hours=1),
                      'eligible': True, 'complete': True, 'observed': 1., 'previous': 4.5,
                      'target': op[train]*2., 'actual': (op[train]*2. > 4.5).astype(float)}, index=train)
    prev = pd.Series(3., index=idx[96:])
    op.iloc[-1] = np.nan
    r, meta = open_rules(op, y, prev)
    assert r.OPEN_RATIO.iloc[:3].to_list() == [1., 1., 1.]
    assert r.iloc[-1].isna().all()
    assert meta['multiplier'] == 2.
    y.loc[train[-1], ['target', 'actual', 'eligible']] = [1.e6, 1., False]
    pd.testing.assert_frame_equal(r, open_rules(op, y, prev)[0])


def test_summary_ci_reverses_error_limits_and_respects_support():
    ids = ['C', 'D']
    d = pd.DataFrame(dict(horizon='D1', id=ids, n=20, scheduled=25, calendar_coverage=.8,
                     selected=[True, False], hits=[14, 15], accuracy=[.7, .75], balanced=.6,
                     prevalence=.5, mcc=.2, f1=.6, auc=.6, brier=.2, ece=.05, rank=[2, 1], period='both'))
    l = pd.DataFrame(dict(horizon='D1', id=['C'], selected=True, qlike=.2, mae_log=.3, rmse_log=.4,
                     r2_train=.2, r2_har=.1, pinball=.3, interval_hit=.8, gain_har=.2, rank=1, period='both'))
    h = pd.DataFrame(dict(horizon='D1', id=['C', 'D', 'C'], metric=['error', 'error', 'qlike'],
                     infer=[True, False, True], lo=.15, hi=.42, holm=.8, advantage=False))
    c = pd.DataFrame(dict(id=ids, title=['a','b'], group='fixture'))
    r = comparison_table(dict(directions=d, levels=l, hypotheses=h, cards=c)).set_index('id')
    assert r.loc['C', 'accuracy_lo'] == pytest.approx(.58)
    assert r.loc['C', 'accuracy_hi'] == pytest.approx(.85)
    assert r.loc['C', 'qlike_lo'] == pytest.approx(.15)
    assert np.isnan(r.loc['D', 'accuracy_hi']) and np.isnan(r.loc['D', 'qlike'])


def test_reports_reject_changed_scores(tmp_path):
    p = tmp_path
    f = p/'results/table.txt'
    f.parent.mkdir()
    f.write_text('table')
    save(p/'frozen.json', dict(utc='1', selection={}))
    save(p/'issued.json', dict(utc='2'))
    save(p/'scored.json', dict(utc='3', frozen=digest(p/'frozen.json'),
         issued=digest(p/'issued.json'), files={f.name: digest(f)}))
    assert check_scores(p) == {}
    f.write_text('changed')
    with pytest.raises(ValueError, match='HASH_MISMATCH'):
        check_scores(p)


def sources(inputs):
    (inputs/'quotes').mkdir(parents=True)
    (inputs/'rv').mkdir()
    for name in ('learn.csv', 'blind.csv', 'provenance.json'):
        (inputs/'rv'/name).touch()


def test_pipeline_fails_closed_for_missing_private_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        commands(tmp_path/'inputs', tmp_path/'e', tmp_path/'out')


def test_pipeline_freezes_before_opening_and_never_uses_results_as_parameters(tmp_path):
    inputs=tmp_path/'local inputs'
    sources(inputs)
    steps=commands(inputs, tmp_path/'exp', tmp_path/'out', 2)
    assert [n for n, _ in steps] == ['vol_sources', 'vol_study', 'vol_study', 'vol_study',
                                     'vol_evaluate', 'vol_diag', 'vol_view']
    assert [x[0] for _, x in steps[1:4]] == ['train', 'freeze', 'predict']
    assert str(inputs.resolve()) in steps[1][1]
    assert '--jobs' in steps[3][1] and steps[3][1][-1] == '2'
    assert all('http' not in str(a) for _, opts in steps for a in opts)


@pytest.mark.parametrize('bad', ['inputs/run', 'inputs', 'out', 'out/subdir'])
def test_pipeline_does_not_replace_or_embed_outputs(tmp_path, bad):
    inputs = tmp_path/'inputs'
    sources(inputs)
    with pytest.raises(FileExistsError):
        commands(inputs, tmp_path/bad, tmp_path/'out')


def test_windows_setup_has_all_packages_and_no_external_execution():
    root = Path(__file__).resolve().parents[1]
    install = (root/'01_INSTALUJ.cmd').read_text(encoding='ascii')
    run = (root/'07_ZMIENNOSC.cmd').read_text(encoding='ascii')
    assert '--require-hashes' in install and 'windows-rv.lock' in install and '--no-index' in install
    assert 'scripts.vol_pipeline' in run and 'scripts.integrity' in run
    assert 'http' not in run and 'http' not in install


def test_offline_windows_install_pins_plotting_dependencies_and_checks_metadata():
    import re
    root = Path(__file__).resolve().parents[1]
    script = (root/'01_INSTALUJ.cmd').read_text(encoding='ascii')
    command = next(line for line in script.splitlines() if ' -m pip install ' in line)
    assert '--require-hashes' in command and '--only-binary=:all:' in command
    assert script.index(command) < script.index(' -m pip check || goto error') < script.index(' -m pytest ')
    locked = set()
    for path in ('windows.lock', 'windows-research.lock', 'windows-rv.lock'):
        assert '-r ' + path in command
        for line in (root/path).read_text(encoding='ascii').splitlines():
            if not line or line.startswith('#'):
                continue
            match = re.fullmatch(r'([\w.-]+)==[A-Za-z0-9._+-]+ --hash=sha256:[0-9a-f]{64}', line)
            assert match, line
            name = re.sub('[-_.]+', '-', match[1]).lower()
            assert name not in locked
            locked.add(name)
    assert {'catboost', 'matplotlib', 'graphviz', 'plotly', 'contourpy', 'cycler', 'kiwisolver',
            'narwhals', 'pillow', 'fonttools', 'pyparsing'} <= locked

