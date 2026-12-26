"""Public tests use constructed inputs only. No local data directory is required."""
from __future__ import annotations

import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from scripts import shadow_compute as compute, shadow_dashboard as dashboard
from scripts import shadow_guard as guard, shadow_ledger as ledger, shadow_live as live
from scripts.shadow_seed import RISKS, ROSTER
from us500.core import ROOT, ONE, read, schedule, save


def forecasts():
    df = pd.DataFrame({
        'input_ready': [True, True, True, False, True, True],
        'first_mark': [100.] * 6,
        'first_spread': [1.] * 6,
        'previous': [.2] * 6,
        'target': [.4, .11, np.nan, .1, .2, .5],
        'common': [True, True, False, True, True, True],
        'complete': [True, False, False, False, True, True],
        'XGB_variance': [.31] * 6,
        'R2_BASE_variance': [.17] * 6,
        'XGB': [.75, .3, .9, .8, .4, .66],
        'R2_BASE': [.4, .15, .55, .4, .55, .73],
        'OPEN_RATIO': [0., 1., 1., 0., 0., 1.]
    })
    df['actual'] = (df.target > df.previous).astype(float).where(df.common)
    for k in RISKS:
        df[k+'_ok'] = df[k].ge(.5).eq(df.actual).astype(float).where(df.common)
    return df


def test_prospective_filter_distinguishes_valid_input_from_missing_outcome():
    df = forecasts()
    frozen = df.copy(deep=True)
    gate, mask, scores, pairs = dashboard.operational_volatility(df)
    pd.testing.assert_frame_equal(df, frozen)
    assert gate.tolist() == [True, True, True, False, True, True]
    assert mask.tolist() == [True, True, False, False, True, True]
    assert (scores.n == 4).all() and (pairs.n == 4).all()
    assert scores.hits.tolist() == [4, 2, 2]
    assert (scores.scope == 'shadow').all()
    assert np.isfinite(scores.qlike[:2]).all()
    assert (pairs.xgb_only == 2).all() and (pairs.control_only == 0).all()


def test_no_foreknowledge_of_missing_second_hour_or_complete_flag():
    df = forecasts()
    before = dashboard.operational_volatility(df)
    df['complete'] = ~df.complete
    df.loc[2, ['target', 'actual', 'common']] = [.16, 0., True]
    for k in RISKS:
        df.loc[2, k+'_ok'] = 0.
    after = dashboard.operational_volatility(df)
    pd.testing.assert_series_equal(before[0], after[0])
    assert not before[1].iloc[2] and after[1].iloc[2]
    assert after[2].hits.tolist() == before[2].hits.tolist()


@pytest.mark.parametrize('bad', ['NO_INPUT', 'LATE', 'TOO_WIDE'])
def test_i60_entry_block_excludes_a_case_even_with_perfect_labels(bad):
    df = forecasts()
    if bad == 'LATE':
        df.loc[0, 'first_mark'] = np.nan
    elif bad == 'NO_INPUT':
        df.loc[0, 'input_ready'] = False
    else:
        df.loc[0, 'first_spread'] = 1.e6
    g, mask, scores, _ = dashboard.operational_volatility(df)
    assert not g.iloc[0] and not mask.iloc[0]
    assert (scores.n == 3).all()


def test_missing_external_data_does_not_create_xgb_input(monkeypatch):
    when = pd.Timestamp('2026-03-16')
    cal = schedule(when, when)
    issue = cal.open.iloc[0]+60*ONE
    rec = dict(first_m1=True, previous_m1=True, first_rv=.24, previous=.17,
               first_mark=120., first_open=121., first_spread=1., rv_trained=issue-7*24*60*ONE,
               rv_train_n=350, issue=issue, eligible=False, target=np.nan,
               asof_cboe=pd.NaT, vix_eod=np.nan, input_ready=False, XGB=.99, XGB_variance=.31,
               R2_BASE=.47, R2_BASE_variance=.12, OPEN_RATIO=0., multiplier=.5)
    frame = pd.DataFrame([rec], index=cal.index)
    snap = SimpleNamespace(latest=issue, available=issue, source='TEST', tag='fixture')
    monkeypatch.setattr(compute, 'rv_context', lambda *_: (None, frame))
    event = compute.intraday(when, snap, {})
    out = event['predictions']
    assert event['decision'] == guard.DECISION and event['orders'] == 0
    assert out['XGB'] == compute.absent('MISSING_EOD')
    assert out['F6'] == compute.absent('MISSING_ST19_PAIR')
    for k in ('R2_BASE', 'OPEN_RATIO'):
        assert out[k]['status'] == 'FORECAST'
        assert out[k]['direction'] == -1 and out[k]['value'] == .12


def test_offline_snapshot_rejects_foreign_or_replay_records(monkeypatch):
    meta = dict(mode='SHADOW', run='SNAPSHOT', seed='seed', code='code', decision='NO_TRADE', orders=0)
    init = dict(data=dict(roster=list(ROSTER), scope='SHADOW', orders=0, seed='seed', code='code'))
    monkeypatch.setattr(dashboard, 'checks', lambda *_: ())
    monkeypatch.setattr(dashboard, 'historical', lambda *_: dict(proof=dict(seed='seed')))
    assert dashboard.view(None, meta, {'INIT': init})['status'] == meta
    for field, value in [('orders', 1), ('mode', 'TEST'), ('decision', 'OTHER'), ('code', 'new')]:
        with pytest.raises(ValueError):
            dashboard.view(None, dict(meta, **{field:value}), {'INIT': init})
    with pytest.raises(ValueError, match='VIEW_JOURNAL'):
        dashboard.view(None, meta, {'INIT': init, 'TEST': dict(data=dict(scope='REPLAY', orders=0))})


def test_json_payload_cannot_end_the_script(tmp_path, monkeypatch):
    obj = {'controlled': '</script><img src=x>&'}
    monkeypatch.setattr(dashboard, 'view', lambda *args: obj)
    page = tmp_path/'view.html'
    dashboard.render(tmp_path, page, {}, {})
    txt = page.read_text(encoding='utf-8')
    data = txt.split('<script id="shadow" type="application/json">')[1].split('</script>')[0]
    assert '<' not in data and '&' not in data and json.loads(data) == obj
    dashboard.blocked_view(page, '<bad>')
    failure = page.read_text(encoding='utf-8')
    assert '&lt;bad&gt;' in failure and '<bad>' not in failure and 'BLOCKED' in failure


def test_failure_state_does_not_include_arbitrary_messages(tmp_path):
    w = object.__new__(live.Shadow)
    w.home, w.notice, w.report = tmp_path, None, tmp_path
    save(tmp_path/'state.json', dict(mode='SHADOW', run='RUNNING'))
    ex = ValueError('bad input in C:/unrelated_folder/quotes.csv')
    w.fail_closed(live.clean_reason(ex))
    state = read(tmp_path/'state.json')
    assert state['fault'] == 'ValueError' and state['run'] == 'BLOCKED'
    assert state['orders'] == state['risk_pln'] == 0 and state['decision'] == 'NO_TRADE'
    assert 'unrelated_folder' not in (tmp_path/'SHADOW.html').read_text(encoding='utf-8')


def test_journal_code_and_seed_cannot_be_substituted_on_restart(tmp_path):
    path = tmp_path/'test.sqlite'
    ledger.Journal(path, 'TEST').register('initial', 'alpha')
    ledger.Journal(path, 'TEST').register('initial', 'alpha')
    for seed, code in [('new', 'alpha'), ('initial', 'beta')]:
        with pytest.raises(ValueError, match='CONFLICTING_EVENT'):
            ledger.Journal(path, 'TEST').register(seed, code)
    assert len(ledger.Journal(path, 'TEST').read()) == 1


def test_windows_entrypoints_keep_mutable_state_outside_the_archive():
    for name in ['13_SHADOW.cmd', '14_TEST_F6.cmd', '15_KONTROLA_CZASU.cmd']:
        src = (ROOT/name).read_text(encoding='ascii')
        assert 'scripts.integrity --manifest SHA256.json || goto error' in src
        assert 'PYTHONNOUSERSITE=1' in src
        assert all(k not in src.lower() for k in ['schtasks', 'start /b', 'powershell', 'curl ', 'pip install'])
        if name.startswith('13_'):
            assert 'if not exist "stan\\shadow.sqlite"' in src and 'copy /-Y' in src
            assert 'scripts.shadow_live lab\\seed stan' in src and '--watch' in src
            assert 'if /I "%~2"=="PUBLIC_EOD"' in src
        else:
            assert '--watch' not in src and 'stan\\shadow.sqlite' not in src
