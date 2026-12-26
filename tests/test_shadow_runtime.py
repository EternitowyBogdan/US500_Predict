"""Offline checks for the event loop, release clock and optional public EOD updater."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import re
import urllib.parse
import numpy as np
import pandas as pd
import pytest

from scripts import shadow_live as live, shadow_public as public, shadow_ledger as ledger
from scripts import shadow_compute as compute, shadow_guard as guard
from scripts.shadow_feed import Snapshot, COLUMNS
from scripts.shadow_seed import ROSTER
from us500.core import ROOT, ONE, read, save, schedule

DAY = pd.Timestamp('2026-03-09')
ROW = schedule(DAY, DAY).iloc[0]
DUE = ROW.open - pd.Timedelta(days=1)
CLOSED = pd.Timestamp('2026-03-06 21:10Z')


def empty_snapshot(last, available, tag='fixture'):
    raw = pd.DataFrame([[1, 2, 1, 2, 1, 2, 3, 2, 3, 1]], index=[last-ONE], columns=COLUMNS)
    return Snapshot(raw, None, {}, tag, available, 0, 'TEST')


def create(tmp_path, monkeypatch, clock):
    sample = empty_snapshot(CLOSED, DUE-pd.Timedelta(hours=1))
    w = object.__new__(live.Shadow)
    w.home = tmp_path
    w.stage = tmp_path/'stage'
    w.stage.mkdir()
    w.last = '2026-03-06'
    w.code = 'fixture'
    w.report = None
    w.reader = SimpleNamespace(snapshot=lambda due, at: sample)
    w.journal = ledger.Journal(tmp_path/'test.sqlite', 'TEST')
    w.start = DUE-2*pd.Timedelta(hours=1)
    w.journal.register('seed', 'fixture', at=w.start)
    monkeypatch.setattr(w, 'identity', lambda: 'fixture')
    monkeypatch.setattr(live, 'stamp', lambda: clock[0])
    monkeypatch.setattr(ledger, 'stamp', lambda: clock[0])
    return w, sample


def mocked_prices(day, kind, snap, *_):
    doc = compute.skeleton(day, ROW, kind, snap)
    preds = {k: dict(status='FORECAST', value=2.1, trained=CLOSED-pd.Timedelta(days=1))
             for k in ledger.MODELS[kind]}
    return compute.wrap(doc, preds, 'CLOSED_LAST_ONLY')


def test_future_plan_is_not_an_issue_and_restart_is_idempotent(tmp_path, monkeypatch):
    clock = [DUE-30*ONE]
    w, snap = create(tmp_path, monkeypatch, clock)
    monkeypatch.setattr(compute, 'prices', mocked_prices)
    mark = w.prepare(DAY, 'OPEN24', snap, w.journal.read())
    assert len(w.journal.read()) == 1
    assert mark == w.prepare(DAY, 'OPEN24', snap, w.journal.read())
    assert live.preview_allowed(DAY, ROW, 'OPEN24', clock[0], snap, w.journal.read())
    assert not live.preview_allowed(DAY, ROW, 'CLOSE24', clock[0], snap, w.journal.read())
    assert not w.dispatch(w.journal.read(), clock[0], w.plan(clock[0], w.journal.read()))
    clock[0] = DUE+pd.Timedelta(milliseconds=25)
    monkeypatch.setattr(compute, 'prices', lambda *args: pytest.fail('must use committed state'))
    assert w.dispatch(w.journal.read(), clock[0], w.plan(clock[0], w.journal.read()))
    log = ledger.Journal(tmp_path/'test.sqlite', 'TEST').read()
    assert len(log) == 2
    event = log[ledger.key(DAY, 'OPEN24')]
    assert pd.Timestamp(event['posted']) == clock[0]
    assert event['data']['commitment'] == mark['hash']
    assert event['data']['timing'] == 'WITHIN_GRACE'
    assert live.summary(log)['issued'] == 1
    assert not w.dispatch(log, clock[0], w.plan(clock[0], log))
    assert live.preview_allowed(DAY, ROW, 'CLOSE24', clock[0], snap, log)


def test_wrong_feed_hash_and_changed_stage_are_not_reused(tmp_path, monkeypatch):
    clock = [DUE-ONE]
    w, snap = create(tmp_path, monkeypatch, clock)
    monkeypatch.setattr(compute, 'prices', mocked_prices)
    log = w.journal.read()
    w.prepare(DAY, 'OPEN24', snap, log)
    other = empty_snapshot(CLOSED, snap.available, tag='changed')
    assert w.cached(DAY, 'OPEN24', other, log) is None
    path = w.path(DAY, 'OPEN24')
    record = read(path)
    record['forecast']['predictions']['F6']['value'] = 1.e6
    save(path, record, replace=True)
    with pytest.raises(ValueError, match='STAGE_CONFLICT'):
        w.cached(DAY, 'OPEN24', snap, log)


def test_gap_is_not_back_posted(tmp_path, monkeypatch):
    clock = [DUE+guard.DELAY+ONE]
    w, snap = create(tmp_path, monkeypatch, clock)
    log = w.journal.read()
    assert w.dispatch(log, clock[0], w.plan(clock[0], log))
    log = w.journal.read()
    doc = log[ledger.key(DAY, 'OPEN24')]['data']
    assert doc['state'] == 'BLOCKED' and doc['quality'] == 'MISSED_DEADLINE'
    assert all(v['value'] is None for v in doc['predictions'].values())
    assert live.summary(log)['issued'] == 0


def test_reject_stale_first_hour_even_when_prior_known(tmp_path, monkeypatch):
    clock = [ROW.open+60*ONE]
    w, snap = create(tmp_path, monkeypatch, clock)
    assert compute.intraday(DAY, snap, {})['state'] == 'BLOCKED'
    w.publish(DAY, ROW, 'I60', snap, {})
    doc = w.journal.read()[ledger.key(DAY, 'I60')]['data']
    assert doc['quality'] == 'STALE_QUOTE'
    assert all(k['status'] == 'UNAVAILABLE' for k in doc['predictions'].values())


def test_prior_i60_required_even_if_a_model_can_generate_a_level(monkeypatch):
    seq = pd.DataFrame([dict(status='OK', issued=DUE, xgb_at=CLOSED, xgb_score=.8, xgb_level=.2,
                             last_label=CLOSED-pd.Timedelta(days=1), closing=100., opened=95.,
                             forecast=5., sign=1., n=500, magnitude=5.)])
    monkeypatch.setattr(compute.f6, 'forecasts', lambda *args: seq)
    monkeypatch.setattr(compute, 'example_labels', lambda *args: None)
    a = (DAY, object(), empty_snapshot(CLOSED, DUE), schedule(DAY, DAY), None, None, 'D24')
    assert compute.combined(*a, None)['reason'] == 'UNISSUED_I60_INPUT'
    e = dict(due=CLOSED, predictions={'XGB':dict(status='FORECAST', value=.2, prob_up=.7)})
    assert compute.combined(*a, e)['reason'] == 'XGB_HISTORY_MISMATCH'
    e['predictions']['XGB']['prob_up'] = .8
    assert compute.combined(*a, e)['i60_source'] == 'JOURNAL'


def test_public_input_hosts_and_credentials():
    for url in public.urls(2027).values():
        v = urllib.parse.urlsplit(url)
        assert v.scheme == 'https' and v.hostname in {
            'cdn.cboe.com', 'home.treasury.gov', 'www.bls.gov', 'www.federalreserve.gov'}
        assert not v.username and not v.password and not v.fragment
    with pytest.raises(ValueError):
        public.urls('2026&example=1')
    assert public.NoRedirect().redirect_request() is None


def test_reject_public_future_or_nonpositive_values():
    prev = pd.Timestamp('2026-03-06')
    values = {k: 12. for k in public.v.CBOE}
    values.update({'Y'+k: 2. for k in public.v.RATES})
    values.update({k: prev for k in public.DATE_FIELDS})
    doc = dict(date=str(DAY.date()), values=values, files=public.urls(2026))
    row = public.decode(doc, DAY, prev, values.keys())
    assert row.at[DAY, 'VIX'] == 12.
    with pytest.raises(ValueError):
        public.decode(dict(doc, values={**values, 'asof_CPI': DAY}), DAY, prev, values.keys())
    with pytest.raises(ValueError):
        public.decode(dict(doc, values={**values, 'VIX': -1}), DAY, prev, values.keys())
    with pytest.raises(ValueError):
        public.decode(dict(doc, values={**values, 'asof_cboe': prev-pd.Timedelta(days=1)}),
                      DAY, prev, values.keys())


def test_risk_guard_forecast_only_and_no_remote_dashboard():
    assert len(set(ROSTER)) == 7
    js = (ROOT/'scripts/shadow_ui.js').read_text(encoding='utf-8')
    page = (ROOT/'scripts/shadow_layout.html').read_text(encoding='utf-8')
    assert "connect-src 'none'" in page and 'script src=' not in page.lower()
    assert not re.search(r'fetch\(|WebSocket|XMLHttpRequest|sendBeacon|localStorage', js)
    code = (ROOT/'scripts/AlphaFoundryBars.java').read_text(encoding='utf-8')
    assert 'getEngine(' not in code and 'getAccount(' not in code
    assert 'submitOrder(' not in code and 'getFilesDir()' in code and 'USA500IDXUSD' in code
    assert re.search(r'onAccount\(IAccount account\)\s*\{\s*\}', code)
    assert 'Period.ONE_MIN' in code and 'onBar(' in code
    assert not re.search(r'getenv|http:|https:|Password|setSubscribedInstruments', code)
