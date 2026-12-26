"""Stateless, point-in-time calculations for a single scheduled SHADOW slot."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import shadow_six as six, shadow_f6 as f6, shadow_guard as guard
from scripts.shadow_ledger import MODELS, checksum, key, simple
from scripts.shadow_seed import PRICES, RISKS
from scripts.shadow_metrics import daily
from us500.core import ONE, require, schedule
from us500.history import example_labels

HOUR = 60*ONE
HISTORY = '2020-01-01'


def calendar_for(day):
    cal = schedule(HISTORY, day)
    require(cal.index[-1] == pd.Timestamp(day), 'NOT_AN_XNYS_DAY')
    return cal


def slots(row):
    return {'OPEN24': (row.open-six.DAY, row.open),
            'CLOSE24': (row.close-six.DAY, row.close),
            'I60': (row.open+HOUR, row.open+2*HOUR),
            'HOUR_RESULT': (row.open+2*HOUR, row.open+2*HOUR),
            'DAY_RESULT': (row.close, row.close)}


def skeleton(day, row, kind, snap=None):
    due, target = slots(row)[kind]
    base = dict(date=str(day.date()), kind=kind, due=due, target=target,
                decision=guard.DECISION, orders=0, risk_pln=0)
    if snap is not None:
        require(snap.latest <= due, 'FUTURE_TAPE')
        base.update(last_input=snap.latest, available=snap.available, source=snap.source,
                    snapshot=snap.tag, age_minutes=int((due-snap.latest)/ONE))
    return base


def absent(reason):
    return dict(status='UNAVAILABLE', reason=reason, value=None)


def blocked(day, row, kind, reason, snap=None):
    doc = skeleton(day, row, kind, snap)
    doc.update(state='BLOCKED', quality=reason, predictions={k: absent(reason) for k in MODELS[kind]})
    return simple(doc)


def wrap(doc, predictions, quality):
    require(set(predictions) == set(MODELS[doc['kind']]), 'MODEL_COVERAGE')
    issued = any(p['status'] == 'FORECAST' for p in predictions.values())
    doc.update(predictions=predictions, state='ISSUED' if issued else 'BLOCKED', quality=quality)
    return simple(doc)


def anchor_mid(snap):
    last = snap.tape.iloc[-1]
    return float((last.b_close+last.a_close)/2.)


def joined_price(first, second, day):
    """Use the archived Open prediction, never an updated or actual price."""
    if not first or not second:
        return None
    if first['state'] != 'ISSUED' or second['state'] != 'ISSUED':
        return None
    row = {}
    for leg, name in [(first, 'open'), (second, 'close')]:
        require(leg['kind'] == name.upper()+'24' and leg['date'] == str(day.date()), 'WRONG_PRICE_PAIR')
        z = leg['predictions'][f6.SIGN_SOURCE]
        if z['status'] != 'FORECAST':
            return None
        row.update({f6.SIGN_SOURCE+'_'+name: z['value'], 'origin_'+name: pd.Timestamp(leg['due']),
                    'anchor_'+name: pd.Timestamp(leg['last_input']), 'trained_'+name: pd.Timestamp(z['trained'])})
    return pd.DataFrame([row], index=pd.DatetimeIndex([day], name='date'))


def rv_context(snap, cal):
    """Missing EOD inputs can disable XGB without blocking R2 and OPEN_RATIO."""
    panel = six.vol_panel(snap.tape, cal)
    prepared = snap.ext.reindex(cal.index)
    v = six.volatility(panel, prepared)
    return panel, v


def combined(day, pair, snap, cal, panel, vol, mode, evidence='ARCHIVE'):
    if pair is None:
        return absent('MISSING_ST19_PAIR')
    value = f6.forecasts(panel, vol, example_labels(snap.tape, cal), pair, mode).iloc[0]
    if value.status != 'OK':
        return absent(value.status)
    if not evidence:
        return absent('UNISSUED_I60_INPUT')
    if isinstance(evidence, dict):
        z = evidence['predictions']['XGB']
        if (z['status'] != 'FORECAST' or pd.Timestamp(evidence['due']) != value.xgb_at
                or not np.isclose(z['value'], value.xgb_level, rtol=2e-8, atol=1e-10)
                or not np.isclose(z['prob_up'], value.xgb_score, rtol=0., atol=1e-9)):
            return absent('XGB_HISTORY_MISMATCH')
        evidence = 'JOURNAL'
    require(value.issued < cal.close.loc[day] and value.xgb_at <= value.issued and
            value.last_label < value.issued, 'LATE_FEATURE')
    return simple(dict(status='FORECAST', value=value.closing, opened=value.opened, delta=value.forecast,
            trained=value.last_label, n=int(value.n), i60_at=value.xgb_at, xgb_p=value.xgb_score,
            i60_source=evidence, magnitude=value.magnitude, direction=int(value.sign),
            horizon='CLOSE_24H' if mode == f6.PRIMARY else 'INTRADAY_UPDATE'))


def from_journal(events, day, kind):
    item = events.get(key(day, kind))
    return item and item['data']


def prices(day, kind, snap, events, last_historical):
    """Prepare a forecast without posting. Only a journal transaction may issue it."""
    day = pd.Timestamp(day)
    cal = calendar_for(day)
    row = cal.iloc[-1]
    doc = skeleton(day, row, kind, snap)
    quality = guard.quote_state(cal, doc['due'], snap.latest)
    if quality not in guard.ACCEPTABLE:
        return blocked(day, row, kind, quality, snap)
    which = 'open' if kind == 'OPEN24' else 'close'
    forecast = six.prices(snap.tape, cal, snap.specs, which).loc[day]
    require(forecast['origin_'+which] == doc['due'] and forecast['anchor_'+which] == snap.latest and
            forecast['trained_'+which] < doc['due'], 'UNSAFE_PRICE_STATE')
    doc['ref'] = anchor_mid(snap)
    fields = {}
    for name in PRICES:
        value = float(forecast[name+'_'+which])
        require(np.isfinite(value) and value > 0, 'INVALID_PRICE')
        fields[name] = dict(status='FORECAST', value=value, trained=forecast['trained_'+which],
                            n=int(forecast['train_n_'+which]), horizon=kind)
    if which == 'open':
        fields['F6'] = dict(fields[f6.SIGN_SOURCE], inherited=f6.SIGN_SOURCE)
    else:
        first = from_journal(events, day, 'OPEN24')
        for k, info in fields.items():
            previous = first['predictions'][k] if first else None
            if previous and previous['status'] == 'FORECAST':
                delta = info['value']-previous['value']
                info.update(opened=previous['value'], delta=delta, direction=int(np.sign(delta)))
        pair = joined_price(first, dict(doc, state='ISSUED', predictions=fields), day)
        fields['F6'] = absent('MISSING_ST19_PAIR')
        if pair is not None:
            op = first['predictions']['F6']
            require(op['status'] == 'FORECAST' and
                    op['value'] == first['predictions'][f6.SIGN_SOURCE]['value'], 'OPEN_MISMATCH')
            panel, vol = rv_context(snap, cal)
            origin = vol.index[vol.issue <= doc['due']][-1]
            record = ('ARCHIVE' if origin <= pd.Timestamp(last_historical)
                      else from_journal(events, origin, 'I60'))
            fields['F6'] = combined(day, pair, snap, cal, panel, vol, f6.PRIMARY, record)
            doc['open_commitment'] = checksum(first)
    return wrap(doc, fields, quality)


def intraday(day, snap, events):
    day = pd.Timestamp(day)
    cal = calendar_for(day)
    row = cal.iloc[-1]
    doc = skeleton(day, row, 'I60', snap)
    if snap.latest != doc['due']:
        return blocked(day, row, 'I60', 'STALE_QUOTE', snap)
    panel, vol = rv_context(snap, cal)
    z = vol.loc[day]
    require(pd.isna(z.target) and not z.eligible and z.issue == doc['due'] and
            z.rv_trained < z.issue, 'HOUR_LEAK')
    doc.update(first_mark=z.first_mark, first_open=z.first_open, previous=z.previous,
               first_rv=z.first_rv, prior_cboe=z.asof_cboe, vix_eod=z.vix_eod)
    local = z.copy()
    local['input_ready'] = bool(z.first_m1 and z.previous_m1 and z.first_rv > 0 and z.previous > 0)
    quality = guard.market_gate(local)
    if quality != 'OBSERVED':
        return blocked(day, row, 'I60', quality, snap)
    fields = {}
    for k in RISKS:
        if k == 'XGB' and guard.market_gate(z) != 'OBSERVED':
            fields[k] = absent('MISSING_EOD')
        elif not np.isfinite(z[k]):
            fields[k] = absent('INSUFFICIENT_RV_INPUTS')
        else:
            level = z[k+'_variance'] if k != 'OPEN_RATIO' else z.multiplier*z.first_rv
            fields[k] = dict(status='FORECAST', value=float(level),
                             direction=1 if z[k] >= .5 else -1, trained=z.rv_trained,
                             n=int(z.rv_train_n), prob_up=z[k] if k != 'OPEN_RATIO' else None,
                             horizon='SECOND_HOUR_RV')
    first = from_journal(events, day, 'OPEN24')
    second = from_journal(events, day, 'CLOSE24')
    pair = joined_price(first, second, day)
    fields['F6'] = combined(day, pair, snap, cal, panel, vol, f6.UPDATE, 'CURRENT')
    if pair is not None:
        doc['price_commitments'] = [checksum(first), checksum(second)]
    return wrap(doc, fields, quality)


def result(day, kind, snap, events):
    """Late observations may settle an existing record, never generate a prediction."""
    day = pd.Timestamp(day)
    row = calendar_for(day).iloc[-1]
    require(kind in ('DAY_RESULT', 'HOUR_RESULT'), 'UNKNOWN_MARK')
    doc = skeleton(day, row, kind, snap)
    tape = snap.tape
    results = {}
    if kind == 'HOUR_RESULT':
        start = row.open+HOUR
        bars = tape.reindex(pd.date_range(start-ONE, periods=61, freq='min'))
        points = ((bars.b_close+bars.a_close)*.5).to_numpy()[::5]
        if not (np.isfinite(points).all() and (points > 0).all()):
            return None
        actual = float((np.diff(100*np.log(points))**2).sum())
        if not actual > 0:
            return None
        doc.update(actual=actual, complete=bool(bars.b_close.notna().all()))
        prior = from_journal(events, day, 'I60')
        if prior and prior['state'] == 'ISSUED':
            doc['previous'] = prior['previous']
            up = actual > prior['previous']
            for name in RISKS:
                rec = prior['predictions'][name]
                if rec['status'] == 'FORECAST':
                    results[name] = dict(correct=bool((rec['direction'] == 1) == up))
    else:
        if row.open not in tape.index or row.close-ONE not in tape.index:
            return None
        first, last = tape.loc[row.open], tape.loc[row.close-ONE]
        op, cl = (first.b_open+first.a_open)/2, (last.b_close+last.a_close)/2
        doc.update(actual=cl-op, opened=op, closing=cl)
        for leg in ('CLOSE24', 'I60'):
            event = from_journal(events, day, leg)
            if not event:
                continue
            for name, rec in event['predictions'].items():
                if rec.get('delta') is not None and rec['status'] == 'FORECAST':
                    label = name if leg == 'CLOSE24' else name+'_UPDATE'
                    outcomes = daily(cl-op, rec['delta'])
                    results[label] = {k: float(v) for k, v in outcomes.items()}
    return simple(dict(doc, results=results, state='OBSERVED' if results else 'NO_ELIGIBLE_FORECAST'))
