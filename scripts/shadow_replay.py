"""Physical tape-cut replay on one chosen historical session. Not a SHADOW issue."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import shadow_seed as seed, shadow_trial as trial, shadow_compute as compute
from scripts.shadow_ledger import Journal, key, checksum, simple
from scripts.shadow_feed import Snapshot
from scripts.shadow_six import prefix
from us500.core import digest, now, require, save


def replay_code():
    extra = {name: digest(Path(__file__).with_name('shadow_'+name+'.py'))
             for name in ('compute', 'replay', 'ledger')}
    return checksum([trial.source(), extra])


def replay(base, run, day, folder):
    calendar = compute.calendar_for(day)
    day = calendar.index[-1]
    require(day <= pd.Timestamp(seed.manifest(base)['last_session']) and day.year == 2026,
            'HISTORICAL_ONLY')
    folder.mkdir(exist_ok=False, parents=True)
    tape, ext, models = seed.tables(base)
    code = replay_code()
    stamp = digest(base/'seed.json')
    save(folder/'request.json', dict(created=now(), date=day, seed=stamp, code=code, scope='REPLAY',
            assumption='Virtual cutoffs only. Historical public data publication times unknown.'))
    journal = Journal(folder/'replay.sqlite', scope='REPLAY')
    moments = compute.slots(calendar.iloc[-1])
    journal.register(stamp, code, at=moments['OPEN24'][0]-pd.Timedelta(seconds=1))
    proof = {}
    for kind, (due, _) in moments.items():
        subset = prefix(tape, due)
        # Exact right-aligned M1, and no market observation from a later EOD date.
        selected = ext.loc[(ext.asof_cboe < due.tz_convert('America/New_York').tz_localize(None).normalize())
                           | ext.asof_cboe.isna()]
        s = Snapshot(subset, selected, models, stamp, due, 0, 'TRUNCATED_REPLAY')
        print(now(), 'REPLAY', day.date(), kind, len(s.tape), s.latest, flush=True)
        if kind in ('OPEN24', 'CLOSE24'):
            doc = compute.prices(day, kind, s, journal.read(), calendar.index[-2])
        elif kind == 'I60':
            doc = compute.intraday(day, s, journal.read())
        else:
            doc = compute.result(day, kind, s, journal.read())
        if doc is None and kind == 'HOUR_RESULT':
            doc = simple(dict(compute.skeleton(day, calendar.iloc[-1], kind, s),
                              state='UNAVAILABLE', results={}, actual=None))
        require(doc is not None, 'INCOMPLETE_MARK')
        journal.append(key(day, kind), doc, at=due)
        proof[kind] = dict(cutoff=due, last=s.latest, pairs=len(s.tape), state=doc['state'])
    journal.export(folder/'replay.jsonl')
    # Only after all five virtual events are frozen, compare with the full run.
    data = trial.outputs(run)
    log = journal.read()
    def leg(event):
        return log[key(day, event)]['data']
    checks = {}
    def compare(name, expected, actual):
        if pd.isna(expected):
            require(actual is None, 'UNEXPECTED_PREDICTION')
            return
        np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-9, err_msg=name)
        checks[name] = float(abs(expected-actual))
    for k in seed.PRICES:
        for clock in ('open', 'close'):
            compare(k+'_'+clock, data['prices'].at[day, k+'_'+clock],
                    leg(clock.upper()+'24')['predictions'][k]['value'])
    for k in seed.RISKS:
        row = leg('I60')['predictions'][k]
        y = data['i60'].loc[day]
        if not y.input_ready:
            require(row['status'] == 'UNAVAILABLE', 'UNEXPECTED_I60_OUTPUT')
        if y.input_ready:
            if k != 'OPEN_RATIO':
                compare(k+'_probability', y[k], row['prob_up'])
                compare(k+'_level', y[k+'_variance'], row['value'])
            compare(k+'_sign', 1 if y[k] >= .5 else -1, row['direction'])
    for mode, name in [('CLOSE24', 'f6'), ('I60', 'update')]:
        compare(name, data[name].at[day, 'closing'], leg(mode)['predictions']['F6']['value'])
    compare('close', data['truth'].at[day, 'c'], leg('DAY_RESULT')['closing'])
    compare('rv', data['i60'].at[day, 'target'], leg('HOUR_RESULT')['actual'])
    for mode, name in [('CLOSE24', 'f6'), ('I60', 'update')]:
        rec = leg(mode)['predictions']['F6']
        if rec['status'] == 'FORECAST':
            compare(name+'_size', data[name].at[day, 'magnitude'], rec['magnitude'])
            compare(name+'_delta', data[name].at[day, 'forecast'], rec['delta'])
            require(pd.Timestamp(rec['i60_at']) == data[name].at[day, 'xgb_at'], 'I60_DATE_DIFFERENCE')
    require(replay_code() == code, 'REPLAY_CODE_DRIFT')
    save(folder/'proof.json', dict(scope='REPLAY', ended=now(), differences=checks, evidence=proof,
             meta=digest(folder/'request.json'), journal=digest(folder/'replay.jsonl')))
    print('MATCH', len(checks), max(checks.values()), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('base', type=Path)
    a.add_argument('run', type=Path)
    a.add_argument('day', type=pd.Timestamp)
    a.add_argument('folder', type=Path)
    replay(**vars(a.parse_args()))
