"""Exhaustive chronological replay. Independent per-day prefixes, no refitting choices."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

from scripts import shadow_replay as audit, shadow_trial as trial
from scripts.shadow_ledger import Journal
from us500.core import digest, now, read, require, save


def proof(folder, seed_hash, code, day):
    meta = read(folder/'request.json')
    data = read(folder/'proof.json')
    require(data['scope'] == meta['scope'] == 'REPLAY' and meta['seed'] == seed_hash and
            meta['code'] == code and pd.Timestamp(meta['date']) == day and
            data['meta'] == digest(folder/'request.json') and
            data['journal'] == digest(folder/'replay.jsonl'), 'REPLAY_RECEIPT')
    require(len(Journal(folder/'replay.sqlite', scope='REPLAY').read()) == 6, 'INCOMPLETE_REPLAY')
    d = data['evidence']
    require(all(pd.Timestamp(r['last']) <= pd.Timestamp(r['cutoff']) for r in d.values()), 'FUTURE_BAR')
    return dict(date=str(day.date()), comparisons=len(data['differences']),
                max_diff=max(data['differences'].values()), proof=digest(folder/'proof.json'),
                **{k: row['state'] for k, row in d.items()}, **{k+'_pairs': r['pairs'] for k, r in d.items()})


def one(base, run, folder, day, seed_hash, code):
    dest = folder/str(day.date())
    if not (dest/'proof.json').exists():
        audit.replay(base, run, day, dest)
    return proof(dest, seed_hash, code, day)


def all_days(base, run, folder, jobs=2):
    require(1 <= jobs <= 4, 'JOBS')
    dates = trial.outputs(run)['truth'].index
    seed_hash, code = digest(base/'seed.json'), audit.replay_code()
    config = dict(seed=seed_hash, code=code, run=digest(run/'completed.json'),
        dates=[str(d.date()) for d in dates], validator=digest(Path(__file__)),
        test='Truncate M1 to each historical origin, recalculate, then compare. No virtual rows in SHADOW.')
    folder.mkdir(exist_ok=True, parents=True)
    plan = folder/'plan.json'
    if not plan.exists():
        save(plan, dict(utc=now(), plan=config))
    require(read(plan)['plan'] == config, 'AUDIT_CHANGED')
    rows = []
    issues = {}
    with ProcessPoolExecutor(jobs) as pool:
        running = {pool.submit(one, base, run, folder, day, seed_hash, code): day for day in dates}
        for job in as_completed(running):
            day = running[job]
            try:
                rows.append(job.result())
            except Exception as exc:
                issues[str(day.date())] = type(exc).__name__+' '+str(exc)[:280]
                print('FAIL', day.date(), issues[str(day.date())], flush=True)
            print(now(), 'COMPLETED', len(rows), 'FAILED', len(issues), 'OF', len(dates), flush=True)
    if issues:
        save(folder/'issues.json', issues)
        raise ValueError('REPLAY_HAS_FAILURES')
    report = pd.DataFrame(rows).sort_values('date')
    require(report.date.tolist() == config['dates'], 'MISSING_SESSION')
    output = folder/'checks.csv'
    if not output.exists():
        report.to_csv(output, index=False, lineterminator='\n')
    require(output.read_text() == report.to_csv(index=False, lineterminator='\n'), 'AUDIT_TABLE')
    path = folder/'result.json'
    if not path.exists():
        save(path, dict(utc=now(), plan=digest(plan), checks=digest(output), days=len(report),
             max_diff=float(report.max_diff.max()), comparisons=int(report.comparisons.sum())))
    print('MATCH', len(rows), report.comparisons.sum(), report.max_diff.max(), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'run', 'folder'):
        a.add_argument(k, type=Path)
    a.add_argument('--jobs', type=int, default=2)
    all_days(**vars(a.parse_args()))
