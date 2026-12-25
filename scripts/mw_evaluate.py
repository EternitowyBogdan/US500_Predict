"""Read the sealed MW forecasts, reconcile calculations and run the same offline account scenario."""
from __future__ import annotations

import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import argparse
import duckdb
import numpy as np
import pandas as pd
from us500.core import (now, digest, read, save, require, read_bars, schedule, ROOT, ONE)
from us500.lock import verify_files
from us500.metrics import stats, hit, direction, block_report
from us500.checks import all_recount, success, null_max
from us500.economics import CAPITAL, CASES, matrix, paths, simulate, audit
from us500.reference import marks, passive
from scripts.fixed_verify import verify_costs, spy_units
from scripts.fixed_cash import intervals, summarize, weekly_full
from scripts.fixed_data import BOUNDARY, END
from scripts.fixed_experiment import (checks, hashes, period_masks, CONTROLS)
from scripts.fixed_metrics import complete_days, needed, clean
from scripts.mw_study import PROTOCOL, TARGETS, CONTROL_IDS, confirm
from scripts.mw_models import IDS, GROUPS, TITLES


def scan(p, y, controls, order, complete, choice, family_size):
    """All eligible days in the denominator, including explicit abstentions."""
    require(p.index.equals(y.index) and controls.index.equals(y.index) and p.columns.is_unique
            and np.isfinite(y).all() and len(order) == len(y) and family_size >= len(p.columns), 'SCAN_AXES')
    truth = y.to_numpy()
    scores = pd.DataFrame([stats(truth, v) for v in p.values.T], index=p.columns).rename_axis('id')
    # Loop recount independently handles missing signals. Zero-returns count as misses.
    for name in p:
        q = truth == 0
        if q.any() and p.loc[q, name].isna().any():
            scores.loc[name, 'zero'] = int(np.sum(q & p[name].notna().values))
    all_recount(truth, p, scores)
    signals = direction(p.values)
    wins = hit(truth, p.values).astype(float)
    require((signals == 0).sum() == scores.abstain.sum(), 'ABSTENTIONS')
    scores['recall_up'] = wins[truth > 0].mean(0)
    scores['recall_down'] = wins[truth < 0].mean(0)
    scores['balanced'] = .5*(scores.recall_up+scores.recall_down)
    scores['rank'] = scores.hits.rank(ascending=False, method='min').astype(int)
    scores['selected'] = scores.index == choice
    scores['required'] = needed(len(y))
    scores['missing_hits'] = (scores.required-scores.hits).clip(lower=0)
    scores['n_complete'] = int(complete.sum())
    scores['rate_complete'] = wins[complete].mean(0) if complete.any() else np.nan
    ci = block_report(wins, order, B=PROTOCOL['bootstrap'])
    for k in ('lo', 'hi', 'n_eff'):
        scores[k] = ci[k]
    for k in CONTROL_IDS:
        ref = hit(truth, controls[k].to_numpy()).astype(float)
        diff = wins-ref[:, None]
        scores['delta_'+k] = diff.mean(0)
        if k not in CONTROLS and k not in ('A4', 'S14'):
            continue
        r = block_report(diff, order, B=PROTOCOL['bootstrap'])
        for field in ('lo', 'hi', 'p'):
            scores[field+'_'+k] = r[field]
    scores['p_joint'] = scores[['p_'+k for k in CONTROLS]].max(axis=1)
    scores['p_adjusted'] = (scores.p_joint*family_size).clip(upper=1.)
    scores['confirmed'] = (scores.p_adjusted < PROTOCOL['alpha']) & (
        scores[['lo_'+k for k in CONTROLS]].min(axis=1) > 0)
    return scores


def get_top(s):
    return s.reset_index().sort_values(['hits', 'id'], ascending=[False, True]).iloc[0].id


def family_rows(s, family, declared, period, key, p):
    b = s.loc[[k for k in s.index if k.startswith(family)]]
    selected = declared['by_family'][family]
    best = get_top(b)
    sides = direction(p.loc[:, b.index].to_numpy()).T
    return dict(period=period, horizon=key, group=family, name=GROUPS[family],
                chosen=selected, chosen_hits=int(b.at[selected, 'hits']), best=best,
                best_hits=int(b.at[best, 'hits']), distinct=len(np.unique(sides, axis=0)),
                median=float(b.acc.median()), bottom=float(b.acc.min()), models=len(b),
                superior=int((b.delta_A5 > 0).sum()), n=int(b.at[best, 'n']))


def combined(old, rows, key, period):
    """Joint ranking of the old and new study. Preserve the old ranking as a separate artifact."""
    v = old[old.period == period].set_index('id')
    cols = ['n', 'hits', 'acc', 'balanced', 'lo', 'hi', 'delta_A5', 'delta_UP', 'p_joint',
            'rate_complete', 'recall_up', 'recall_down', 'brier', 'coverage', 'selected']
    t = pd.concat([v[cols].assign(series='base'), rows[cols].assign(series='MW')])
    require(len(t) == PROTOCOL['family_size']//4 and t.index.is_unique, 'JOINT_SIZE')
    t['p_across'] = np.minimum(1., t.p_joint*PROTOCOL['family_size'])
    t['rank_all'] = t.hits.rank(ascending=False, method='min').astype(int)
    t['horizon'], t['period'] = key, period
    return t.reset_index()


def score(root, dest, out, choices, original):
    y = pd.read_parquet(root/'independent.parquet')
    calendar = complete_days(root)
    require(calendar.index.equals(y.index), 'ORIGINAL_INDEX')
    tables, families, joint, refs, details = [], [], [], [], {}
    for key in TARGETS:
        ref = pd.read_parquet(root/'predictions'/(key+'.parquet'))
        base = pd.read_parquet(root/'scores'/(key+'.parquet'))
        p = pd.read_parquet(dest/'predictions'/(key+'.parquet'))
        require(p.index.equals(y.index) and ref.index.equals(p.index) and list(p) == IDS and
                np.isin(CONTROL_IDS, ref.columns).all(), 'INPUT_ROWS')
        labels = y['oc' if key == 'full' else key]
        choice = choices[key]['choice']
        details[key] = {}
        for period, mask in period_masks(p.index).items():
            valid = mask & labels.notna().values
            a, result, c = p.loc[valid], labels.loc[valid], ref.loc[valid]
            full = calendar.loc[valid].to_numpy(bool)
            ords = np.flatnonzero(valid)
            s = scan(a, result, c, ords, full, choice, PROTOCOL['family_size'])
            best = get_top(s)
            both = combined(base, s, key, period)
            require(both.n.eq(len(result)).all(), 'DAYS_MATCH')
            joint.append(both)
            anchor = base.loc[base.period == period].set_index('id')
            chosen_ref = original['selections'][key]
            best_ref = get_top(anchor)
            for k in dict.fromkeys(CONTROL_IDS+[chosen_ref, best_ref]):
                w = hit(result.values, c[k].values)
                require(w.sum() == anchor.at[k, 'hits'], 'CONTROL_RECOUNT')
                refs.append(dict(horizon=key, period=period, id=k, n=len(result), hits=int(w.sum()),
                                 acc=w.mean(), base_choice=k == chosen_ref, base_leader=k == best_ref))
            s['horizon'], s['period'] = key, period
            s['scheduled'] = int(mask.sum())
            s['all_sessions'] = s.hits/mask.sum()
            s['group'] = s.index.str[0]
            s['title'] = [TITLES[k] for k in s.index]
            s['family_choice'] = s.index.isin(choices[key]['by_family'].values())
            s['rank_all'] = both.set_index('id').loc[s.index, 'rank_all']
            tables.append(s.reset_index())
            for g in GROUPS:
                families.append(family_rows(s, g, choices[key], period, key, a))
            own = {'choice': choice, 'best': best,
                   'ties': list(s.index[s['rank'] == 1]), 'best_old': best_ref, 'chosen_old': chosen_ref,
                   'n': len(a), 'required': needed(len(a)), 'scheduled': int(mask.sum()),
                   'distinct': len(np.unique(direction(a.values).T, axis=0)),
                   'confirmed': int(s.confirmed.sum()), 'hits75': int((s.hits >= s.required).sum()),
                   'above_a5': int((s.delta_A5 > 0).sum()), 'new_max': int(s.hits.max()),
                   'old_max': int(anchor.hits.max()), 'old_choice_hits': int(anchor.at[chosen_ref, 'hits'])}
            if period == 'both':
                for label, name in [('selection', choice), ('descriptive', best)]:
                    own[label] = success(result.values, a[name].values,
                                         {k: c[k].values for k in CONTROLS+['A4', 'S14']}, ords)
                all_scores = pd.concat([c, a], axis=1)
                own['max_sign_flip'] = null_max(result.values, all_scores, ords, best, baseline='A5')
            details[key][period] = own
            print('MW', key, period, len(a), choice, int(s.at[choice, 'hits']), best, own['new_max'],
                  own['confirmed'], flush=True)
    for name, items in [('scores', tables), ('families', families), ('joint', joint), ('controls', refs)]:
        data = pd.concat(items, ignore_index=True) if isinstance(items[0], pd.DataFrame) else pd.DataFrame(items)
        data.to_parquet(out/(name+'.parquet'), index=False, compression='zstd')
    save(out/'evidence.json', clean(details))



def cash(inputs, root, dest, out, original):
    for name in ('fx.csv', 'spy.csv'):
        require(digest(inputs/name) == original['data'][name], 'REFERENCE_CHANGED')
    risk = read(ROOT/'profiles/risk.json')
    s = schedule(BOUNDARY, END)
    grid = s.index
    base = schedule(BOUNDARY-pd.Timedelta(days=12), BOUNDARY-pd.Timedelta(days=1)).index[-1]
    dates = pd.DatetimeIndex([base]).append(grid)
    ref = passive(dates, inputs/'fx.csv', inputs/'spy.csv', CAPITAL)
    fx = pd.read_csv(inputs/'fx.csv', index_col='date', parse_dates=['date']).USDPLN
    nav = pd.read_csv(inputs/'spy.csv', index_col='date', parse_dates=['date'])
    np.testing.assert_allclose(ref.values, spy_units(dates, CAPITAL, nav, fx), atol=1e-6, rtol=0.)
    old = pd.read_parquet(root/'accounts/reference.parquet')
    require(dates.equals(old.index), 'REFERENCE_PERIOD')
    np.testing.assert_allclose(ref.values, old.SPY_NAV_TR.values, rtol=0., atol=1e-8)
    fx_fix = marks(dates, inputs/'fx.csv')
    require((fx_fix.loc[grid, 'pre_fixing'] < grid).all(), 'RISK_FX')
    clock = fx_fix.loc[grid, ['fx', 'pre_fx']].values
    bars = read_bars(root/'blind/M1.parquet')
    quotes = matrix(bars, s)
    length = (s.close-s.open)//ONE
    periods = intervals(grid, base)
    p = pd.read_parquet(dest/'predictions/full.parquet')
    require(p.index.equals(grid) and list(p) == IDS and risk['capital_pln'] == CAPITAL, 'ACCOUNT_AXES')
    health = pd.read_csv(root/'blind/calendar.csv', index_col='date', parse_dates=['date']).loc[grid, 'has_pre']
    require(health.notna().all(), 'RISK_DATA')
    health = health.to_numpy(bool)
    weeks, reports = [], []
    verify = {}
    for case in ('base', 'stress'):
        scenarios = {side: paths(quotes, s, side, CASES[case]) for side in (-1, 1)}
        ledgers = []
        for name in IDS:
            signal = direction(p[name].values)
            book = simulate(grid, clock, signal, scenarios, CASES[case], name+'-'+case, healthy=health)
            require(book.net.notna().all() and (book.loc[signal == 0, 'qty'] == 0).all(), 'ACCOUNT_CHECK')
            audit(book)
            ledgers.append(book.assign(canonical=name))
            entries = summarize(book, ref, periods, length)
            reports.extend(dict(id=name, case=case, **u) for u in entries)
            if case == 'base':
                e = pd.concat([pd.Series([CAPITAL], index=[base]), book.equity])
                weeks.append(weekly_full(e, ref).assign(id=name))
        saved = pd.concat(ledgers)
        saved.to_parquet(out/('books_'+case+'.parquet'), compression='zstd')
        verify[case] = verify_costs(saved, bars, s, fx, risk, CASES[case]['mult'])
        print('MW_ACCOUNTS', case, verify[case], flush=True)
    pd.DataFrame(reports).to_parquet(out/'accounts.parquet', index=False)
    pd.concat(weeks, ignore_index=True).to_parquet(out/'weekly.parquet', index=False)
    pd.DataFrame({'SPY_NAV_TR': ref}).to_parquet(out/'reference.parquet')
    save(out/'account_audit.json', dict(utc=now(), checks=verify, status='MATCH'))


def insert(db, name, frame):
    db.register('temp_frame', frame)
    db.execute('create table '+name+' as select * from temp_frame')
    db.unregister('temp_frame')


def database(root, dest, out):
    truth = pd.read_parquet(root/'independent.parquet')
    forecasts = []
    for key in TARGETS:
        frame = pd.read_parquet(dest/'predictions'/(key+'.parquet'))
        y = truth.loc[frame.index, 'oc' if key == 'full' else key]
        forecasts.append(pd.DataFrame(dict(horizon=key, id=np.repeat(frame.columns, len(frame)),
            session_date=np.tile(frame.index, len(IDS)), score=frame.values.T.ravel(),
            actual=np.tile(y.values, len(IDS)))))
    path = out/'Markov_Wavelets.duckdb'
    require(not path.exists(), 'DB_EXISTS')
    with duckdb.connect(str(path), config={'threads': 2, 'memory_limit': '2GB'}) as db:
        insert(db, 'forecasts', pd.concat(forecasts, ignore_index=True))
        for key in ('scores', 'families', 'joint', 'controls', 'accounts', 'weekly',
                    'books_base', 'books_stress', 'reference'):
            v = pd.read_parquet(out/(key+'.parquet'))
            if isinstance(v.index, pd.DatetimeIndex):
                v = v.rename_axis('session_date').reset_index()
            insert(db, key, v)
        db.execute("""create view daily as
            select *, case when score is null then 0 when score>=0.5 then 1 else -1 end as forecast,
                case when actual is null then null
                     when (score>=0.5 and actual>0) or (score<0.5 and actual<0) then 1 else 0 end as correct
            from forecasts""")
        db.execute("""create view counted as
            select horizon, id, coalesce(cast(year(session_date) as varchar),'both') as period,
                   count(actual) as n, sum(correct) as hits, avg(correct) as acc,
                   countif(score is null and actual is not null) as abstain
            from daily group by grouping sets ((horizon,id),(horizon,id,year(session_date)))""")
        count, err = db.execute("""select count(*), countif(c.n is null or s.n is null or c.hits<>s.hits or
            c.n<>s.n or c.abstain<>s.abstain or abs(c.acc-s.acc)>1.e-10) from counted c
            full outer join scores s using(horizon,id,period)""").fetchone()
        require(err == 0 and count == len(IDS)*len(TARGETS)*3, 'SQL_COMPARISON')
        n = db.execute('select count(*) from daily').fetchone()[0]
        require(n == len(IDS)*len(TARGETS)*len(truth), 'SQL_ROWS')
        db.execute('checkpoint')
    with duckdb.connect(str(path), read_only=True) as db:
        require(db.execute("select count(*) from scores where selected").fetchone()[0] ==
                len(TARGETS)*3, 'SQL_FROZEN_CHOICES')
    save(out/'database_audit.json', dict(utc=now(), sha256=digest(path), rows=n, summaries=count,
                                        differences=err, status='MATCH'))


def evaluate(inputs, root, dest):
    choices = confirm(root, dest)
    original = checks(root)
    for folder in ('scores', 'accounts'):
        verify_files(root/folder, read(root/folder/'receipt.json')['files'])
    out = dest/'results'
    out.mkdir(exist_ok=False)
    save(out/'opening.json', dict(utc=now(), frozen=digest(dest/'frozen.json'),
                                  issued=digest(dest/'issued.json'), replay=digest(dest/'replay.json'),
                                  original_labels=digest(root/'independent.parquet')))
    score(root, dest, out, choices, original)
    cash(inputs, root, dest, out, original)
    database(root, dest, out)
    save(dest/'scored.json', dict(utc=now(), files=hashes(out), sealed=digest(dest/'frozen.json')))
    print('MW_AUDITED', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('base', type=Path)
    cli.add_argument('extension', type=Path)
    args = cli.parse_args()
    evaluate(args.inputs, args.base, args.extension)

