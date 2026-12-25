"""Independent frozen-study scoring, verification and read-only result tables."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb
from scripts.vol_study import confirmed, files, limited, POLICY, FOLDS
from scripts.vol_sources import load_tape, FENCE, END
from scripts.vol_measure import production_panel, labels, HORIZONS
from scripts.vol_scores import subsets, score, PERIODS
from scripts.vol_spec import CATALOG, PARAMS, SIGN, LEVEL, BLOCKS, ALL
from scripts.vol_pool import qlike
from scripts.vol_tests import experiment, decisions, stationary_weights
from scripts.vol_verify import verify, audit_folds
from us500.core import digest, now, require, save, read


def frame(dest, key):
    names = ('level', 'prob', 'q05', 'q50', 'q95', 'interval', 'features')
    return {k: pd.read_parquet(dest/'predictions'/key/(k+'.parquet')) for k in names}


def quality(target, pred, key, h):
    idx = target.index
    valid = target.previous.notna()
    for group in ('level', 'prob', 'q05', 'q50', 'q95', 'interval'):
        d = pred[group]
        require(idx.equals(d.index) and d.notna().all(axis=1).equals(valid)
                and d[~valid].isna().all().all(), 'UNIFORMLY_AVAILABLE_'+group)
    np.testing.assert_allclose(target.previous.to_numpy(), pred['level'].PERSIST.to_numpy(),
                               rtol=1.e-10, atol=1.e-10, equal_nan=True)
    require((target.previous_end < target.issue).all(), 'PREVIOUS_CLOCK')
    require((target.index >= FENCE).all() and (target.index <= END).all(), 'TEST_PERIOD')
    require((target.end.isna() | (target.end > target.issue)).all(), 'END_CLOCK')
    reason = np.select([~valid, target.end.isna(), target.target.isna()],
                       ['PREVIOUS_GAP', 'HORIZON_END', 'FUTURE_GAP'], 'OK')
    require(np.array_equal(target.eligible, reason == 'OK'), 'ELIGIBILITY')
    return target.assign(horizon=key, issued=valid, reason=reason,
                    first_session=idx, last_session=idx.to_series().shift(1-h),
                    crosses_year=target.end.notna() & (target.end.dt.year != idx.year))


def group_tests(target, train):
    data = train[train.eligible]
    lo, hi = np.quantile(data.previous, [1/3, 2/3])
    tail = np.quantile(data.target, .90)
    yield 'low', target.previous.lt(lo)
    yield 'normal', (target.previous.ge(lo) & target.previous.lt(hi))
    yield 'high', target.previous.ge(hi)
    yield 'tail_actual', target.target.ge(tail)
    for yr in (2025, 2026):
        yield str(yr)+'_within', (target.index.year == yr) & ~target.crosses_year


def ablate(target, predictions, key, h):
    mask = target.eligible.to_numpy()
    f = predictions['level'].loc[mask]
    loss = pd.DataFrame(qlike(target.loc[mask, 'target'].to_numpy()[:, None], f.to_numpy()),
                        columns=f.columns, index=f.index)
    w = stationary_weights(mask, max(10, h*2), draws=PARAMS['bootstrap'])
    out = []
    for group in ALL[2:]:
        add = 'PLUS_'+group.upper()
        drop = 'DROP_'+group.upper()
        full, basic = loss.B_ALL, loss.B_CORE
        up = basic-loss[add]
        dn = loss[drop]-full
        pooled = w@np.column_stack([up, dn])
        l, u = np.quantile(pooled, [.025, .975], axis=0)
        out.append(dict(horizon=key, feature=group, title=BLOCKS[group], n=len(loss),
                        base=float(basic.mean()), expanded=float(full.mean()),
                        gain_added=up.mean(), gain_retained=dn.mean(), added_lower=l[0],
                        added_upper=u[0], retained_lower=l[1], retained_upper=u[1],
                        retain_2025=dn[dn.index.year == 2025].mean(),
                        retain_2026=dn[dn.index.year == 2026].mean()))
    return pd.DataFrame(out)


def matrix_rows(actual, predictions, key):
    n = len(actual)
    a = len(SIGN)
    p = predictions['prob'][SIGN]
    values = dict(session_date=np.repeat(actual.index.to_numpy(), a), id=np.tile(SIGN, n),
                  horizon=key, probability=p.to_numpy().ravel())
    for k in ('level', 'q05', 'q50', 'q95'):
        values[k] = predictions[k].reindex(columns=SIGN).to_numpy().ravel()
    return pd.DataFrame(values)


def units(target, predictions, selection, prior, train, key, h):
    reference = []
    output = {k: [] for k in ('levels', 'directions', 'calibration', 'intervals')}
    valid = list(subsets(target, h))
    for role, mask in group_tests(target, train):
        valid.append((role, mask.to_numpy() & target.eligible.to_numpy()))
    for role, mask in valid:
        if not mask.sum():
            continue
        scheduled = int(np.sum(target.index.year == int(role))) if role in ('2025', '2026') else len(target)
        subset = {k: frame.loc[mask] for k, frame in predictions.items() if k != 'features'}
        result = score(target.loc[mask], subset, selection, prior, scheduled)
        for name, value in zip(output, result, strict=True):
            if name == 'calibration' and role not in PERIODS:
                continue
            output[name].append(value.assign(period=role, horizon=key))
        reference.append(dict(horizon=key, period=role, n=int(mask.sum()), scheduled=scheduled,
                              prevalence=float(target.actual.loc[mask].mean()),
                              average_sigma=float(np.sqrt(target.target.loc[mask]).mean())))
    independent = int(dict(valid)['forward_disjoint'].sum())
    checks = experiment(target, predictions, key, h, selection, independent)
    for name, values in zip(('hypotheses', 'comparisons', 'spa'), checks, strict=True):
        output[name] = [values]
    output['counts'] = [pd.DataFrame(reference)]
    output['ablation'] = [ablate(target, predictions, key, h)]
    return {k: pd.concat(v, ignore_index=True) for k, v in output.items()}


def load_tables(dest, actual, choices):
    blocks = {}
    for key, h in HORIZONS.items():
        training = pd.read_parquet(dest/'learn'/key/'clock.parquet')
        train = limited(training, len(training), h)
        prior = float(.5*np.log(train.loc[train.eligible & (np.arange(len(train)) >= 22), 'target']).mean())
        predictions = frame(dest, key)
        a = quality(actual[key], predictions, key, h)
        result = units(a, predictions, choices[key], prior, train, key, h)
        result['dates'] = a.rename_axis('session_date').reset_index()
        result['forecasts'] = matrix_rows(a, predictions, key)
        result['splits'] = predictions['interval'].rename_axis('session_date').reset_index().assign(horizon=key)
        result['folds'] = pd.DataFrame(audit_folds(dest/'learn', key))
        for name, d in result.items():
            blocks.setdefault(name, []).append(d)
        print('VOL_SCORING', key, len(a), int(a.eligible.sum()), choices[key], flush=True)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in blocks.items()}
    tables['cards'] = pd.DataFrame(CATALOG.values())
    tables['hypotheses'] = decisions(tables['hypotheses'], tables['comparisons'])
    require(len(tables['hypotheses']) == POLICY['trial_size'], 'ALL_TRIALS')
    return tables


def sql_check(tables, result):
    db_path = result/'US500_RV.duckdb'
    require(not db_path.exists(), 'DB_EXISTS')
    with duckdb.connect(str(db_path)) as db:
        db.execute('set threads=2')
        for name, tab in tables.items():
            db.register('temp_frame', tab)
            db.execute(f'create table "{name}" as select * from temp_frame')
            db.unregister('temp_frame')
        db.execute("""create view daily as
            select f.*, d.issue, d.previous, d.target, d.actual, d.eligible,
                   case when probability is null then null else cast(probability>=0.5 as integer) end forecast,
                   case when eligible then cast((probability>=.5)=(actual=1) as integer) end hit,
                   case when eligible then (probability-actual)^2 end brier,
                   case when eligible and "level" is not null then
                         target/"level"-ln(target/"level")-1 end qlike,
                   case when eligible and "level" is not null then .5*abs(ln(target/"level")) end log_mae
            from forecasts f inner join dates d using(horizon,session_date)""")
        db.execute("""create view recounted as
            select horizon, id, coalesce(cast(year(session_date) as varchar),'both') as period,
                   count(actual) as n, count(hit) as issued, sum(hit) as hits, avg(hit) as accuracy,
                   avg(brier) as brier, avg(qlike) as qlike, avg(log_mae) as log_mae
            from daily
            group by grouping sets ((horizon,id), (horizon,id,year(session_date)))""")
        def compare(tbl, expr, level=False):
            filt = 'where qlike is not null' if level else ''
            return db.execute(f"""select count(*), countif(c.id is null or s.id is null or c.n<>s.n or
                c.issued<>c.n or {expr}) from (select * from recounted {filt}) c full outer join
                (select * from {tbl} where period in ('both','2025','2026')) s using(horizon,id,period)""").fetchone()
        l, errl = compare('levels', 'abs(c.qlike-s.qlike)>1.e-9 or abs(c.log_mae-s.mae_log)>1.e-9', True)
        s, errs = compare('directions', 'c.hits<>s.hits or abs(c.accuracy-s.accuracy)>1.e-9 or abs(c.brier-s.brier)>1.e-9')
        require(l == len(LEVEL)*12 and s == len(SIGN)*12 and errl+errs == 0, 'SQL_RECOUNT')
        db.execute('checkpoint')
    with duckdb.connect(str(db_path), read_only=True) as db:
        n, eligible, unknown = db.execute("""select count(*), countif(eligible),
                countif(eligible and (forecast is null or target is null)) from daily""").fetchone()
        require(n == len(tables['dates'])*len(SIGN) and unknown == 0, 'DB_INCOMPLETE')
    return dict(sha256=digest(db_path), rows=n, scored=eligible, level_groups=l,
                sign_groups=s, differences=errl+errs, status='MATCH')


def evaluate(inputs, tape, dest):
    choices = confirmed(inputs, tape, dest)
    out = dest/'results'
    out.mkdir(exist_ok=False)
    save(out/'opening.json', dict(utc=now(), frozen=digest(dest/'frozen.json'), issued=digest(dest/'issued.json')))
    p = production_panel(load_tape(tape, True), True)
    truth = {key: labels(p, key).loc['2025':].copy() for key in HORIZONS}
    verify(inputs, truth, out)
    tables = load_tables(dest, truth, choices)
    for k, v in tables.items():
        v.to_parquet(out/(k+'.parquet'), index=False, compression='zstd')
    report = sql_check(tables, out)
    save(out/'sql.json', report)
    save(dest/'scored.json', dict(utc=now(), files=files(out), frozen=digest(dest/'frozen.json'),
                                  issued=digest(dest/'issued.json')))
    print('VOL_VERIFIED', report, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('tape', type=Path)
    cli.add_argument('experiment', type=Path)
    args = cli.parse_args()
    evaluate(args.inputs, args.tape, args.experiment)
