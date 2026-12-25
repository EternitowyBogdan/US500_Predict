"""Common retrospective audit. Scores both cycles on identical timestamps without changing cycle 1."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb

from scripts.rv2_study import confirmed
from scripts.rv2_contract import POLICY, IDS, registry
from scripts.vol_spec import LEVEL, SIGN, SIGN_REFS, LEVEL_REFS
from scripts.vol_diag import check_scores
from scripts.vol_evaluate import group_tests, frame, quality
from scripts.vol_measure import HORIZONS, labels, production_panel
from scripts.vol_sources import load_tape, FENCE
from scripts.vol_verify import verify
from scripts.vol_study import files, limited
from scripts.vol_scores import subsets, regression, classification, divide
from scripts.vol_tests import stationary_weights, compare, decisions
from scripts.vol_pool import qlike
from us500.core import require, save, digest, now

ALL_SIGN = SIGN+IDS
ALL_LEVEL = LEVEL+IDS
BASE = IDS[0]


def integrate(study, dest, key, y):
    p = frame(study, key)
    older = y.previous.notna()
    for name in ('prob', 'level', 'q05', 'q50', 'q95'):
        f = pd.read_parquet(dest/'issued'/key/(name+'.parquet'))
        require(y.index.equals(f.index) and list(f) == IDS and np.isfinite(f.loc[older]).all().all()
                and f[~older].isna().all().all(), 'R2_COMMON_SUPPORT')
        p[name] = pd.concat([p[name], f], axis=1)
        require(list(p[name]) == (ALL_SIGN if name == 'prob' else ALL_LEVEL), 'R2_ROSTER')
    return p


def calibration(target, prob):
    n = len(target)
    error = np.zeros(prob.shape[1])
    blocks = []
    bins = np.minimum(9, np.floor(10*prob)).astype(int)
    for k in range(10):
        b = bins == k
        size = b.sum(0)
        q = (b*prob).sum(0)
        count = (b*target[:, None]).sum(0)
        error += np.abs(q-count)/n
        blocks.append(pd.DataFrame(dict(id=ALL_SIGN, bin=k, n=size, observed=divide(count, size),
                                         predicted=divide(q, size))))
    return error, pd.concat(blocks, ignore_index=True)


def aggregate(y, p, mask, season, key, choices, earlier, prior):
    dates = y.index[mask]
    selected = y.loc[dates]
    prob = p['prob'].loc[dates].to_numpy()
    level = p['level'].loc[dates].to_numpy()
    bounds = [p[v].loc[dates].to_numpy() for v in ('q05', 'q50', 'q95')]
    cls = selected.actual.to_numpy()
    loss = classification(cls, prob)
    loss['ece'], cal = calibration(cls, prob)
    # PERSIST and HAR keep their original column positions. Additional variants are appended.
    require(ALL_LEVEL[:len(LEVEL)] == LEVEL, 'REFERENCE_ORDER')
    sizes = regression(selected.target.to_numpy(), level, bounds, prior)
    stats = pd.DataFrame(loss, index=ALL_SIGN)
    scales = pd.DataFrame(sizes, index=ALL_LEVEL)
    scheduled = int(sum(y.index.year == int(season))) if season in ('2025', '2026') else len(y)
    for table, field in ((stats, 'direction'), (scales, 'level')):
        table['selected'] = table.index == choices[field]
        table['earlier'] = table.index == earlier[field]
        table['cycle'] = np.where(table.index.isin(IDS), 2, 1)
        table['scheduled'] = scheduled
        table['calendar_coverage'] = len(cls)/scheduled
    stats['rank'] = stats.accuracy.rank(ascending=False, method='min').astype(int)
    scales['rank'] = scales.qlike.rank(method='min').astype(int)
    stats['gain_base'] = stats.accuracy-stats.at[BASE, 'accuracy']
    scales['gain_base'] = scales.at[BASE, 'qlike']-scales.qlike
    scales['gain_har'] = 1.-scales.qlike/scales.at['HAR', 'qlike']
    def annotate(f):
        return f.rename_axis('id').reset_index().assign(horizon=key, period=season)
    return annotate(stats), annotate(scales), cal.assign(horizon=key, period=season)


def inference(y, pred, key, h, choice):
    mask = y.eligible.to_numpy()
    ref = y.previous.to_numpy()[mask]
    direction = y.actual.to_numpy()[mask]
    target = y.target.to_numpy()[mask]
    prob = pred['prob'].to_numpy()[mask]
    level = pred['level'].to_numpy()[mask]
    state = np.clip(np.log(ref/level[:, LEVEL.index('HAR')]), -3., 3.)
    block = max(10, h*2)
    draws = stationary_weights(mask, block, draws=5000)
    independent = int(dict(subsets(y, h))['forward_disjoint'].sum())
    loss = qlike(target[:, None], level)
    error = ((prob >= .5) != direction[:, None]).astype(float)
    frames = []
    for metric, field, arr, ids, controls in [('qlike', 'level', loss, ALL_LEVEL, LEVEL_REFS),
                                              ('error', 'direction', error, ALL_SIGN, SIGN_REFS)]:
        frames.append(compare(arr, ids, [*controls, BASE], state, mask, h, metric, key,
                       draws, block, independent, choice[field]))
    return [pd.concat(v, ignore_index=True) for v in zip(*frames, strict=True)]


def records(y, p, key):
    k = len(ALL_SIGN)
    rows = dict(horizon=key, session_date=np.repeat(y.index.to_numpy(), k), id=np.tile(ALL_SIGN, len(y)),
                probability=p['prob'].to_numpy().ravel())
    for name in ('level', 'q05', 'q50', 'q95'):
        rows[name] = p[name].reindex(columns=ALL_SIGN).to_numpy().ravel()
    return pd.DataFrame(rows)


def combined(study, dest, choices, previous, actual):
    outputs = {k: [] for k in ('forecasts', 'dates', 'directions', 'levels', 'calibration',
                               'hypotheses', 'comparisons', 'spa')}
    for key, h in HORIZONS.items():
        training = pd.read_parquet(study/'learn'/key/'clock.parquet')
        train = limited(training, len(training), h)
        prior = float(.5*np.log(train.loc[train.eligible & (np.arange(len(train)) >= 22), 'target']).mean())
        pred = integrate(study, dest, key, actual[key])
        target = quality(actual[key], pred, key, h)
        outputs['dates'].append(target.rename_axis('session_date').reset_index())
        outputs['forecasts'].append(records(target, pred, key))
        samples = list(subsets(target, h))
        for role, mask in group_tests(target, train):
            samples.append((role, mask.to_numpy() & target.eligible.to_numpy()))
        for role, mask in samples:
            if not mask.sum():
                continue
            d, l, c = aggregate(target, pred, mask, role, key, choices[key], previous[key], prior)
            outputs['directions'].append(d)
            outputs['levels'].append(l)
            if role in ('both', '2025', '2026'):
                outputs['calibration'].append(c)
        findings = inference(target, pred, key, h, choices[key])
        for name, f in zip(['hypotheses', 'comparisons', 'spa'], findings, strict=True):
            outputs[name].append(f)
        print('RV2_CHECKS', key, flush=True)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in outputs.items()}
    tests = decisions(tables['hypotheses'], tables['comparisons'])
    require(len(tests) == POLICY['family'] and int(tests.id.isin(IDS).sum()) == POLICY['new_trials'],
            'ALL_FAMILY')
    tables['hypotheses'] = tests
    tables['registry'] = pd.DataFrame(registry().values())
    return tables


def unchanged(study, tables):
    checks = {}
    for tbl, cols in [('directions', ['n', 'hits', 'accuracy', 'balanced', 'brier', 'mcc', 'ece']),
                      ('levels', ['n', 'qlike', 'mae_log', 'rmse_log', 'pinball', 'interval_hit'])]:
        keys = ['period', 'id', 'horizon']
        earlier = pd.read_parquet(study/'results'/(tbl+'.parquet')).set_index(keys)[cols].sort_index()
        current = tables[tbl].query('cycle==1').set_index(keys)[cols].sort_index()
        require(current.index.equals(earlier.index), 'ORIGINAL_METRIC_GRID')
        np.testing.assert_allclose(earlier, current, atol=1.e-10, rtol=1.e-10, equal_nan=True)
        checks[tbl] = int(current.size)
    return checks


def recount(tables, result):
    path = result/'US500_RV2.duckdb'
    with duckdb.connect(str(path)) as db:
        db.execute('set threads=1')
        for name, f in tables.items():
            db.register('temp_frame', f)
            db.execute(f'create table "{name}" as select * from temp_frame')
            db.unregister('temp_frame')
        db.execute("""create view daily as
            select f.*, d.issue, d.previous, d.target, d.actual, d.eligible,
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
            from daily group by grouping sets ((horizon,id), (horizon,id,year(session_date)))""")
        def verify_aggregates(tbl, test, scale):
            filt = 'where qlike is not null' if scale else ''
            return db.execute(f"""select count(*), countif(c.id is null or s.id is null or c.n<>s.n or
                c.issued<>c.n or {test}) from (select * from recounted {filt}) c full outer join
                (select * from {tbl} where period in ('both','2025','2026')) s using(horizon,id,period)""").fetchone()
        l, errl = verify_aggregates('levels', 'abs(c.qlike-s.qlike)>1.e-9 or abs(c.log_mae-s.mae_log)>1.e-9', True)
        s, errs = verify_aggregates('directions',
                'c.hits<>s.hits or abs(c.accuracy-s.accuracy)>1.e-9 or abs(c.brier-s.brier)>1.e-9', False)
        require(l == len(ALL_LEVEL)*12 and s == len(ALL_SIGN)*12 and errl+errs == 0, 'SQL_RV2')
        db.execute('checkpoint')
    with duckdb.connect(str(path), read_only=True) as db:
        n, eligible, unknown = db.execute("""select count(*), countif(eligible),
                countif(eligible and (probability is null or target is null)) from daily""").fetchone()
        require(n == len(tables['dates'])*len(ALL_SIGN) and unknown == 0, 'RV2_COMPLETE')
    return dict(sha256=digest(path), rows=n, scored=eligible, level_groups=l,
                sign_groups=s, differences=errl+errs, status='MATCH')


def evaluate(inputs, rv, dest):
    choices = confirmed(inputs, rv, dest)
    study = rv/'study'
    previous = check_scores(study)
    result = dest/'results'
    result.mkdir(exist_ok=False)
    save(result/'opening.json', dict(utc=now(), issued=digest(dest/'issued.json')))
    panel = production_panel(load_tape(rv/'tape', True), True)
    truth = {key: labels(panel, key).loc[FENCE:] for key in HORIZONS}
    verify(inputs, truth, result)
    tables = combined(study, dest, choices, previous, truth)
    repeated = unchanged(study, tables)
    for name, f in tables.items():
        f.to_parquet(result/(name+'.parquet'), index=False)
    report = recount(tables, result)
    save(result/'sql.json', dict(**report, earlier_values_verified=repeated))
    save(dest/'scored.json', dict(utc=now(), frozen=digest(dest/'frozen.json'), issued=digest(dest/'issued.json'),
         previous=digest(study/'scored.json'), files=files(result), status='EXPLORATORY_ONLY',
         action='HOLD', promotion=False))
    print('RV2_SCORE_REPLAY', report, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'rv', 'dest'):
        cli.add_argument(name, type=Path)
    evaluate(**vars(cli.parse_args()))

