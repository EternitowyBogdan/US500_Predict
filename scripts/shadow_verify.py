"""Independent DuckDB checks of daily endpoints, scores, timing and M5 variance."""
from __future__ import annotations

import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

from scripts import shadow_seed as seed, shadow_trial as trial
from us500.core import digest, now, read, require, save
from us500.lock import verify_files


def audit(base, run, output):
    mark = seed.manifest(base)
    z = trial.outputs(run)
    db = duckdb.connect(config={'threads': 1})
    db.execute("SET TimeZone='UTC'")
    db.from_parquet(str(base/'m1.parquet')).create_view('ticks')
    for n, table in z.items():
        db.register('z_'+n, table.reset_index())
    prices = db.sql("""
        SELECT y.date, (a.a_open+a.b_open)/2 AS op, (b.a_close+b.b_close)/2 AS cl,
               a.ts AS open_bar, b.ts AS close_bar, p.origin_open, p.origin_close
        FROM z_truth y
        LEFT JOIN ticks a ON a.ts=y.open_ts
        LEFT JOIN ticks b ON b.ts=y.end_ts-interval '1 minute'
        JOIN z_prices p USING (date)
        ORDER BY y.date
    """).df().set_index('date')
    require(prices.index.equals(z['truth'].index) and prices.notna().all().all(), 'AUDIT_ENDPOINTS')
    np.testing.assert_array_equal(prices.op, z['truth'].o)
    np.testing.assert_array_equal(prices.cl, z['truth'].c)
    require(((prices.open_bar-prices.origin_open) == pd.Timedelta(hours=24)).all() and
           ((prices.close_bar-prices.origin_close) == pd.Timedelta(minutes=1439)).all(), 'AUDIT_24H')
    rv = db.sql("""
        WITH want AS (
          SELECT date, issue + (i*5-1)*interval '1 minute' AS minute_start, i
          FROM z_i60 CROSS JOIN range(13) a(i)
        ), marks AS (
          SELECT w.date, w.i, (a.a_close+a.b_close)*.5 AS mid
          FROM want w LEFT JOIN ticks a ON a.ts=w.minute_start
        ), moves AS (
          SELECT date, i, 100*ln(mid / lag(mid) OVER (PARTITION BY date ORDER BY i)) AS r FROM marks
        )
        SELECT date, COUNT(r) AS increments,
          CASE WHEN COUNT(r)=12 AND SUM(r*r)>0 THEN SUM(r*r) END AS rv
        FROM moves GROUP BY date ORDER BY date
    """).df().set_index('date')
    np.testing.assert_allclose(rv.rv, z['i60'].target, atol=1e-10, rtol=2e-8, equal_nan=True)
    require(rv.index.equals(prices.index), 'AUDIT_RV_INTERVALS')
    require(db.sql("""
        SELECT count(*) FROM z_f6 f JOIN z_prices p USING (date)
        JOIN z_truth y USING (date) JOIN z_update u USING (date) JOIN z_i60 r USING (date)
        WHERE p.trained_open >= p.origin_open OR p.trained_close >= p.origin_close
           OR f.issued <> p.origin_close OR f.last_label >= f.issued OR f.xgb_at>f.issued
           OR f.xgb_at>=y.open_ts OR u.issued<>r.issue OR u.last_label>=u.issued
           OR r.issue<>y.open_ts+interval '60 minutes' OR r."end"<>r.issue+interval '60 minutes'
           OR r.rv_trained>=r.issue OR u.xgb_at<>r.issue
           OR (f.status='OK' AND (f.opened<>p.ST19_1_0_open
               OR sign(f.forecast)<>sign(p.ST19_1_0_close-p.ST19_1_0_open)))
    """).fetchone()[0] == 0, 'AUDIT_TIME_LEAK')
    report = run/'reports'
    checks = read(report/'audit.json')
    verify_files(report, checks['files'])
    require(checks['raw'] == digest(run/'completed.json') and
            checks['plan'] == digest(run/'plan.json'), 'AUDIT_EVIDENCE')
    main = pd.read_csv(report/'prices.csv').query("scope=='matched'").set_index('model')
    df = pd.DataFrame(dict(actual=prices.cl-prices.op, F6=z['f6'].forecast,
                          WITHOUT_XGB=z['f6'].no_xgb))
    for k in seed.PRICES:
        df[k] = z['prices'][k+'_close']-z['prices'][k+'_open']
    db.register('movements', df)
    verified = {}
    for model in ['F6', 'WITHOUT_XGB', *seed.PRICES]:
        row = db.sql(f"""
           SELECT count(*) AS n, sum((sign(actual)=sign({model}))::INT) AS sign_hits,
             sum((sign(actual)=sign({model}) AND abs(actual-{model})<=abs({model})/20)::INT) AS good,
             avg(abs(actual-{model})) AS mean_absolute, avg(abs(abs(actual)-abs({model}))) AS size_mae,
             min(abs(actual-{model})), max(abs(actual-{model})), median(abs(actual-{model})),
             stddev_pop(abs(actual-{model}))
           FROM movements WHERE F6 IS NOT NULL AND {model} IS NOT NULL
        """).fetchone()
        target = main.loc[model, ['n', 'sign', 'green', 'mae', 'size_mae', 'min', 'max', 'median', 'std']]
        np.testing.assert_allclose(row, target.to_numpy(float), rtol=1e-11, atol=1e-10, err_msg=model)
        verified[model] = list(row)
    risk = pd.read_csv(report/'risks.csv').query("scope=='common'").set_index('id')
    for name in seed.RISKS:
        row = db.sql(f"""
          SELECT count(*),sum((({name}>=0.5)=(target>previous))::INT)
          FROM z_i60 WHERE XGB IS NOT NULL AND R2_BASE IS NOT NULL AND OPEN_RATIO IS NOT NULL
          AND target IS NOT NULL AND previous IS NOT NULL
        """).fetchone()
        np.testing.assert_equal(list(row), risk.loc[name, ['n', 'hits']].astype(int).tolist())
        verified[name] = list(row)
    db.close()
    info = dict(utc=now(), program=digest(Path(__file__)), plan=checks['plan'],
                validated='NUMERICAL_ONLY', source=mark['source'], days=len(prices),
                m1_file=mark['inputs']['m1.parquet'], endpoints=int(prices[['op', 'cl']].size),
                measured_i60=int(rv.rv.notna().sum()), checks=verified)
    save(output, info)
    print('INDEPENDENT_CHECK', info['days'], info['endpoints'], info['measured_i60'])


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    for n in ('base', 'run', 'output'):
        a.add_argument(n, type=Path)
    audit(**vars(a.parse_args()))
