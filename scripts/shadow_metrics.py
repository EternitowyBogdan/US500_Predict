"""Matched daily price and I60 results. No mixing of targets or of issue clocks."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import shadow_trial as trial
from scripts.shadow_seed import PRICES, RISKS
from scripts.shadow_guard import market_gate
from scripts.d24_matched import disjoint, panel_report
from us500.core import digest, now, read, require, save

PAIR = ('F6', *PRICES, 'WITHOUT_XGB', 'UP_MEDIAN63', 'LAST_PER_ISSUE')
REVISION = ('F6_UPDATE', 'WITHOUT_XGB_UPDATE', 'MARK_1030', 'FROZEN_F6', 'FROZEN_ST19')


def daily(real, pred):
    real, pred = np.broadcast_arrays(np.asarray(real, float), np.asarray(pred, float))
    ok = np.isfinite(real) & np.isfinite(pred)
    sign = np.sign(real) == np.sign(pred)
    lim = .05 * abs(pred)
    green = sign & (real >= pred-lim) & (real <= pred+lim)
    error = pred-real
    return dict(correct=np.where(ok, sign, np.nan), green=np.where(ok, green, np.nan),
                limit=lim, signed_error=error, error=abs(error), size_error=abs(abs(pred)-abs(real)))


def prices(z):
    p, y, f, u, v = (z[k] for k in ('prices', 'truth', 'f6', 'update', 'i60'))
    d = y.c-y.o
    models = {'F6': (f.opened, f.closing, f.forecast, f.status)}
    for k in PRICES:
        a, b = p[k+'_open'], p[k+'_close']
        models[k] = (a, b, b-a, 'OK')
    for k, delta in [('WITHOUT_XGB', f.no_xgb), ('UP_MEDIAN63', f.naive)]:
        models[k] = (f.opened, f.opened+delta, delta, f.status)
    models['LAST_PER_ISSUE'] = (p.ref_open, p.ref_close, p.ref_close-p.ref_open, 'OK')
    models['F6_UPDATE'] = (u.opened, u.closing, u.forecast, u.status)
    models['WITHOUT_XGB_UPDATE'] = (u.opened, u.opened+u.no_xgb, u.no_xgb, u.status)
    models['MARK_1030'] = (u.opened, v.first_mark, v.first_mark-u.opened,
                           np.where(v.first_m1, 'OK', 'INCOMPLETE_FIRST_HOUR'))
    models['FROZEN_F6'] = models['F6']
    models['FROZEN_ST19'] = models[PRICES[0]]
    out = []
    for k, (a, b, raw, status) in models.items():
        updated = k in REVISION
        issued = u.issued if updated and not k.startswith('FROZEN') else p.origin_close
        fc = raw.where(np.asarray(status) == 'OK') if not isinstance(status, str) else raw
        good = fc.notna() & y.eligible
        r = pd.DataFrame(dict(model=k, clock='UPDATE' if updated else 'D24', issued=issued, status=status,
            opened=a, closing=b, forecast=fc, actual=d, valid=good, **daily(d, fc)), index=y.index)
        r['open_error'], r['close_error'] = abs(a-y.o), abs(b-y.c)
        # A known intraday open is not an ex ante opening prediction.
        if updated:
            r['open_error'] = np.nan
        r['fresh'] = (p.age_open == 0) & (p.age_close == 0)
        out.append(r)
    return pd.concat(out).rename_axis('date').reset_index()


def confusion(obs, pred):
    tp, tn = int(((obs > 0) & (pred > 0)).sum()), int(((obs < 0) & (pred < 0)).sum())
    fp, fn = int(((obs < 0) & (pred > 0)).sum()), int(((obs > 0) & (pred < 0)).sum())
    den = float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**.5
    positive, negative = int((obs > 0).sum()), int((obs < 0).sum())
    return dict(balanced_pct=50.*(tp/positive+tn/negative) if positive*negative else np.nan,
        mcc=(tp*tn-fp*fn)/den if den and positive+negative == tp+tn+fp+fn else np.nan,
        up_pct=100.*positive/len(obs), pred_up_pct=100.*(pred > 0).mean())


def aggregate(frame, scope, denominator):
    f = frame.loc[frame.valid]
    require(len(f) and f.date.is_unique and f.model.nunique() == 1, 'PRICE_SET')
    n = len(f)
    return dict(model=f.model.iloc[0], clock=f.clock.iloc[0], scope=scope, n=n, total=denominator,
        coverage=100.*n/denominator, sign=int(f.correct.sum()), sign_pct=100.*f.correct.mean(),
        green=int(f.green.sum()), green_pct=100.*f.green.mean(), green_all_pct=100.*f.green.sum()/denominator,
        min=f.error.min(), max=f.error.max(), mae=f.error.mean(), median=f.error.median(),
        std=f.error.std(ddof=0), size_mae=f.size_error.mean(), bias=f.signed_error.mean(),
        open_mae=f.open_error.mean(), close_mae=f.close_error.mean(),
        **confusion(f.actual, f.forecast))


def price_tables(rows, y):
    out, periods = [], []
    for mode, keys in [('D24', PAIR), ('UPDATE', REVISION)]:
        g = rows[rows.clock == mode]
        use = g.pivot(index='date', columns='model', values='valid')
        common = use.index[use.all(axis=1)]
        for k in keys:
            f = g[g.model == k]
            shared = f.loc[f.date.isin(common)]
            out.append(aggregate(f, 'available', len(y)))
            out.append(aggregate(shared, 'matched', len(y)))
            if mode == 'UPDATE':
                native = use.index[use[['F6_UPDATE', 'WITHOUT_XGB_UPDATE', 'MARK_1030']].all(axis=1)]
                if k in REVISION[:3]:
                    out.append(aggregate(f[f.date.isin(native)], 'at_1030', len(y)))
            if mode == 'D24':
                for label, h in [('fresh', shared.fresh), ('closure', ~shared.fresh)]:
                    if h.any():
                        out.append(aggregate(shared[h], label, int((f.fresh if label == 'fresh' else ~f.fresh).sum())))
                # Cash comparison is an independent mark on the supplied SPX history.
                for label, ok in [('SPX', y.spx_available), ('SPX_clean', y.clean)]:
                    same = shared.set_index('date').loc[lambda s: s.index.isin(y.index[ok])].copy()
                    if not len(same):
                        continue
                    ref = y.loc[same.index]
                    same['actual'] = ref.spx_c-ref.spx_o
                    for name, val in daily(same.actual, same.forecast).items():
                        same[name] = val
                    same['open_error'] = abs(same.opened-ref.spx_o)
                    same['close_error'] = abs(same.closing-ref.spx_c)
                    out.append(aggregate(same.reset_index(), label, len(y)))
            for key, block in shared.groupby(shared.date.dt.to_period('Q')):
                periods.append(aggregate(block, str(key), int((y.index.to_period('Q') == key).sum())))
    return pd.DataFrame(out), pd.DataFrame(periods)


def bootstrap(differences, reps=trial.NBOOT, size=trial.BLOCK, seed=trial.SEED):
    """Circular blocks preserve calendar gaps. Positive always favours F6."""
    arr = np.asarray(differences, dtype=float)
    n, m = arr.shape
    valid = np.isfinite(arr).all(axis=1)
    require(n >= size and valid.sum() >= size and m == 3, 'BOOTSTRAP_DATA')
    rng = np.random.default_rng(seed)
    means = np.empty((reps, m))
    for start in range(0, reps, 400):
        k = min(reps-start, 400)
        bases = rng.integers(n, size=(k, (n+size-1)//size, 1))
        sampled = ((bases + np.arange(size)) % n).reshape(k, -1)[:, :n]
        means[start:start+k] = np.nanmean(np.where(valid[:, None], arr, np.nan)[sampled], axis=1)
    require(np.isfinite(means).all(), 'EMPTY_RESAMPLE')
    a = .05/(2*m)
    lo, hi = np.quantile(means, [a, 1-a], axis=0)
    return pd.DataFrame(dict(test=['green_vs_ST19_pp', 'size_vs_ST19_pts', 'size_vs_ablation_pts'],
        estimate=arr[valid].mean(axis=0), lower=lo, upper=hi, n=int(valid.sum()),
        block=size, reps=reps, confidence_each=1-2*a, passed=lo > 0))


def evidence(rows):
    a, b, c = [rows[rows.model == model].set_index('date') for model in ('F6', PRICES[0], 'WITHOUT_XGB')]
    require(a.index.equals(b.index) and a.index.equals(c.index) and a.index.is_monotonic_increasing,
            'UNMATCHED_DATES')
    usable = a.valid & b.valid & c.valid
    require(all(a.correct[usable] == b.correct[usable]), 'DIRECTION_NOT_INHERITED')
    return bootstrap(np.column_stack([100.*(a.green-b.green), b.size_error-a.size_error,
                                      c.size_error-a.size_error]))


def risk_tables(v):
    stricter = v.common & v.complete & v.apply(market_gate, axis=1).eq('OBSERVED')
    output, pairs = [], []
    for label, mask in [('common', v.common), ('complete', stricter), ('disjoint', disjoint(v))]:
        scores, _, comparison = panel_report(v, mask, label)
        for k in RISKS[:2]:
            target, forecast = v.target[mask], v[k+'_variance'][mask]
            ratio = target/forecast
            scores.loc[scores.id == k, 'qlike'] = (ratio-np.log(ratio)-1).mean()
        output.append(scores)
        pairs.append(comparison)
    return pd.concat(output, ignore_index=True), pd.concat(pairs, ignore_index=True)


def evaluate(dest):
    mark = read(dest/'plan.json')['config']
    require(mark['code'] == trial.source() and mark['protocol'] == trial.recipe(), 'UNREGISTERED_METRICS')
    z = trial.outputs(dest)
    folder = dest/'reports'
    folder.mkdir(exist_ok=False)
    rows = prices(z)
    stats, quarters = price_tables(rows, z['truth'])
    ci = evidence(rows)
    rv, pairs = risk_tables(z['i60'])
    data = dict(daily=rows, prices=stats, quarterly=quarters, paired=ci, risks=rv, risk_pairs=pairs)
    for k, tab in data.items():
        tab.to_csv(folder/(k+'.csv'), index=False, lineterminator='\n', encoding='utf-8-sig')
    save(folder/'audit.json', dict(utc=now(), plan=digest(dest/'plan.json'), raw=digest(dest/'completed.json'),
        decision='HOLD' if ci.passed.all() else 'REJECTED_IMPROVEMENT', promotion=False,
        matches=int(stats.query("model=='F6' and scope=='matched'").n.iloc[0]),
        files={p.name: digest(p) for p in sorted(folder.glob('*.csv'))}))
    print(stats.query("scope in ['matched','at_1030']")[['model', 'scope', 'n', 'sign', 'green', 'mae',
          'size_mae', 'close_mae']].round(4).to_string(index=False))
    print(ci[['test', 'estimate', 'lower', 'upper']].round(5).to_string(index=False))
    print(rv[['id', 'scope', 'n', 'hits', 'pct']].round(3).to_string(index=False))
    return data


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('dest', type=Path)
    evaluate(a.parse_args().dest)
