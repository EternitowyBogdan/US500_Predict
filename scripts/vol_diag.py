"""Post-selection sensitivity checks. These never feed the frozen ranking or its tests."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scripts.vol_study import FOLDS, confirmed, limited, files
from scripts.vol_spec import ALL, CORE, RV_BLOCKS, SPECTRA
from scripts.vol_models import guarded_fit, standard, tree_booster, duan, column_set
from scripts.vol_sources import load_tape, external
from scripts.vol_measure import production_panel, HORIZONS
from scripts.vol_features import design
from scripts.vol_tests import stationary_weights
from scripts.vol_scores import subsets
from us500.core import read, digest, save, require, now
from us500.lock import verify_files


def replay_xgb(x, y, previous):
    """Refit without tuning. Only past train-fold errors calibrate the sign."""
    n = len(y)
    bounds = [int(y.index.searchsorted(v)) for v in FOLDS]+[n, len(x)]
    pred = np.full(len(x), np.nan)
    require(x.index[:n].equals(y.index) and x.index[n:].equals(previous.index), 'SENSITIVITY_CLOCK')
    for start, stop in zip(bounds, bounds[1:]):
        train = limited(y, start, 1)
        tr = guarded_fit(train, start, 1)
        a, b = standard(x, tr, np.arange(start, stop))
        z = np.log(train.target.to_numpy()[tr])
        model = tree_booster('regression', 'XGB').fit(a, z)
        pred[start:stop] = duan(z, model.predict(a), model.predict(b))
    keep = limited(y, n, 1).eligible.to_numpy(bool) & np.isfinite(pred[:n])
    errors = np.sort(np.log(y.target.to_numpy()[keep])-np.log(pred[:n][keep]))
    require(len(errors) >= 30 and np.isfinite(errors).all(), 'CALIBRATION_ERRORS')
    forecast = pd.Series(pred[n:], index=previous.index).where(previous.notna())
    cutoff = np.log(previous/forecast)
    counts = len(errors)-np.searchsorted(errors, cutoff, side='right')
    prob = pd.Series((1.+counts)/(2.+len(errors)), index=previous.index).where(previous.notna())
    return forecast, prob


def open_rules(op, y, previous):
    """Two deliberately simple rules. No prediction if the opening is missing."""
    n = len(y)
    require(y.index.equals(op.index[:n]) and previous.index.equals(op.index[n:]), 'OPEN_CLOCK')
    mature = limited(y, n, 1)
    tr = guarded_fit(mature, n, 1)
    tr = tr[op.iloc[tr].gt(0).to_numpy()]
    train = mature.iloc[tr]
    multiplier = float(np.median(train.target/op.iloc[tr]))
    valid = op.iloc[n:].gt(0) & previous.gt(0)
    out = pd.DataFrame(index=previous.index)
    out['OPEN_RATIO'] = ((op.iloc[n:]*multiplier) > previous).astype(float).where(valid)
    x = np.log(pd.concat([op, pd.concat([train.previous, previous]).reindex(op.index)], axis=1))
    q = n+np.flatnonzero(valid)
    a, b = standard(x, tr, q)
    logit = LogisticRegression(C=1., max_iter=500).fit(a, train.actual.astype(int))
    out.loc[valid, 'OPEN_LOGIT'] = logit.predict_proba(b)[:, 1]
    require(train.end.max() < y.issue.iloc[-1], 'OPEN_RULE_IMMATURE')
    return out, dict(multiplier=multiplier, n=len(tr), last_label=train.end.max())


def phase_table(target, hit, h):
    """Fix the same calendar origin for all phase offsets, including those with no valid pair."""
    m = target.eligible.to_numpy(bool)
    require(len(hit) == len(m) and not hit[m].isna().any(), 'PHASE_SUPPORT')
    out = []
    for phase in range(2*h):
        take = m & ((np.arange(len(m)) % (2*h)) == phase)
        out.append(dict(step=2*h, phase=phase, n=int(take.sum()), hits=int(hit[take].sum()),
                        accuracy=hit[take].mean()))
    require(sum(s['n'] for s in out) == int(m.sum()), 'MISSING_PHASE')
    return out


def contrast(base, challengers, truth, h):
    """Gain and CI are for base minus challenger, on pairwise identical times."""
    reference = (base >= .5).eq(truth.actual)
    ready = truth.eligible & base.notna()
    masks = list(subsets(truth, h))[:3] + [('both_disjoint', dict(subsets(truth, h))['both_disjoint'])]
    out = []
    for period, mask in masks:
        cache = {}
        for variant, values in challengers.items():
            support = (ready & mask & values.notna()).to_numpy()
            n = int(support.sum())
            if not n:
                continue
            hits = (values >= .5).eq(truth.actual)
            diff = (reference.astype(float)-hits.astype(float)).to_numpy()[support]
            lo, hi = np.nan, np.nan
            if period == 'both' and n >= 20*h:
                key = support.tobytes()
                if key not in cache:
                    cache[key] = stationary_weights(support, max(10, h*2))
                lo, hi = np.quantile(cache[key]@diff, [.025, .975])
            out.append(dict(period=period, variant=variant, n=n, base_hits=reference[support].sum(),
                            hits=hits[support].sum(), base_accuracy=reference[support].mean(),
                            accuracy=hits[support].mean(), delta=diff.mean(), lower=lo, upper=hi,
                            won=int((diff == 1).sum()), lost=int((diff == -1).sum())))
    return out


def check_scores(folder):
    stamps = [read(folder/(x+'.json')) for x in ('frozen', 'issued', 'scored')]
    require(stamps[0]['utc'] < stamps[1]['utc'] < stamps[2]['utc'] and
            stamps[2]['frozen'] == digest(folder/'frozen.json') and
            stamps[2]['issued'] == digest(folder/'issued.json'), 'SCORE_SEAL')
    verify_files(folder/'results', stamps[2]['files'])
    return stamps[0]['selection']


def diagnose(inputs, tape, study, destination):
    confirmed(inputs, tape, study)
    selection = check_scores(study)
    destination.mkdir(parents=True, exist_ok=False)
    all_dates = pd.read_parquet(study/'results/dates.parquet')
    comparisons, phases, series = [], [], []
    meta = {}
    for key, h in HORIZONS.items():
        tgt = all_dates.loc[all_dates.horizon == key].set_index('session_date')
        side = pd.read_parquet(study/'predictions'/key/'prob.parquet')
        previous = tgt.previous
        label = selection[key]['direction']
        base = side[label]
        y = pd.read_parquet(study/'learn'/key/'clock.parquet')
        train = limited(y, len(y), h)
        tr = guarded_fit(train, len(y), h)
        require(base.index.equals(tgt.index) and train.end.iloc[tr].max() < tgt.issue.min(), 'DIAG_FENCE')
        pivot = train.target.iloc[tr].median()
        checks = side[['LOGIT', 'HAR', 'VIX_FIT', 'B_CFD']].copy()
        checks['PAST_MEDIAN'] = (previous < pivot).astype(float).where(previous.notna())
        meta[key] = dict(median=pivot, train_n=len(tr))
        if key == 'I60':
            data = design(production_panel(load_tape(tape, True), True), external(inputs/'rv', True), key)
            cols = column_set(data, ALL)
            variants = dict(FULL=cols, NO_EOD=column_set(data, CORE+RV_BLOCKS+SPECTRA),
                            NO_OPEN=[k for k in cols if not k.startswith('clock_now_')])
            for name, names in variants.items():
                level, p = replay_xgb(data.x[names], y, previous)
                if name == 'FULL':
                    original = pd.read_parquet(study/'predictions'/key/'level.parquet')
                    np.testing.assert_allclose(level, original.XGB, atol=1.e-10, rtol=1.e-9, equal_nan=True)
                    np.testing.assert_allclose(p, side.XGB, atol=1.e-12, rtol=0., equal_nan=True)
                    meta[key]['replay'] = 'MATCH'
                    if label != 'XGB':
                        checks['XGB'] = p
                else:
                    checks['XGB_'+name] = p
            simple, meta[key]['open'] = open_rules(data.x.clock_now_rv, y, previous)
            checks = checks.join(simple)
            # One additional comparison, identical dates for every opening-based rule.
            checks['XGB_LOCAL_MATCH'] = checks.XGB_NO_EOD.where(simple.OPEN_LOGIT.notna())
        for row in contrast(base, checks, tgt, h):
            comparisons.append(dict(horizon=key, selected=label, **row))
        hit = (base >= .5).eq(tgt.actual).where(tgt.eligible).astype(float)
        for row in phase_table(tgt, hit, h):
            phases.append(dict(horizon=key, selected=label, **row))
        series.append(checks.assign(horizon=key, selected_id=label, selected_probability=base,
                                    actual=tgt.actual, eligible=tgt.eligible).rename_axis('date').reset_index())
    for name, frame in [('checks', pd.DataFrame(comparisons)), ('phase', pd.DataFrame(phases)),
                        ('paths', pd.concat(series, ignore_index=True))]:
        frame.to_parquet(destination/(name+'.parquet'), index=False)
    save(destination/'diagnostics.json', dict(utc=now(), status='POST_HOC', meta=meta,
        program=digest(Path(__file__)), scored=digest(study/'scored.json'), tables=files(destination)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'tape', 'study', 'destination'):
        cli.add_argument(name, type=Path)
    diagnose(**vars(cli.parse_args()))

