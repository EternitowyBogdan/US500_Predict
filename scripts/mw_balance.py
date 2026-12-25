"""Post-hoc sensitivity to the class prior. The frozen forecasts and main evaluation stay unchanged."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from us500.core import digest, read, save, now, require, read_bars
from us500.lock import verify_files
from us500.metrics import direction, hit, block_report
from scripts.fixed_experiment import period_masks, checks, hashes
from scripts.fixed_metrics import clean
from scripts.mw_study import TARGETS, IDS, confirm, training_labels, PROTOCOL
from scripts.mw_models import prior


def cuts(labels):
    out = {}
    require(max(labels.index.year) <= 2024 and labels.iloc[-1].isna().all(), 'PAST_ONLY')
    for key in TARGETS:
        y = labels[key]
        ok = y.isin([-1., 1.])
        out[key] = dict(threshold=prior((y.loc[ok].values > 0).astype(float)),
                        train_n=int(ok.sum()), positives=int((y.loc[ok] > 0).sum()))
    return out


def margin_sign(v, cutoff):
    require(0 < cutoff < 1, 'CUT')
    return np.where(np.isfinite(v), np.where(v >= cutoff, 1, -1), 0)


def summary(scores, target, reference, threshold, ords, strict):
    """Report a single alternative threshold. Do not select or refit anything."""
    require(np.isfinite(target).all() and len(scores) == len(target) == len(reference) == len(ords),
            'TARGET_SHAPE')
    base = direction(scores.values)
    alternative = margin_sign(scores.values, threshold)
    alt_hits = (alternative == target[:, None]) & (target[:, None] != 0)
    orig = hit(target, scores.values)
    control = hit(target, reference).astype(float)
    require(np.all((base == 0) == (alternative == 0)), 'COVERAGE_CHANGED')
    diff = block_report(alt_hits-control[:, None], ords, B=5000)
    compare = block_report(alt_hits.astype(float)-orig.astype(float), ords, B=5000)
    tpr, tnr = alt_hits[target > 0].mean(0), alt_hits[target < 0].mean(0)
    book = pd.DataFrame(dict(
        threshold=threshold, id=scores.columns, n=len(target), base_hits=orig.sum(0), hits=alt_hits.sum(0),
        changed=(alternative != base).sum(0), accuracy=alt_hits.mean(0), balanced=.5*(tpr+tnr),
        recall_up=tpr, recall_down=tnr, delta_A5=alt_hits.mean(0)-control.mean(),
        gain_lo=diff['lo'], gain_hi=diff['hi'], p_wide=np.minimum(1., diff['p']*(
            PROTOCOL['family_size']+len(TARGETS)*len(IDS))),
        delta_base=alt_hits.mean(0)-orig.mean(0), base_lo=compare['lo'], base_hi=compare['hi'],
        strict_n=int(strict.sum()), strict_base_hits=orig[strict].sum(0),
        strict_base_a5_hits=int(control[strict].sum())))
    for i, key in enumerate(scores):
        y = scores[key].to_numpy()
        positive = int(np.sum((y >= threshold) & (target > 0)))
        negative = int(np.sum((y < threshold) & (target < 0)))
        require(positive+negative == book.hits.iloc[i], 'ALT_RECOUNT')
    return book


def run(root, dest):
    confirm(root, dest)
    out = dest/'sensitivity'
    out.mkdir(exist_ok=False)
    y = training_labels(root, read_bars(root/'learn/M1.parquet'))
    threshold = cuts(y)
    note = dict(utc=now(), source=digest(Path(__file__)), rules=threshold,
            term='Replace 0.5 by the smoothed training fraction of up days, once per horizon for all methods.',
            strict='Separate check of original threshold where every pre-open M5 return and regular M1 exists',
            posthoc='After inspecting primary scores. No reselection. Never an independent test or account.',
            correction='A5 vs all, four horizons, original and sensitivity classifications, 5-session blocks.',
            size=PROTOCOL['family_size']+len(TARGETS)*len(IDS),
            baseline=digest(dest/'scored.json'), forecasts=digest(dest/'issued.json'))
    save(out/'plan.json', note)
    checks(root)
    verify_files(dest/'results', read(dest/'scored.json')['files'])
    true = pd.read_parquet(root/'independent.parquet')
    cal = pd.read_csv(root/'blind/calendar.csv', index_col='date', parse_dates=['date'])
    prior_quality = pd.read_csv(dest/'predictions/coverage.csv', index_col='date', parse_dates=['date'])
    strict = cal.observed.eq(cal.expected) & prior_quality.observed_128.eq(128)
    arrays = []
    for key in TARGETS:
        raw = pd.read_parquet(dest/'predictions'/(key+'.parquet'))
        target = true['oc' if key == 'full' else key]
        ref = pd.read_parquet(root/'predictions'/(key+'.parquet'), columns=['A5'])
        require(raw.index.equals(true.index) and true.index.equals(strict.index) and
                raw.index.equals(ref.index), 'SENSITIVITY_DATES')
        for period, mask in period_masks(raw.index).items():
            eligible = mask & target.notna().values
            table = summary(raw.loc[eligible], target.values[eligible], ref.A5.values[eligible],
                            threshold[key]['threshold'], np.flatnonzero(eligible), strict.values[eligible])
            arrays.append(table.assign(horizon=key, period=period))
    data = pd.concat(arrays, ignore_index=True)
    main = pd.read_parquet(dest/'results/scores.parquet')
    same = data.merge(main, on=['horizon', 'id', 'period'], validate='one_to_one')
    require(len(same) == len(main) == len(data) and (same.base_hits == same.hits_y).all(), 'ORIGINAL_INTACT')
    data.to_parquet(out/'alternative.parquet', index=False)
    save(dest/'sensitivity.json', clean(dict(utc=now(), files=hashes(out), matched=len(data))))
    print('MW_SENSITIVITY', len(data), 'previous results unchanged', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    cli.add_argument('extension', type=Path)
    args = cli.parse_args()
    run(args.base, args.extension)

