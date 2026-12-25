"""Optional reporting extension. Never fits models or supplies a decision to the engine."""
import argparse
import base64
from pathlib import Path
import numpy as np
import pandas as pd
from us500.core import digest, read, require, save, now
from us500.metrics import direction
from us500.checks import null_max
from us500.lock import verify, verify_files

# Dates fixed before unsealing: the last day in the earlier two-sided study
# splits the new evaluation into a time-overlap segment and the additional days.
BREAK = pd.Timestamp('2026-05-22')
YEARS = tuple(str(i) for i in range(2020, 2027))


def encode_signs(mat):
    """Two bits per direction, with zero preserved for unissued forecasts."""
    x = np.asarray(mat)
    require(x.ndim == 2 and np.isin(x, [-1, 0, 1]).all(), 'SIGN_DOMAIN')
    a = (x.T + 1).astype('uint8')
    packed = np.zeros((a.shape[0], (a.shape[1]+3)//4), dtype='uint8')
    for j in range(4):
        col = a[:, j::4]
        packed[:, :col.shape[1]] |= col << (2*j)
    return base64.b64encode(packed.tobytes()).decode('ascii')


def decode_signs(payload, n):
    require(n > 0, 'SESSION_COUNT')
    packed = np.frombuffer(base64.b64decode(payload, validate=True), dtype='uint8').reshape(-1, (n+3)//4)
    vals = np.stack([(packed >> (j*2)) & 3 for j in range(4)], axis=2)
    a = vals.reshape(len(packed), -1)[:, :n].astype('int8').T - 1
    require(np.max(a) <= 1, 'BAD_DIRECTION')
    return a


def period_masks(calendar):
    ix = calendar.index
    result = {yr:ix.year == int(yr) for yr in YEARS}
    result.update(warm=ix.year < 2023, dev=(ix.year >= 2023) & (ix.year <= 2025),
                  since=ix.year >= 2023, all=np.ones(len(ix), bool),
                  overlap=(ix.year == 2026) & (ix <= BREAK), extra=ix > BREAK,
                  complete=(ix.year == 2026) & (calendar.expected == calendar.observed).values
                           & calendar.has_pre.values)
    return result


def summarize(signs, y, periods):
    """All eligible days form the denominator, even when a model has no forecast."""
    require(signs.index.equals(y.index) and signs.columns.is_unique and signs.index.is_unique, 'AXES')
    matrix = signs.to_numpy()
    truth = y.to_numpy(dtype=float)
    require(np.isin(truth[np.isfinite(truth)], [-1, 0, 1]).all(), 'LABEL_DOMAIN')
    require(np.isin(matrix, [-1, 0, 1]).all(), 'SIGN_DOMAIN')
    eligible = np.isfinite(truth)
    correct = (matrix == truth[:, None]) & (matrix != 0)
    issued = matrix != 0
    fields, info = {}, {}
    for period, mask in periods.items():
        keep = np.asarray(mask, dtype=bool) & eligible
        hits = correct[keep].sum(0)
        n = int(keep.sum())
        require(n > 0, 'EMPTY_PERIOD '+period)
        count = issued[keep].sum(0)
        fields[period+'_hits'] = hits
        fields[period+'_n'] = np.full(len(hits), n)
        fields[period+'_issued'] = count
        fields[period+'_accuracy'] = hits/n
        fields[period+'_coverage'] = count/n
        fields[period+'_required'] = np.full(len(hits), (3*n+3)//4)
        fields[period+'_absent'] = n-count
        fields[period+'_up_hits'] = correct[keep & (truth > 0)].sum(0)
        fields[period+'_down_hits'] = correct[keep & (truth < 0)].sum(0)
        info[period] = dict(n=n, days=int(np.sum(mask)), required=(3*n+3)//4,
             up=int((truth[keep] > 0).sum()), down=int((truth[keep] < 0).sum()),
             flat=int((truth[keep] == 0).sum()), maximum=int(hits.max()),
             maximum_ids=signs.columns[hits == hits.max()].tolist(), goal_count=int((hits*4 >= 3*n).sum()),
             distinct=int(len({r.tobytes() for r in matrix[keep].T})),
             quantiles=np.quantile(hits/n, [.05,.25,.5,.75,.95]).tolist())
    out = pd.DataFrame(fields, index=signs.columns)
    out.index.name = 'id'
    return out, info


def matching_columns(scores, board, group):
    for col in ('hits', 'n', 'issued'):
        prev = board.loc[scores.index, 'emitted' if col == 'issued' else col]
        require(np.array_equal(scores[group+'_'+col].values, prev.to_numpy()), 'BOARD_'+group+'_'+col)


def spread_sensitivity(day, predictions, key, periods):
    out = []
    for period in ('dev','2026','all'):
        mask = day.eligible.to_numpy(bool) & periods[period]
        z = day.loc[mask]
        up = (z.bc - z.ao).round(6) > 0
        down = (z.bo - z.ac).round(6) > 0
        require(not (up & down).any(), 'CROSSED_SIDE')
        mid = z.y.to_numpy()
        for name in (key, 'A5', 'UP'):
            side = predictions.loc[mask, name].to_numpy()
            hits = (mid == side) & (side != 0)
            after = ((side == 1) & up.to_numpy()) | ((side == -1) & down.to_numpy())
            require((~after | hits).all(), 'SPREAD_SIGN')
            out.append(dict(period=period, id=name, n=int(mask.sum()), mid_hits=int(hits.sum()),
                positive_cross=int(after.sum()), positive_rate=after.mean(), neutral=int((~up & ~down).sum()),
                bid_disagreement=int((np.sign((z.bc-z.bo).round(6)) != mid).sum()),
                ask_disagreement=int((np.sign((z.ac-z.ao).round(6)) != mid).sum())))
    return pd.DataFrame(out)


def full(lab, early, dest):
    manifest = verify(lab)
    key = manifest['champions']['primary']
    release = read(lab/'test/receipt.json')
    require(release['manifest'] == digest(lab/'freeze.json'), 'FINAL_CHAIN')
    verify_files(lab/'test', release['hashes'])
    verify_files(early, read(early/'receipt.json')['files'])
    plan = read(early/'plan.json')
    require(plan['source'] == digest(lab/'transfer.json') and
            plan['stage'] == digest(lab/'stage/provenance.json'), 'WRONG_EARLY_REPLAY')
    meta = lab/'research/development'
    past = pd.read_csv(meta/'leaderboard.csv', index_col='id')
    future = pd.read_csv(lab/'test/forward/leaderboard.csv', index_col='id')
    prior = pd.read_parquet(early/'early.parquet')
    pr = pd.read_parquet(lab/'test/forward/OOF.parquet')
    v = pd.read_parquet(lab/'test/stage/labels.parquet')
    require(pr.columns.equals(prior.columns) and pr.index.equals(v.index) and
            pr.index[pr.index.year < 2022].equals(prior.index), 'DATE_ORDER')
    require(pr.loc[prior.index].isna().all().all(), 'DONT_REPLACE_FORECAST')
    require(pr.loc['2022':].notna().all().all(), 'INCOMPLETE_LEDGER')
    pr.loc[prior.index] = prior
    require(set(past.index) == set(future.index) == set(pr.columns), 'REGISTRY')
    signs = pd.DataFrame(direction(pr[past.index].to_numpy()).astype('int8'), columns=past.index, index=pr.index)
    check = pd.read_parquet(lab/'report/history/historical.parquet')
    require(check.index.equals(v.index), 'HISTORY_KEYS')
    for j in [key, 'UP', 'A5', 'HIST']:
        np.testing.assert_array_equal(signs[j].to_numpy(), check[j].to_numpy())
    cal = pd.concat([pd.read_csv(lab/'data'/part/'calendar.csv', index_col='date', parse_dates=['date'])
                     for part in ('development','sealed')])
    require(cal.index.equals(v.index) and np.array_equal(cal.eligible, v.eligible), 'CALENDAR')
    periods = period_masks(cal)
    scores, info = summarize(signs, v.y, periods)
    matching_columns(scores, past, 'dev')
    matching_columns(scores, future, '2026')
    spread = spread_sensitivity(v, signs, key, periods)
    for period, sample in info.items():
        col = scores[period+'_hits']
        sample['better_up'] = int((col > col.loc['UP']).sum())
        sample['better_a5'] = int((col > col.loc['A5']).sum())
        sample['better_both'] = int((col > max(col.loc['A5'], col.loc['UP'])).sum())
    dest.mkdir(exist_ok=False, parents=True)
    scores.to_csv(dest/'all_metrics.csv')
    signs.to_parquet(dest/'signs.parquet', compression='zstd')
    cal['actual'] = v.y
    cal.to_csv(dest/'calendar.csv')
    spread.to_csv(dest/'crossed_return.csv',index=False)
    subset = periods['2026'] & cal.eligible.to_numpy()
    checks = pd.DataFrame([null_max(v.y[subset].values, pr.loc[subset, past.index], v.ord[subset].values,
                                   key, baseline=control, repeats=10000, size=k)
                           for control in ('UP','A5') for k in (5,10,20)])
    checks.to_csv(dest/'max_signs.csv',index=False)
    summary = past[['family', 'title', 'algo']].copy()
    summary.insert(0, 'kolejnosc_rozwoju', np.arange(len(summary))+1)
    summary.insert(0, 'wskazany', summary.index == key)
    for code, label in [('2026','test'),('dev','rozwoj'),('since','od_2023'),('all','pelna_historia'),
                        ('warm','nauka'), ('overlap','test_do_22_maja'), ('extra','test_od_26_maja'),
                        ('complete','test_pelne_minuty')]+[(s,s) for s in YEARS[:-1]]:
        for src, dst in [('accuracy','trafnosc'),('hits','trafienia'),('n','ocenialne'),('issued','prognozy')]:
            summary[label+'_'+dst] = scores[code+'_'+src]
    extra = future.loc[summary.index, ['balanced','recall_up','recall_down','brier','roc_auc','lo','hi',
                                       'delta_UP','delta_A5','p_adjusted']].add_prefix('test_')
    summary = summary.join(extra)
    summary['test_brakujace_do_75'] = (info['2026']['required']-scores['2026_hits']).clip(lower=0)
    summary['test_osiagniete_75'] = scores['2026_hits']*4 >= info['2026']['n']*3
    summary.to_csv(dest/'wszystkie_lata.csv', index_label='id', sep=';', decimal=',', encoding='utf-8-sig')
    full = cal[['eligible','actual','expected','observed','has_pre','early_close']].copy()
    full['okres'] = np.select([cal.index.year < 2023, cal.index.year < 2026], ['nauka','rozwoj'], default='test')
    original = list(dict.fromkeys([key, manifest['champions']['local_rank_leader'], manifest['champions']['best_acc'],
         'A1','A2','A3','A4','A5','A6','A6_GB','A7','F501','F502','F502P','D22','S10','D16','S17','S24','UP','HIST']))
    full[original] = signs[original]
    full.to_csv(dest/'dni.csv',index_label='data', sep=';',decimal=',',encoding='utf-8-sig')
    pack = encode_signs(signs.to_numpy())
    np.testing.assert_array_equal(decode_signs(pack, len(signs)), signs.to_numpy())
    payload = dict(dates=cal.index.strftime('%Y-%m-%d').tolist(),
        truth=np.where(cal.eligible, cal.actual, 9).astype('int8').tolist(), codes=pack,
        complete=periods['complete'].astype(int).tolist(), order=list(past.index), groups=info,
        counts=checks.to_dict(orient='records'), spreads=spread.to_dict(orient='records'), split=str(BREAK.date()))
    save(dest/'payload.json',payload)
    save(dest/'summary.json',info)
    save(dest/'receipt.json', dict(utc=now(), script=digest(Path(__file__)), source=digest(lab/'freeze.json'),
         early=digest(early/'receipt.json'), prediction_rows=int(len(signs.columns)*cal.eligible.sum()),
         hashes={f.name:digest(f) for f in dest.iterdir() if f.is_file()}))
    print('MATCH', len(signs), len(signs.columns), int(cal.eligible.sum()), key, flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('run', type=Path)
    args.add_argument('early', type=Path)
    args.add_argument('out', type=Path)
    p = args.parse_args()
    full(p.run, p.early, p.out)
