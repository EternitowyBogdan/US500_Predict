"""Synthetic archive and edge-case tests. No submitted prices, private exports or network."""
from decimal import Decimal
import lzma

import numpy as np
import pandas as pd
import pytest

from scripts import vol_extension as x, vol_later_scores as s
from scripts.later_pipeline import commands
from us500.core import ONE, schedule


def candle(path, day, side, gap=4, wrong=False, jump=0):
    data = np.zeros(1440, dtype=x.CANDLE)
    data['seconds'] = np.arange(1440)*60
    if wrong:
        data['seconds'][23] = 444
    values = np.arange(1440)+1150000+jump
    for name, shift in [('open', 0), ('close', 1), ('high', 5), ('low', -3)]:
        data[name] = values+shift
    data['volume'] = .75
    data['volume'][gap] = 0.
    f = path/f'{day.date()}-{side}.bi5'
    f.write_bytes(lzma.compress(data.tobytes(), format=lzma.FORMAT_ALONE))
    return f


def test_independent_minute_decoders(tmp_path):
    p = candle(tmp_path, x.FIRST, 'BID')
    candle(tmp_path, x.FIRST, 'ASK', jump=2)
    both = x.read_pair(tmp_path, x.FIRST)
    assert len(both) == 1439
    start = x.FIRST.tz_localize('UTC')
    assert start+4*ONE not in both.index
    assert both.loc[start, 'b_open'] == 1150 and both.loc[start, 'a_close'] == 1150.003
    raw = s.scalar_file(p, x.FIRST)
    key = int(start.timestamp()*1000)
    assert raw[key] == (Decimal('1150'), Decimal('1150.001'))
    assert key+240000 not in raw and len(raw) == len(both)
    assert x.overlap(both, both.copy())['prices'] == len(both)*8
    for col, code in [('b_high', 'PRICES'), ('a_volume', 'VOLUME')]:
        bad = both.copy()
        bad.loc[start, col] += .00001
        with pytest.raises(ValueError, match='SOURCE_'+code):
            x.overlap(both, bad)
    with pytest.raises(ValueError, match='SOURCE_MINUTES'):
        x.overlap(both, both.iloc[1:])


def test_archive_rejects_bad_time_and_trailing_bytes(tmp_path):
    f = candle(tmp_path, x.FIRST, 'BID', wrong=True)
    with pytest.raises(ValueError, match='BI5_TIME'):
        x.bi5(f, x.FIRST, 'b')
    with pytest.raises(ValueError, match='SECOND_TIME'):
        s.scalar_file(f, x.FIRST)
    f = candle(tmp_path, x.FIRST, 'BID')
    f.write_bytes(f.read_bytes()+b'junk')
    with pytest.raises(ValueError, match='BI5_LENGTH'):
        x.bi5(f, x.FIRST, 'b')


def test_missing_side_is_not_a_zero_or_a_midpoint(tmp_path):
    candle(tmp_path, x.FIRST, 'BID')
    with pytest.raises(ValueError, match='EXTRA_COVERAGE'):
        x.list_quotes(tmp_path)
    candle(tmp_path, x.FIRST, 'ASK', gap=6)
    with pytest.raises(ValueError, match='BI5_SIDE_MATCH'):
        x.read_pair(tmp_path, x.FIRST)
    candle(tmp_path, x.FIRST, 'ASK', jump=-2)
    with pytest.raises(ValueError, match='SPREAD_OR_CLOCK'):
        x.read_pair(tmp_path, x.FIRST)
    candle(tmp_path, x.FIRST, 'ASK', jump=2)
    inventory = x.list_quotes(tmp_path)
    assert len(inventory) == 17 and sum(i['available'] for i in inventory) == 1
    assert len(x.additional_tape(tmp_path, inventory)) == 1439


def test_time_fence_always_restored():
    assert x.source.END == x.THROUGH
    with pytest.raises(TypeError):
        with x.archive_dates():
            assert x.source.END == x.LAST
            raise TypeError
    assert x.source.END == x.THROUGH


def test_same_class_does_not_hide_changed_values():
    f = pd.DataFrame({'a': [.5, .4, np.nan, 1.]})
    assert x.verify_prefix(f, f.iloc[:3], 'prob') == 3
    for changed in [.499999999, .6, np.nan]:
        g = f.iloc[:3].copy()
        g.loc[0, 'a'] = changed
        with pytest.raises(AssertionError):
            x.verify_prefix(f, g, 'prob')
    with pytest.raises(ValueError, match='PREFIX_DATES'):
        x.verify_prefix(f, f.iloc[1:], 'price')


def test_short_session_and_missing_exit():
    c = schedule(x.LAST, x.LAST)
    t = int(c.open.iloc[0].timestamp()*1000)
    v = int(c.close.iloc[0].timestamp()*1000)-60000
    assert v == t+209*60000
    b = {t: (Decimal('100'), Decimal('99')), v: (Decimal('98'), Decimal('99')),
         t+239*60000: (Decimal('101'), Decimal('102'))}
    a = {k: (p+1, q+1) for k, (p, q) in b.items()}
    assert s.price_labels(c, b, a, None).iloc[0] == -1
    for period in (240, 15, 60):
        assert np.isnan(s.price_labels(c, b, a, period).iloc[0])
    del a[v]
    assert np.isnan(s.price_labels(c, b, a, None).iloc[0])


def test_insufficient_horizon_keeps_every_model_but_no_accuracy():
    t = pd.DataFrame({'eligible': np.zeros(17, dtype=bool)})
    selection = dict(level=s.LEVEL[1], direction=s.SIGN[3])
    levels, sign = s.common(t, {}, selection, None)
    assert len(sign) == len(s.SIGN) and len(levels) == len(s.LEVEL)
    assert levels.qlike.isna().all() and sign.accuracy.isna().all()
    for data in (levels, sign):
        assert data.n.sum() == 0 and data.selected.sum() == 1


def test_paired_only_counts_matching_dates():
    y = pd.DataFrame({'actual': [1., 0., 0., 1., np.nan], 'eligible': [True]*4+[False]})
    p = dict(prob=pd.DataFrame({'XGB': [.5, .4, .9, .3, .7]}),
             control=pd.DataFrame({'OPEN_RATIO': [0., np.nan, 0., 0., 1.]}))
    table, path = s.controls(p, y)
    row = table.iloc[0]
    assert row.n == 3 and row.xgb_only == 1 and row.other_only == 1 and row.neither == 1
    assert path.correct.isna().sum() == 2 and path.binary.all()
    assert row.advantage == 0


def test_no_overwrite_or_dependent_inputs(tmp_path):
    src, base, price, rv, run, out = [tmp_path/k for k in ('src', 'base', 'price', 'rv', 'run', 'out')]
    args = [src, base, price, rv, run, out]
    with pytest.raises(FileNotFoundError):
        commands(*args)
    (src/'later/duka').mkdir(parents=True)
    for f in [src/'later/rv/provenance.json', base/'frozen.json', price/'replay.json',
              rv/'study/scored.json', rv/'diagnostic/paths.parquet']:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    steps = commands(*args)
    assert steps[0][1][0] == 'freeze' and steps[1][1][0] == 'predict'
    assert [q[0] for q in steps[-2:]] == ['vol_later_scores', 'later_view']
    for target in (out, src/'new', rv/'new', price/'new', base, out/'inside'):
        with pytest.raises(FileExistsError):
            commands(src, base, price, rv, target, out)



def test_renderer_is_local_and_escapes_payload():
    from scripts.later_view import render
    html = render({'x': '</script><img src=x>'})
    assert "connect-src 'none'" in html and '__EXTRA_DATA__' not in html
    assert '</script><img' not in html and r'\u003c/script\u003e' in html
    assert 'http://' not in html and 'https://' not in html and 'fetch(' not in html
    assert 'data-code' in html and 'id="inventory"' in html


def test_attestation_before_results(tmp_path):
    from scripts.later_view import verified
    from us500.core import digest, save
    for j, name in enumerate(('frozen', 'opened', 'issued', 'scored')):
        save(tmp_path/(name+'.json'), {'utc': j, 'frozen': 'not the original'})
    with pytest.raises(FileNotFoundError):
        verified(tmp_path)
    (tmp_path/'frozen.sha256').write_text('0'*64, encoding='ascii')
    with pytest.raises(ValueError, match='EXTRA_HASH'):
        verified(tmp_path)
    (tmp_path/'frozen.sha256').write_text(digest(tmp_path/'frozen.json'), encoding='ascii')
    with pytest.raises(ValueError, match='EXTRA_ORDER'):
        verified(tmp_path)


def test_control_reference_cannot_silently_change_availability():
    left = pd.DataFrame({'a': [0., np.nan, 1.]})
    old = left.copy()
    old.loc[1, 'a'] = 0.
    with pytest.raises(AssertionError):
        x.verify_prefix(left, old, 'control')

