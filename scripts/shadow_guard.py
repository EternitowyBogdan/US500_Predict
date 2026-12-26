"""Independent, fail-closed data quality decisions for forecast-only records.

There is no execution state and no trading interface. A reference issued during
a closure is research only. Never report the old quote as a current quote.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from us500.core import ROOT, ONE, read, require

MODE = 'SHADOW'
DECISION = 'NO_TRADE'
DELAY = pd.Timedelta(seconds=90)
MAX_GAP = pd.Timedelta(days=5)
ACCEPTABLE = frozenset(('OBSERVED', 'CLOSED_LAST_ONLY'))
_SPREAD = float(read(ROOT/'profiles/risk.json')['max_entry_spread_points'])


def quote_state(calendar, due, anchor):
    """Require a just-closed minute or the last completed XNYS session.

    The latter is allowed only as a labelled historical state in a scheduled
    closure. It never counts as a fresh quote and is never forward-filled.
    """
    if pd.isna(anchor) or pd.isna(due):
        return 'NO_QUOTE'
    if anchor > due:
        return 'FUTURE_BAR'
    if anchor == due:
        return 'OBSERVED'
    if due-anchor > MAX_GAP:
        return 'STALE_QUOTE'
    j = calendar.open.searchsorted(due, side='right')-1
    if j >= 0 and calendar.close.iloc[j] <= anchor:
        return 'CLOSED_LAST_ONLY'
    return 'STALE_QUOTE'


def clock_gate(due, posted, cutoff, available):
    """Never backdate an observation. Posting lag is logged independently."""
    if any(pd.isna(k) for k in (due, posted, cutoff, available)):
        return 'TIME_UNAVAILABLE'
    if posted < due:
        return 'NOT_DUE'
    if cutoff > due or available > posted:
        return 'FUTURE_DATA'
    if posted-due > DELAY:
        return 'MISSED_DEADLINE'
    return 'ON_TIME' if posted == due else 'WITHIN_GRACE'


def market_gate(row):
    """Availability of I60 inputs only. No result or future candle is consulted."""
    if not bool(row.input_ready):
        return 'MISSING_I60_INPUT'
    if not (np.isfinite(row.first_mark) and row.first_mark > 0 and
            np.isfinite(row.first_spread) and row.first_spread >= 0):
        return 'BAD_FIRST_HOUR'
    if row.first_spread*row.first_mark/1.e4 > _SPREAD:
        return 'SPREAD_VETO'
    return 'OBSERVED'


def forecast_gate(calendar, p, vol_record):
    for side in ('open', 'close'):
        state = quote_state(calendar, p['origin_'+side], p['anchor_'+side])
        if state not in ACCEPTABLE:
            return state
        if not (p['trained_'+side] < p['origin_'+side]):
            return 'LATE_TRAINING_LABEL'
    if vol_record is None:
        return 'MISSING_I60_INPUT'
    check = market_gate(vol_record)
    return 'OK' if check == 'OBSERVED' else check


def decision(validated):
    require(type(validated) is bool, 'GUARD_STATE')
    return {'mode': MODE, 'decision': DECISION, 'risk_pln': 0, 'orders': 0,
            'data': 'FORECAST_ONLY' if validated else 'BLOCKED'}
