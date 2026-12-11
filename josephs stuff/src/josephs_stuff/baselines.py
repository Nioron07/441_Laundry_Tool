"""Matt's two model-free baselines, as he defines them.

Hold last value: the real count at the origin, carried forward unchanged to 23:50.

Typical day: the median count per hall, weekday and hour, taken over every per-minute row of
the training days, then rounded. A cell with no training rows falls back to the hall's median.
(A mean does not reproduce his dryer number.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import KINDS, LaundryData
from .protocol import MAX_STEPS, Origins


def hold_last(data: LaundryData, origins: Origins) -> dict[str, np.ndarray]:
    return {k: np.repeat(data.counts[k][origins.hall, origins.t0][:, None], MAX_STEPS, axis=1) for k in KINDS}


def typical_day_profile(data: LaundryData, train_sets: tuple[str, ...]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """kind -> (cell median [n_codes, 7, 24], hall median [n_codes]); NaN where there are no rows."""
    n_codes = data.counts[KINDS[0]].shape[0]
    train_minute = np.isin(data.minute_set(), train_sets)
    t = np.nonzero(train_minute)[0]
    weekday, hour = data.weekday(t), data.hour(t)
    out = {}
    for k in KINDS:
        cell = np.full((n_codes, 7, 24), np.nan)
        hall_med = np.full(n_codes, np.nan)
        for h in data.halls:
            v = data.counts[k][h, t]
            has = np.isfinite(v)
            if not has.any():
                continue
            s = pd.Series(v[has])
            g = s.groupby([weekday[has], hour[has]]).median()
            cell[h, g.index.get_level_values(0), g.index.get_level_values(1)] = g.to_numpy()
            hall_med[h] = s.median()
        out[k] = (cell, hall_med)
    return out


def typical_day(data: LaundryData, origins: Origins, train_sets: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Forecast = the training-day median for the target's hall, weekday and hour."""
    profile = typical_day_profile(data, train_sets)
    t = origins.step_times()
    weekday, hour = data.weekday(t), data.hour(t)
    hall = np.broadcast_to(origins.hall[:, None], t.shape)
    out = {}
    for k in KINDS:
        cell, hall_med = profile[k]
        p = cell[hall, weekday, hour]
        out[k] = np.where(np.isnan(p), hall_med[hall], p)
    return out
