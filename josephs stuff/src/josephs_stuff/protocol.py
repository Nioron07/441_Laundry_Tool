"""Matt's rest-of-day protocol: which origins are forecast, and how forecasts are scored.

Every model in the comparison is scored by `score`, on origins made by `make_origins`.

Origins: every hour from 00:00 to 22:00 on each scored day, for every hall. An origin counts
only if the dataset has a row for that hall at the origin and at each 10-minute mark back to
80 minutes before it (the history Matt's trees need).

Forecast: 10-minute steps from the origin to 23:50, at most 143 steps.

Score: convert to machines, clip to [0, capacity], round with np.round, absolute error against
the real count. A step is scored only if the dataset has a row for it. The overall MAE pools
every scored (origin, step) point; it is not an average of per-hall or per-horizon means.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import BOUSFIELD, DAY, KINDS, LONG_HISTORY_HALLS, STEP, LaundryData

MAX_STEPS = 143                      # 00:00 origin -> 00:10 ... 23:50
HISTORY_STEPS = 9                    # the origin and the 8 marks before it (80 minutes)
ORIGIN_HOURS = np.arange(23)         # 00:00 ... 22:00
REPORT_HORIZONS = (10, 30, 60, 120, 180, 360, 720)   # minutes


@dataclass
class Origins:
    hall: np.ndarray       # [n] hall code
    t0: np.ndarray         # [n] absolute minute of the origin
    day: np.ndarray        # [n] day number of the origin
    n_steps: np.ndarray    # [n] steps from the origin to 23:50
    n_dropped: int         # candidate origins without the required history

    def __len__(self) -> int:
        return len(self.hall)

    def subset(self, mask: np.ndarray) -> "Origins":
        return Origins(self.hall[mask], self.t0[mask], self.day[mask], self.n_steps[mask], self.n_dropped)

    def step_times(self) -> np.ndarray:
        """[n, 143] absolute minute of every forecast step (including steps past 23:50)."""
        return self.t0[:, None] + STEP * np.arange(1, MAX_STEPS + 1)[None, :]

    def step_mask(self) -> np.ndarray:
        """[n, 143] True for steps at or before 23:50 of the origin's day."""
        return np.arange(1, MAX_STEPS + 1)[None, :] <= self.n_steps[:, None]


def make_origins(data: LaundryData, days: np.ndarray, hours: np.ndarray = ORIGIN_HOURS) -> Origins:
    day, hall, hour = [a.ravel() for a in np.meshgrid(np.asarray(days), data.halls, hours, indexing="ij")]
    t0 = day * DAY + 60 * hour
    ok = np.ones(len(t0), dtype=bool)
    ref = data.counts[KINDS[0]]            # v2 rows are complete, so one kind decides existence
    for j in range(HISTORY_STEPS):
        t = t0 - STEP * j
        ok &= (t >= 0) & ~np.isnan(ref[hall, np.maximum(t, 0)])
    n_steps = (day * DAY + DAY - STEP - t0) // STEP
    return Origins(hall[ok], t0[ok], day[ok], n_steps[ok], int((~ok).sum()))


def to_machines(pred: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Shared post-processing: clip to [0, capacity], round to whole machines."""
    return np.round(np.clip(pred, 0, cap))


@dataclass
class Score:
    """Errors of one model on one set of origins. Arrays are [n_origins, 143]."""
    origins: Origins
    err: dict[str, np.ndarray]       # kind -> absolute error in machines, NaN where not scored
    signed: dict[str, np.ndarray]    # kind -> prediction minus actual, NaN where not scored

    def n_points(self, kind: str) -> int:
        return int(np.isfinite(self.err[kind]).sum())

    def mae(self, kind: str, origin_mask: np.ndarray | None = None) -> float:
        e = self.err[kind] if origin_mask is None else self.err[kind][origin_mask]
        return float(np.nanmean(e))

    def overall(self) -> dict[str, float]:
        return {k: self.mae(k) for k in KINDS}

    def by_horizon(self, horizons=REPORT_HORIZONS) -> pd.DataFrame:
        cols = [h // STEP - 1 for h in horizons]
        return pd.DataFrame({k: np.nanmean(self.err[k][:, cols], axis=0) for k in KINDS},
                            index=pd.Index(horizons, name="horizon_min"))

    def by_hall(self, data: LaundryData) -> pd.DataFrame:
        rows = []
        for h in data.halls:
            m = self.origins.hall == h
            if m.any():
                rows.append({"hall": int(h), "name": data.hall_names[int(h)], "origins": int(m.sum()),
                             **{"%s_mae" % k: self.mae(k, m) for k in KINDS},
                             **{"%s_points" % k: int(np.isfinite(self.err[k][m]).sum()) for k in KINDS}})
        return pd.DataFrame(rows).set_index("hall")

    def by_group(self) -> pd.DataFrame:
        long = np.isin(self.origins.hall, LONG_HISTORY_HALLS)
        groups = {"Bousfield": self.origins.hall == BOUSFIELD, "3 long-history halls": long,
                  "14 short-history halls": ~long, "All halls": np.ones(len(self.origins), dtype=bool)}
        rows = []
        for name, m in groups.items():
            rows.append({"group": name, "origins": int(m.sum()),
                         **{"%s_mae" % k: self.mae(k, m) for k in KINDS},
                         **{"%s_points" % k: int(np.isfinite(self.err[k][m]).sum()) for k in KINDS}})
        return pd.DataFrame(rows).set_index("group")


def actuals(data: LaundryData, origins: Origins, kind: str) -> np.ndarray:
    """[n, 143] real counts at each forecast step; NaN past 23:50 or where the dataset has no row."""
    t = origins.step_times()
    inside = origins.step_mask()
    a = data.counts[kind][origins.hall[:, None], np.minimum(t, data.n_minutes - 1)]
    return np.where(inside, a, np.nan)


def score(data: LaundryData, origins: Origins, pred: dict[str, np.ndarray]) -> Score:
    """Score forecasts given in machines (not yet clipped or rounded), shape [n_origins, 143].

    Entries past 23:50 are ignored. A missing (NaN) prediction at a step that should be scored
    is an error, so that no model can skip hard points.
    """
    err, signed = {}, {}
    for k in KINDS:
        p = np.asarray(pred[k], dtype=np.float64)
        assert p.shape == (len(origins), MAX_STEPS), "%s forecasts must be [n_origins, %d]" % (k, MAX_STEPS)
        a = actuals(data, origins, k)
        scored = np.isfinite(a)
        assert np.isfinite(p[scored]).all(), "%s: missing prediction at a scored step" % k
        cap = data.cap[k][origins.hall][:, None]
        diff = np.where(scored, to_machines(np.where(scored, p, 0.0), cap) - np.where(scored, a, 0.0), np.nan)
        signed[k] = diff
        err[k] = np.abs(diff)
    return Score(origins, err, signed)
