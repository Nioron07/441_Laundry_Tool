"""Shared data loading and feature engineering for stack_gb.py / recursive_eval.py.

Data: machine_counts_per_minute_v2.csv (build_dataset_v2.py), same rows and the same
date-based train/test split (GroupShuffleSplit 0.2, seed 42) as every other script, plus
the 15% validation days inside training used for early stopping.

Extra features (computed here, never stored in the dataset):
  <kind>_typical   mean available fraction for this hall, weekday and hour over a set of
                   days (a Typical object), leaving the row's own day out if it is in the set.
                   Missing cells fall back to the hall's mean.
  <kind>_dev       10-minute lag minus the typical value for the target time
  <kind>_trend     10-minute lag minus 30-minute lag
data.typical is built from all training days (used for final models and test days: test days
are never in it). stack_gb's out-of-fold loop builds one Typical per fold WITHOUT that fold's
days, so held-out days never reach the fold's base models through the averages.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

DATA = "machine_counts_per_minute_v2.csv"
SEED = 42
KINDS = ("washers", "dryers")
TIME = ["minute", "hour", "day", "day_of_week", "month", "hall"]
LAGS = (10, 30, 60, 90)
LAG_COLS = ["%s_available_fraction_%dm_ago" % (k, L) for k in KINDS for L in LAGS]
OLD_FEATURES = TIME + LAG_COLS                      # blend_gb / grid_gb_mae inputs
EXTRA = ["%s_%s" % (k, s) for s in ("typical", "dev", "trend") for k in KINDS]
NEW_FEATURES = OLD_FEATURES + EXTRA


def ftypes(features):
    return ["c" if c == "hall" else "q" for c in features]


def predict(booster, X, features, base_margin=None):
    """Predict with a Booster on a numpy matrix whose columns are `features`.
    base_margin: per-row starting value the trees add to (used by the meta-models)."""
    return booster.predict(xgb.DMatrix(X, feature_types=ftypes(features), enable_categorical=True,
                                       base_margin=base_margin))


def matrix(cols, names):
    return np.column_stack([np.asarray(cols[n], dtype=np.float32) for n in names])


def time_features(minute):
    """Calendar inputs for absolute minutes (minutes since 1970-01-01 00:00, local naive)."""
    d = minute.astype("datetime64[m]")
    month_start = d.astype("datetime64[M]")
    day = minute // 1440
    return {"minute": (minute % 60).astype(np.float32),
            "hour": ((minute // 60) % 24).astype(np.float32),
            "day": ((d.astype("datetime64[D]") - month_start.astype("datetime64[D]")).astype(np.int64) + 1).astype(np.float32),
            "day_of_week": ((day + 3) % 7).astype(np.float32),            # 1970-01-01 was a Thursday
            "month": (month_start.astype(np.int64) % 12 + 1).astype(np.float32)}


def cell_of(hall, minute):
    """hall x weekday x hour cell number."""
    return (hall * 7 + (minute // 1440 + 3) % 7) * 24 + (minute // 60) % 24


class Typical:
    """Typical-day fractions from the rows `idx` of `data` (leave-own-day-out lookups)."""

    def __init__(self, data, idx):
        self.n_cells = data.n_cells
        n_halls = data.n_halls
        h, mins = data.hall[idx], data.abs_min[idx]
        cell = cell_of(h, mins)
        dk = (mins // 1440) * self.n_cells + cell
        self.dk_keys, inv = np.unique(dk, return_inverse=True)
        self.cell_n = np.bincount(cell, minlength=self.n_cells)
        self.dk_n = np.bincount(inv)
        self.cell_sum, self.dk_sum, self.hall_mean = {}, {}, {}
        for k in KINDS:
            f = data.frac[k][idx].astype(np.float64)
            self.cell_sum[k] = np.bincount(cell, weights=f, minlength=self.n_cells)
            self.dk_sum[k] = np.bincount(inv, weights=f)
            self.hall_mean[k] = (np.bincount(h, weights=f, minlength=n_halls)
                                 / np.maximum(np.bincount(h, minlength=n_halls), 1))

    def at(self, kind, hall, minute):
        hall = np.asarray(hall, dtype=np.int64)
        cell = cell_of(hall, minute)
        key = (minute // 1440) * self.n_cells + cell
        pos = np.clip(np.searchsorted(self.dk_keys, key), 0, len(self.dk_keys) - 1)
        own = self.dk_keys[pos] == key
        num = self.cell_sum[kind][cell] - np.where(own, self.dk_sum[kind][pos], 0)
        den = self.cell_n[cell] - np.where(own, self.dk_n[pos], 0)
        out = np.where(den > 0, num / np.maximum(den, 1), self.hall_mean[kind][hall])
        return out.astype(np.float32)


class Data:
    def __init__(self, smoke=False):
        cols = (["timestamp"] + TIME + ["%s_available" % k for k in KINDS]
                + ["%s_available_fraction" % k for k in KINDS] + LAG_COLS + ["%s_busy" % k for k in KINDS])
        dtypes = {c: np.float32 for c in cols if c != "timestamp"}
        dtypes.update({c: np.int16 for c in TIME + ["%s_available" % k for k in KINDS]})
        dtypes.update({"%s_busy" % k: np.int8 for k in KINDS})
        df = pd.read_csv(DATA, usecols=cols, dtype=dtypes)
        self.cap = pd.read_csv("hall_capacity.csv").set_index("hall")

        dates = df["timestamp"].str[:10]
        self.abs_min = (pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M")
                        .to_numpy().astype("datetime64[m]").astype(np.int64))
        df.drop(columns="timestamp", inplace=True)
        self.day_no = self.abs_min // 1440
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, groups=dates))
        sp, vp = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
                      .split(tr, groups=dates.iloc[tr]))
        del dates
        self.train_full = tr                              # never smoke-subsampled
        self.train_idx, self.test_idx, self.sub_idx, self.val_idx = tr, te, tr[sp], tr[vp]

        self.hall = df["hall"].to_numpy().astype(np.int64)
        self.n_halls = int(self.hall.max()) + 1
        self.n_cells = self.n_halls * 7 * 24
        self.counts = {k: df["%s_available" % k].to_numpy() for k in KINDS}
        self.frac = {k: df["%s_available_fraction" % k].to_numpy() for k in KINDS}
        self.capk = {k: self.cap[k].reindex(df["hall"]).to_numpy().astype(np.float32) for k in KINDS}
        keys = self.hall * 10 ** 9 + self.abs_min
        self._order = np.argsort(keys)
        self._keys = keys[self._order]
        assert (time_features(self.abs_min[:1000])["day_of_week"] == df["day_of_week"].to_numpy()[:1000]).all()

        self.typical = Typical(self, tr)
        self.df = df
        for c, v in self.extra_cols(np.arange(len(df)), self.typical).items():
            df[c] = v
        self.train_days = np.unique(self.day_no[tr])
        self.test_days = np.unique(self.day_no[te])
        if smoke:
            self.train_idx, self.test_idx, self.sub_idx, self.val_idx = (
                i[::20] for i in (self.train_idx, self.test_idx, self.sub_idx, self.val_idx))

    def extra_cols(self, idx, typical):
        """typical / dev / trend columns for rows idx using the given Typical."""
        out = {}
        for k in KINDS:
            typ = typical.at(k, self.hall[idx], self.abs_min[idx])
            lag10 = self.df["%s_available_fraction_10m_ago" % k].to_numpy()[idx]
            out["%s_typical" % k] = typ
            out["%s_dev" % k] = lag10 - typ
            out["%s_trend" % k] = lag10 - self.df["%s_available_fraction_30m_ago" % k].to_numpy()[idx]
        return out

    def typical_at(self, kind, hall, minute):
        return self.typical.at(kind, hall, minute)

    def fetch(self, hall, minute):
        """Row index for each (hall, absolute minute); -1 where there is no row."""
        q = np.asarray(hall, dtype=np.int64) * 10 ** 9 + minute
        pos = np.clip(np.searchsorted(self._keys, q), 0, len(self._keys) - 1)
        return np.where(self._keys[pos] == q, self._order[pos], -1)

    def X(self, idx, features, typical=None):
        """Input matrix for rows idx; typical/dev/trend recomputed if a Typical is given."""
        cols = {c: self.df[c].to_numpy()[idx] for c in features if typical is None or c not in EXTRA}
        if typical is not None:
            cols.update(self.extra_cols(idx, typical))
        return matrix(cols, features)
