"""Shared loader: Matt's v2 dataset on a per-minute grid, his day split, and hall capacities.

Everything downstream indexes time as an absolute minute number counted from midnight of the
first day in the dataset. Array position [hall code, minute] holds the number of free machines,
or NaN where the v2 dataset has no row (the hall did not exist yet, or a lag was missing).

The 10-minute grid every model forecasts on is every tenth column of the per-minute grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = ("washers", "dryers")
STEP = 10                 # minutes between forecast steps
DAY = 1440                # minutes in a day
STEPS_PER_DAY = DAY // STEP

PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT / "data"
V2_CSV = DATA_DIR / "machine_counts_per_minute_v2.csv"
CACHE = DATA_DIR / "grid_cache.npz"
SPLIT_CSV = PROJECT / "matt_day_split.csv"
CAPACITY_CSV = PROJECT.parent / "matts stuff" / "models" / "hall_capacity.csv"

LONG_HISTORY_HALLS = (1, 5, 11)   # Bousfield, FAR, Orchard Downs
BOUSFIELD = 1


@dataclass
class LaundryData:
    counts: dict[str, np.ndarray]   # kind -> float32 [n_codes, n_days * 1440], NaN = no row
    cap: dict[str, np.ndarray]      # kind -> float32 [n_codes], NaN for halls not in the dataset
    halls: np.ndarray               # hall codes present in the dataset (17 of them)
    hall_names: dict[int, str]
    day0: int                       # days since 1970-01-01 of the first day
    day_set: np.ndarray             # [n_days] of "fit" / "validation" / "test"

    @property
    def n_days(self) -> int:
        return len(self.day_set)

    @property
    def n_minutes(self) -> int:
        return self.n_days * DAY

    def days(self, *sets: str) -> np.ndarray:
        """Day numbers belonging to any of the named sets."""
        return np.nonzero(np.isin(self.day_set, sets))[0]

    def date(self, day: int | np.ndarray) -> np.ndarray:
        return (np.asarray(day) + self.day0).astype("datetime64[D]")

    def minute_set(self) -> np.ndarray:
        """[n_minutes] set name of the day each minute falls on."""
        return np.repeat(self.day_set, DAY)

    def grid10(self, kind: str) -> np.ndarray:
        """Counts on the 10-minute grid: [n_codes, n_days * 144]. Column j is minute 10 * j."""
        return self.counts[kind][:, ::STEP]

    def fraction10(self, kind: str) -> np.ndarray:
        """Fraction of machines free on the 10-minute grid."""
        return self.grid10(kind) / self.cap[kind][:, None]

    # ---- calendar fields of an absolute minute (same definitions as Matt's columns) ----
    def weekday(self, t: np.ndarray) -> np.ndarray:
        """0 = Monday ... 6 = Sunday."""
        return (np.asarray(t) // DAY + self.day0 + 3) % 7      # 1970-01-01 was a Thursday

    @staticmethod
    def hour(t: np.ndarray) -> np.ndarray:
        return (np.asarray(t) // 60) % 24

    @staticmethod
    def minute_of_day(t: np.ndarray) -> np.ndarray:
        return np.asarray(t) % DAY

    def timestamp(self, t: np.ndarray) -> np.ndarray:
        return (np.asarray(t, dtype=np.int64) + self.day0 * DAY).astype("datetime64[m]")


def _read_v2() -> tuple[dict[str, np.ndarray], int]:
    df = pd.read_csv(V2_CSV, usecols=["timestamp", "hall"] + ["%s_available" % k for k in KINDS])
    m = (pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M")
         .to_numpy().astype("datetime64[m]").astype(np.int64))
    day0 = int(m.min() // DAY)
    minute = m - day0 * DAY
    hall = df["hall"].to_numpy()
    n_codes, n_minutes = int(hall.max()) + 1, int(minute.max() // DAY + 1) * DAY
    counts = {}
    for k in KINDS:
        g = np.full((n_codes, n_minutes), np.nan, dtype=np.float32)
        g[hall, minute] = df["%s_available" % k].to_numpy()
        counts[k] = g
    return counts, day0


def load(use_cache: bool = True) -> LaundryData:
    """Load the dataset. The first call reads the CSV (about 10 s) and writes a cache."""
    if use_cache and CACHE.exists() and CACHE.stat().st_mtime > V2_CSV.stat().st_mtime:
        z = np.load(CACHE)
        counts, day0 = {k: z[k] for k in KINDS}, int(z["day0"])
    else:
        counts, day0 = _read_v2()
        if use_cache:
            np.savez(CACHE, day0=day0, **counts)

    n_codes, n_minutes = counts[KINDS[0]].shape
    n_days = n_minutes // DAY
    halls = np.nonzero(~np.isnan(counts[KINDS[0]]).all(axis=1))[0]

    capacity = pd.read_csv(CAPACITY_CSV).set_index("hall")
    cap = {}
    for k in KINDS:
        c = np.full(n_codes, np.nan, dtype=np.float32)
        c[halls] = capacity.loc[halls, k].to_numpy()
        cap[k] = c
    names = {int(h): str(capacity.loc[h, "hall_name"]) for h in halls}

    split = pd.read_csv(SPLIT_CSV)
    sday = pd.to_datetime(split["date"]).to_numpy().astype("datetime64[D]").astype(np.int64) - day0
    day_set = np.full(n_days, "", dtype=object)
    day_set[sday] = split["split"].to_numpy()
    assert (day_set != "").all(), "a day in the dataset is missing from matt_day_split.csv"
    return LaundryData(counts=counts, cap=cap, halls=halls, hall_names=names, day0=day0, day_set=day_set)
