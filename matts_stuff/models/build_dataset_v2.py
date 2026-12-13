"""Build machine_counts_per_minute_v2.csv from machine_counts_per_minute.csv.

Adds to every row:
  washers_available_10m_ago, dryers_available_10m_ago             counts 10 minutes earlier
  washers_available_fraction_10m_ago, dryers_..._fraction_10m_ago  fractions 10 minutes earlier
  washers_busy, dryers_busy        1 when 30% or fewer machines are free right now
                                   (a classifier TARGET only, never a feature: it is the answer)

10-minute lags: machine_running_counts.py builds lags with shift(n) on a continuous
1-minute index per hall, so "n minutes ago" = the same hall's row at timestamp - n.
A (hall, minute) -> row lookup table does that here; the existing 30-minute columns are
rebuilt the same way and checked for an exact match before anything is written.

Only complete rows are kept (the same rows the model scripts keep after dropna), so the
model scripts' date-based split is unchanged.
Memory: compact dtypes and an integer lookup table instead of pandas merges (~1 GB peak).
"""
import os
import time

import numpy as np
import pandas as pd

SRC, DST = "machine_counts_per_minute.csv", "machine_counts_per_minute_v2.csv"
BUSY = 0.3        # busy = 30% or fewer machines free (best soft-blend level in busy_routing.py)
KINDS = ("washers", "dryers")
t0 = time.perf_counter()

# ---- read with compact dtypes ----------------------------------------------
header = pd.read_csv(SRC, nrows=0).columns
dtypes = {c: np.float32 for c in header if c != "timestamp"}
dtypes.update({c: np.int16 for c in ("minute", "hour", "day", "day_of_week", "month", "hall")})
raw = pd.read_csv(SRC, dtype=dtypes)
print("read %d rows" % len(raw))

minute_no = (pd.to_datetime(raw["timestamp"], format="%Y-%m-%d %H:%M")
             .to_numpy().astype("datetime64[m]").astype(np.int64))
minute_no -= minute_no.min()
hall = raw["hall"].to_numpy()

# (hall, minute) -> row number; -1 where the hall has no row that minute
lookup = np.full((hall.max() + 1, minute_no.max() + 1), -1, dtype=np.int32)
lookup[hall, minute_no] = np.arange(len(raw), dtype=np.int32)
assert (lookup >= 0).sum() == len(raw), "duplicate (hall, minute) rows"


def lagged(col, n):
    """col's value for the same hall n minutes earlier (NaN if no such row)."""
    prev = np.where(minute_no >= n, lookup[hall, np.maximum(minute_no - n, 0)], -1)
    vals = raw[col].to_numpy()
    return np.where(prev >= 0, vals[np.maximum(prev, 0)], np.float32(np.nan)).astype(np.float32)


for k in KINDS:
    for col, ref in (("%s_available" % k, "%s_available_30m_ago" % k),
                     ("%s_available_fraction" % k, "%s_available_fraction_30m_ago" % k)):
        a, b = lagged(col, 30), raw[ref].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)]), ref
print("check: rebuilt 30-minute lags match the existing columns exactly")
for k in KINDS:
    raw["%s_available_10m_ago" % k] = lagged("%s_available" % k, 10)
    raw["%s_available_fraction_10m_ago" % k] = lagged("%s_available_fraction" % k, 10)
del lookup, minute_no, hall

# ---- same rows as the model scripts -----------------------------------------
keep = raw.notna().all(axis=1).to_numpy()
df = raw.loc[keep].reset_index(drop=True)
del raw
print("kept %d complete rows (dropped %d)" % (len(df), (~keep).sum()))

# ---- busy flag --------------------------------------------------------------
cap = pd.read_csv("hall_capacity.csv").set_index("hall")
for k in KINDS:
    capacity = cap[k].reindex(df["hall"]).to_numpy()
    df["%s_busy" % k] = (df["%s_available" % k].to_numpy() <= BUSY * capacity).astype(np.int8)
    print("%s: busy on %.2f%% of rows" % (k, 100 * df["%s_busy" % k].mean()))

# ---- write ------------------------------------------------------------------
lead = list(df.columns[:11])                          # timestamp ... fractions, as before
lags = ["%s_available%s_%dm_ago" % (k, f, n) for f in ("", "_fraction") for k in KINDS
        for n in (10, 30, 60, 90)]
df = df[lead + lags + ["washers_busy", "dryers_busy"]]
for c in df.columns:                                  # whole-number columns stay whole
    if c.endswith("_available") or (c.endswith("_ago") and "fraction" not in c):
        df[c] = df[c].astype(np.int16)
tmp = DST + ".tmp"
df.to_csv(tmp, index=False, chunksize=200_000)
os.replace(tmp, DST)
print("wrote %s: %d rows x %d columns (%.0fs)"
      % (DST, len(df), df.shape[1], time.perf_counter() - t0))
