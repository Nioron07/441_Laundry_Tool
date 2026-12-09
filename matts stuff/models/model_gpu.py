import warnings
from xgboost import XGBRegressor
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from datetime import datetime
import os

# ---- settings -------------------------------------------------------------
# How rows are split into train/test. Never split by row: adjacent minutes are
# almost identical, so a shuffled test minute has its neighbour in training.
#   "day"  -- hold out 20% of calendar days at random (GroupShuffleSplit by date).
#   "time" -- train on the earliest 80% of days, test on the latest 20%.
#             Closest to real use, but with this data the test days are
#             Aug-Oct 2026 while training has only the 3 halls that existed
#             before Aug 2026, so it mostly measures unseen halls.
#   "hall" -- hold out 20% of halls (GroupShuffleSplit by hall), to test halls
#             with no history at all.
SPLIT = "day"
TEST_SIZE = 0.2
SEED = 42
DEVICE = "cuda"   # "cpu" runs the same XGBoost models without a GPU
# Forests at least this deep run on the CPU even when DEVICE is "cuda". Each
# level doubles the number of nodes, and past ~depth 20 the GPU loses: measured
# on an RTX 3070 vs Ryzen 7 5700G (2.2M rows, 100 trees), depth 10 took 6 s on
# the GPU vs 14 s on the CPU, but depth 20 took 193 s vs 124 s.
CPU_FOREST_DEPTH = 20

OUT_DIR = "model_gpu output"   # log and charts go here
os.makedirs(OUT_DIR, exist_ok=True)

# one log per split, overwritten on each run so reruns don't stack up
LOG_PATH = os.path.join(OUT_DIR, "results_gpu_%s.log" % SPLIT)
_log = open(LOG_PATH, "w", encoding="utf-8", buffering=1)


def log(msg=""):
    """Everything this script would print goes to the log file instead."""
    _log.write(msg + "\n")


log("\n==== run started %s (split=%s, device=%s) ===="
    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), SPLIT, DEVICE))


# ---- GPU tree models ------------------------------------------------------
# scikit-learn trees are CPU-only, so these are XGBoost equivalents.
# XGBoost bins features into histograms (256 bins), so scores are close to the
# scikit-learn versions but not identical.
#
# The data is a pandas frame in CPU memory, so predict() copies it to the GPU
# and predicts there. XGBoost warns about that copy; it is harmless here, and
# avoiding it would mean holding the data on the GPU with CuPy.
warnings.filterwarnings(
    "ignore", message=r".*Falling back to prediction using DMatrix due to mismatched devices")

def _depth(max_depth):
    """max_depth=None means unlimited; XGBoost spells that max_depth=0, which
    is only allowed with the leaf-wise (lossguide) grow policy."""
    if max_depth is None:
        return {"max_depth": 0, "grow_policy": "lossguide", "max_leaves": 0}
    return {"max_depth": max_depth}


def gpu_tree(max_depth=None):
    """A single regression tree, like DecisionTreeRegressor: one boosting round
    with learning_rate=1 and no L2 penalty, so each leaf predicts the mean
    target of its training rows."""
    return XGBRegressor(n_estimators=1, learning_rate=1.0, reg_lambda=0.0,
                        tree_method="hist", device=DEVICE, **_depth(max_depth))


def gpu_forest(n_estimators, max_depth):
    """A random forest, like RandomForestRegressor: a single boosting round that
    grows n_estimators trees in parallel and averages them (XGBRFRegressor is
    deprecated in favour of this). Every feature is a split candidate
    (sklearn's regressor default), and each tree sees ~63% of rows, the share
    of unique rows a bootstrap sample contains. learning_rate and reg_lambda
    are XGBRFRegressor's old defaults. Deep forests go to the CPU (see
    CPU_FOREST_DEPTH)."""
    deep = max_depth is None or max_depth >= CPU_FOREST_DEPTH
    return XGBRegressor(n_estimators=1, num_parallel_tree=n_estimators,
                        learning_rate=1.0, reg_lambda=1e-5,
                        subsample=0.632, colsample_bynode=1.0,
                        tree_method="hist", device="cpu" if deep else DEVICE,
                        n_jobs=-1, **_depth(max_depth))


def model_slug(model):
    """Short filename-safe id, e.g. rf_n250_depth_10 / dtree_depth_none."""
    params = model.get_params()
    depth = params.get("max_depth")
    depth = "none" if not depth else str(depth)
    n_trees = params.get("num_parallel_tree") or 1
    if n_trees > 1:
        return "rf_n%d_depth_%s" % (n_trees, depth)
    return "dtree_depth_%s" % depth


# ---- data -----------------------------------------------------------------
df = pd.read_csv("machine_counts_per_minute.csv")
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

cap = pd.read_csv("hall_capacity.csv").set_index("hall")
washer_cap = cap["washers"]
dryer_cap = cap["dryers"]
# fraction targets are capacity-relative per hall, so they convert back to
# machines with that row's own hall capacity -- not a single global scale

AUX = ["hall", "washers_available", "dryers_available",
       "washers_available_fraction", "dryers_available_fraction"]


# ---- train/test split (computed once, shared by every trial and model) ----
dates = df["timestamp"].str[:10]
if SPLIT == "day":
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(gss.split(df, groups=dates))
elif SPLIT == "time":
    days = np.sort(dates.unique())
    cutoff = days[int(len(days) * (1 - TEST_SIZE))]
    is_test = (dates >= cutoff).to_numpy()
    train_idx, test_idx = np.flatnonzero(~is_test), np.flatnonzero(is_test)
elif SPLIT == "hall":
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(gss.split(df, groups=df["hall"]))
else:
    raise ValueError("SPLIT must be 'day', 'time' or 'hall', not %r" % SPLIT)

log("split=%s: train %d rows / %d days / %d halls, test %d rows / %d days / %d halls"
    % (SPLIT,
       len(train_idx), dates.iloc[train_idx].nunique(), df["hall"].iloc[train_idx].nunique(),
       len(test_idx), dates.iloc[test_idx].nunique(), df["hall"].iloc[test_idx].nunique()))
log("test days %s .. %s" % (dates.iloc[test_idx].min(), dates.iloc[test_idx].max()))

aux_train = df[AUX].iloc[train_idx]
aux_test = df[AUX].iloc[test_idx]


def score(name, kind, y_test_aux, preds, is_fraction, cap_series):
    """Report every trial as RMSE in whole machines against the true absolute count."""
    actual = y_test_aux["washers_available" if kind == "washers" else "dryers_available"]
    if is_fraction:
        capacity = cap_series.reindex(y_test_aux["hall"]).to_numpy()
        pred_machines = np.round(preds * capacity)
    else:
        pred_machines = np.round(preds)
    rmse = np.sqrt(mean_squared_error(actual, pred_machines))
    log("%s: %s" % (name, kind))
    log("    machines: MAE = %.4f, RMSE = %.4f, R2 = %.4f"
        % (mean_absolute_error(actual, pred_machines), rmse,
           r2_score(actual, pred_machines)))
    return rmse

trials = [
    ["No prior data (number)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available", "dryers_available"],
    ["No prior data (fraction)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available_fraction", "dryers_available_fraction"],
    ["30m prior data (number)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_60m_ago","washers_available_90m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available", "dryers_available"],
    ["30m prior data (fraction)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available_fraction", "dryers_available_fraction"],
    ["60m prior data (number)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp","washers_available_90m_ago","dryers_available_90m_ago","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available", "dryers_available"],
    ["60m prior data (fraction)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_90m_ago", "washers_available_fraction", "dryers_available_fraction"],
    ["90m prior data (number)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available", "dryers_available"],
    ["90m prior data (fraction)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction", "dryers_available_fraction"],
]
# Trees with no depth limit, depth 40 and depth 30 were dropped: they score
# identically and are the worst models on unseen days (evaluation review).
# Depth-20 forests keep only 100 trees: 250 and 500 trees scored within 0.01
# machines of 100 but would have taken most of the runtime (~4 of ~5 hours).
models = [
    gpu_tree(max_depth=20),
    gpu_tree(max_depth=10),
    gpu_forest(n_estimators=100, max_depth=20),
    gpu_forest(n_estimators=100, max_depth=10),
    gpu_forest(n_estimators=100, max_depth=5),
    gpu_forest(n_estimators=250, max_depth=10),
    gpu_forest(n_estimators=250, max_depth=5),
    gpu_forest(n_estimators=500, max_depth=10),
    gpu_forest(n_estimators=500, max_depth=5),
]

for spec in models:
    slug = model_slug(spec)
    log("\n---- %s (%s, device=%s) ----"
        % (slug, spec.__class__.__name__, spec.get_params()["device"]))
    results = []

    for data in trials:
        X = df.drop(columns=data[1:-2])
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        is_fraction = "fraction" in data[-2]

        for kind, target, cap_series in (
            ("washers", data[-2], washer_cap),
            ("dryers", data[-1], dryer_cap),
        ):
            model = clone(spec)
            model.fit(X_train, aux_train[target])
            preds = model.predict(X_test)
            rmse = score(data[0], kind, aux_test, preds, is_fraction, cap_series)
            results.append((data[0], rmse))

    # every bar is in whole machines, so number and fraction share one axis
    labels = [t[0].replace(" (number)", "") for t in trials[::2]]
    num = [r[1] for r in results if "(number)" in r[0]]
    frac = [r[1] for r in results if "(fraction)" in r[0]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (kind, off) in zip(axes, (("washers", 0), ("dryers", 1))):
        x = np.arange(len(labels))
        ax.bar(x - 0.2, num[off::2], 0.4, label="number target", color="#2a78d6")
        ax.bar(x + 0.2, frac[off::2], 0.4, label="fraction target", color="#eb6834")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("RMSE (machines)")
        ax.set_title("Test RMSE in machines (%s split), %s -- %s" % (SPLIT, kind, slug))
        ax.legend()
    plt.tight_layout()
    out = "rmse_by_trial_gpu_%s_%s.png" % (SPLIT, slug)
    plt.savefig(os.path.join(OUT_DIR, out))
    plt.close(fig)
    log("saved %s" % out)

log("==== run finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
