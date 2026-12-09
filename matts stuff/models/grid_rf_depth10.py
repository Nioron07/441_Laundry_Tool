"""Grid search for a depth-10 XGBoost random forest.

Setup: fraction targets only, features = calendar fields + hall + the
30-minute-ago fractions ("30m prior data (fraction)" in model_gpu.py).

Hyperparameters are chosen by cross-validation on the training days only
(GroupKFold by date, so no day is split between folds). The 91 held-out test
days are the same as model_gpu.py's day split and are touched once, after the
search, to score the chosen model next to the current default and a naive
"same as 30 minutes ago" baseline.

Outputs (log, per-combination CSVs, charts) go to OUT_DIR.
Run with --smoke for a fast check on a small sample (results meaningless).
"""
import os
import sys
import time
import warnings
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from xgboost import XGBRegressor

warnings.filterwarnings(
    "ignore", message=r".*Falling back to prediction using DMatrix due to mismatched devices")

SMOKE = "--smoke" in sys.argv
DEVICE = "cuda"
MAX_DEPTH = 10
TEST_SIZE = 0.2
SEED = 42
CV_FOLDS = 3

# Every combination is tried. Features: 8 (minute, hour, day, day_of_week,
# month, hall, washers/dryers fraction 30m ago).
PARAM_GRID = {
    # share of features each split may choose from: 2, 4, 6 or all 8 of 8.
    # 1.0 is the current model (every tree nearly identical).
    "colsample_bynode": [0.25, 0.5, 0.75, 1.0],
    # share of rows each tree is grown on (0.632 ~ a bootstrap sample)
    "subsample": [0.1, 0.3, 0.632],
    # minimum rows per leaf (hessian = row count for squared error)
    "min_child_weight": [1, 50, 500],
    # trees in the forest
    "num_parallel_tree": [100],
}
DEFAULT = {"colsample_bynode": 1.0, "subsample": 0.632,
           "min_child_weight": 1, "num_parallel_tree": 100}

if SMOKE:
    PARAM_GRID = {"colsample_bynode": [0.5, 1.0], "subsample": [0.632],
                  "min_child_weight": [1], "num_parallel_tree": [5]}
    DEFAULT = dict(DEFAULT, num_parallel_tree=5)

OUT_DIR = "grid_rf_depth10 smoke output" if SMOKE else "grid_rf_depth10 output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "grid_rf_depth10.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


def forest(**params):
    """Depth-10 random forest: one boosting round of parallel trees, averaged."""
    base = dict(n_estimators=1, learning_rate=1.0, reg_lambda=1e-5,
                max_depth=MAX_DEPTH, tree_method="hist", device=DEVICE,
                n_jobs=-1, random_state=SEED)
    return XGBRegressor(**{**base, **DEFAULT, **params})


log("==== grid search started %s (device=%s%s) ===="
    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), DEVICE, ", SMOKE TEST" if SMOKE else ""))

# ---- data (same rows and test days as model_gpu.py) -----------------------
df = pd.read_csv("machine_counts_per_minute.csv")
df.dropna(inplace=True)          # all lags, so the rows match model_gpu.py
df.reset_index(drop=True, inplace=True)
cap = pd.read_csv("hall_capacity.csv").set_index("hall")

FEATURES = ["minute", "hour", "day", "day_of_week", "month", "hall",
            "washers_available_fraction_30m_ago", "dryers_available_fraction_30m_ago"]
TARGETS = {  # kind: (fraction target, true count, hall capacity, naive feature)
    "washers": ("washers_available_fraction", "washers_available", cap["washers"],
                "washers_available_fraction_30m_ago"),
    "dryers": ("dryers_available_fraction", "dryers_available", cap["dryers"],
               "dryers_available_fraction_30m_ago"),
}

dates = df["timestamp"].str[:10]
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
train_idx, test_idx = next(gss.split(df, groups=dates))
if SMOKE:
    train_idx, test_idx = train_idx[::20], test_idx[::20]

train, test = df.iloc[train_idx], df.iloc[test_idx]
log("train %d rows / %d days, test %d rows / %d days, CV = %d date-grouped folds"
    % (len(train), dates.iloc[train_idx].nunique(),
       len(test), dates.iloc[test_idx].nunique(), CV_FOLDS))
n_combos = int(np.prod([len(v) for v in PARAM_GRID.values()]))
log("grid: %d combinations x %d folds x 2 targets = %d fits"
    % (n_combos, CV_FOLDS, n_combos * CV_FOLDS * 2))
for k, v in PARAM_GRID.items():
    log("    %-18s %s" % (k, v))


def machine_rmse_scorer(cap_series):
    """CV scorer: negative RMSE in whole machines, converting fractions back
    with each row's own hall capacity (same as model_gpu.py's score())."""
    def scorer(est, X, y):
        capacity = cap_series.reindex(X["hall"]).to_numpy()
        pred = np.round(est.predict(X) * capacity)
        actual = np.round(np.asarray(y) * capacity)
        return -np.sqrt(np.mean((pred - actual) ** 2))
    return scorer


def test_score(label, frac_pred, kind):
    """Score fraction predictions on the held-out days, in whole machines.
    Returns (rmse, predicted machine counts)."""
    _, count_col, cap_series, _ = TARGETS[kind]
    capacity = cap_series.reindex(test["hall"]).to_numpy()
    pred = np.round(frac_pred * capacity)
    actual = test[count_col].to_numpy()
    rmse = np.sqrt(mean_squared_error(actual, pred))
    log("    %-34s MAE = %.4f, RMSE = %.4f, R2 = %.4f"
        % (label, mean_absolute_error(actual, pred), rmse, r2_score(actual, pred)))
    return rmse, pred


summary, cv_tables, test_preds = [], {}, {}
for kind, (target, _, cap_series, naive_col) in TARGETS.items():
    log("\n---- %s ----" % kind)
    t0 = time.perf_counter()
    search = GridSearchCV(
        forest(), PARAM_GRID, scoring=machine_rmse_scorer(cap_series),
        cv=GroupKFold(n_splits=CV_FOLDS), refit=True, n_jobs=1, verbose=1)
    search.fit(train[FEATURES], train[target], groups=dates.iloc[train_idx])
    log("search took %.1f min" % ((time.perf_counter() - t0) / 60))

    res = pd.DataFrame(search.cv_results_)
    res["cv_rmse"] = -res["mean_test_score"]
    res["cv_rmse_std"] = res["std_test_score"]
    cols = ["param_" + k for k in PARAM_GRID] + ["cv_rmse", "cv_rmse_std", "mean_fit_time"]
    res = res.sort_values("cv_rmse")[cols].reset_index(drop=True)
    res.to_csv(os.path.join(OUT_DIR, "grid_rf_depth10_%s.csv" % kind), index=False)
    cv_tables[kind] = res
    log("top 10 by CV RMSE (machines):")
    log(res.head(10).to_string(index=False, float_format=lambda v: "%.4f" % v))
    log("best: %s" % search.best_params_)

    # one look at the held-out days: chosen model vs current default vs naive
    log("held-out test days:")
    best_rmse, best_pred = test_score(
        "grid-search best", search.best_estimator_.predict(test[FEATURES]), kind)
    default = forest().fit(train[FEATURES], train[target])
    default_rmse, default_pred = test_score(
        "current default (bynode 1.0, ...)", default.predict(test[FEATURES]), kind)
    naive_rmse, naive_pred = test_score(
        "naive: same as 30 min ago", test[naive_col].to_numpy(), kind)
    summary.append((kind, best_rmse, default_rmse, naive_rmse))
    test_preds[kind] = {"best": best_pred, "default": default_pred, "naive": naive_pred}

log("\n==== summary: held-out RMSE in machines ====")
log("%-8s %10s %10s %10s %16s" % ("", "best", "default", "naive", "best vs naive"))
for kind, b, d, n in summary:
    log("%-8s %10.4f %10.4f %10.4f %15.1f%%" % (kind, b, d, n, 100 * (n - b) / n))


# ---- charts ---------------------------------------------------------------
# Colors: validated categorical slots 1-3 (blue, orange, aqua). Aqua is below
# 3:1 contrast on the surface, so it always carries a direct label or a dash.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2, "text.color": INK, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def gridlines(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("saved %s" % path)


def combo_label(row):
    return "features %.0f%% · rows %.0f%% · leaf >= %d" % (
        100 * row["param_colsample_bynode"], 100 * row["param_subsample"],
        row["param_min_child_weight"])


log("")

# 1. held-out RMSE: tuned forest vs old default vs naive
fig, ax = plt.subplots(figsize=(8, 4.8))
kinds = [s[0] for s in summary]
x = np.arange(len(kinds))
w = 0.26
series = [("Tuned forest (grid-search best)", BLUE, 1),
          ("Old default forest", ORANGE, 2),
          ("Naive: same as 30 min ago", AQUA, 3)]
for i, (label, color, col) in enumerate(series):
    vals = [s[col] for s in summary]
    bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=color,
                  edgecolor=SURFACE, linewidth=2)
    ax.bar_label(bars, fmt="%.2f", padding=3, color=INK_2, fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([k.capitalize() for k in kinds])
ax.set_ylabel("RMSE (machines, lower is better)")
ax.set_ylim(0, max(s[3] for s in summary) * 1.18)
ax.set_title("Held-out error: tuned depth-10 forest vs default and naive\n"
             "%d test days never seen in training or tuning; 30-min history"
             % dates.iloc[test_idx].nunique(), loc="left", fontsize=11)
gridlines(ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9)
save(fig, "test_rmse_vs_baselines.png")

# 2. top 10 settings by CV RMSE, with fold-to-fold spread and the old default
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, kind in zip(axes, cv_tables):
    res = cv_tables[kind]
    top = res.head(10).iloc[::-1]       # best at the top
    y = np.arange(len(top))
    ax.errorbar(top["cv_rmse"], y, xerr=top["cv_rmse_std"], fmt="o", color=BLUE,
                markersize=7, elinewidth=1.5, capsize=0, markeredgecolor=SURFACE,
                markeredgewidth=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels([combo_label(r) for _, r in top.iterrows()], fontsize=9)
    is_default = np.all([np.isclose(res["param_" + k], v) for k, v in DEFAULT.items()], axis=0)
    if is_default.any():
        d = res.loc[is_default, "cv_rmse"].iloc[0]
        ax.axvline(d, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(d, 1.0, " old default %.3f" % d, transform=ax.get_xaxis_transform(),
                ha="left", va="bottom", color=INK_2, fontsize=9)
    ax.set_xlabel("CV RMSE (machines) · mean ± 1 std over %d folds" % CV_FOLDS)
    ax.set_title("%s: best %d of %d settings" % (kind.capitalize(), len(top), len(res)),
                 loc="left", fontsize=11, pad=16)
    gridlines(ax, "x")
fig.suptitle("Grid search, depth-10 forest: best settings by date-grouped cross-validation",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "cv_top10_settings.png")

# 3. one held-out day: actual vs tuned forest vs naive, for both machine types.
#    The hall-day with the most movement (std of washer + dryer fractions)
#    among nearly complete days, so the chart shows the model working.
test_dates = dates.iloc[test_idx].to_numpy()
per_day = (pd.DataFrame({"hall": test["hall"].to_numpy(), "date": test_dates,
                         "w": test["washers_available_fraction"].to_numpy(),
                         "d": test["dryers_available_fraction"].to_numpy()})
           .groupby(["hall", "date"]).agg(size=("w", "size"), w=("w", "std"), d=("d", "std")))
full_days = per_day[per_day["size"] >= 0.9 * per_day["size"].max()]
hall, day = (full_days["w"] + full_days["d"]).idxmax()
mask = (test["hall"] == hall).to_numpy() & (test_dates == day)
order = np.argsort(test["timestamp"].to_numpy()[mask])
times = pd.to_datetime(test["timestamp"].to_numpy()[mask][order])
hall_name = cap.loc[hall, "hall_name"]

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for ax, kind in zip(axes, TARGETS):
    count_col, cap_series = TARGETS[kind][1], TARGETS[kind][2]
    actual = test[count_col].to_numpy()[mask][order]
    best = test_preds[kind]["best"][mask][order]
    naive = test_preds[kind]["naive"][mask][order]
    ax.plot(times, actual, color=BLUE, linewidth=2, label="Actual")
    ax.plot(times, best, color=ORANGE, linewidth=1.6, label="Tuned forest")
    ax.plot(times, naive, color=AQUA, linewidth=1.6, linestyle=(0, (4, 2)),
            label="Naive: same as 30 min ago")
    rmse = lambda p: np.sqrt(np.mean((p - actual) ** 2))
    ax.set_title("%s available (capacity %d) · RMSE this day: tuned %.2f, naive %.2f"
                 % (kind.capitalize(), cap_series[hall], rmse(best), rmse(naive)),
                 loc="left", fontsize=10)
    ax.set_ylabel("machines free")
    ax.set_ylim(bottom=0)
    gridlines(ax)
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=3, fontsize=9)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[1].set_xlabel("time of day")
fig.suptitle("%s, %s (held-out day)" % (hall_name, day), x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "example_day_%s_%s.png" % (hall_name.replace(" ", "_"), day))

log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
