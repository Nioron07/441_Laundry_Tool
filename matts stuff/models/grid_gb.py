"""Grid search for XGBoost gradient boosting (gbtree, squared error) on the GPU.

Setup: 90-minute history, fraction targets, the same 91 held-out test days as
every other script.

Cross-validation: 3 folds over the TRAINING days only, grouped by date (no day
split between folds). In each fold the model early-stops on that fold's
held-out days and is scored there at its best round (RMSE in machines), the
same way xgb.cv works; this is slightly optimistic, equally for every
combination. The winner is refit on all training days with the mean best
round count across folds, then scored once on the test days next to the
untuned settings from boosting.py, the tuned random forest and a naive
"same as 30 minutes ago" baseline.

Outputs go to OUT_DIR: log, per-combination CSVs, best_params.json, charts.
Run with --smoke for a fast check on a small sample (results meaningless).
"""
import json
import os
import sys
import time
import warnings
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid
from xgboost import XGBRegressor

warnings.filterwarnings(
    "ignore", message=r".*Falling back to prediction using DMatrix due to mismatched devices")

SMOKE = "--smoke" in sys.argv
DEVICE = "cuda"
SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 3
BUSY = 0.2
MAX_ROUNDS, PATIENCE = 5000, 50

PARAM_GRID = {
    "max_depth": [4, 6, 8],
    "learning_rate": [0.05, 0.1],
    # minimum rows per leaf (hessian = row count for squared error)
    "min_child_weight": [1, 100],
    # share of rows each round is grown on
    "subsample": [0.5, 0.8],
    # share of features each split may choose from (12 features)
    "colsample_bynode": [0.5, 0.8, 1.0],
}
# the untuned settings boosting.py picked (rounds from its validation split)
UNTUNED = {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1,
           "subsample": 0.8, "colsample_bynode": 0.8}
UNTUNED_ROUNDS = {"washers": 126, "dryers": 237}
# tuned random forest from grid_rf_depth10
TUNED_RF = {
    "washers": {"colsample_bynode": 0.5, "subsample": 0.1, "min_child_weight": 1},
    "dryers": {"colsample_bynode": 0.5, "subsample": 0.3, "min_child_weight": 1},
}

if SMOKE:
    PARAM_GRID = {"max_depth": [4, 6], "learning_rate": [0.1], "min_child_weight": [1],
                  "subsample": [0.8], "colsample_bynode": [0.8]}
    MAX_ROUNDS = 60

OUT_DIR = "grid_gb smoke output" if SMOKE else "grid_gb output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "grid_gb.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


def gb(rounds, early_stop=True, **params):
    return XGBRegressor(n_estimators=rounds, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED, eval_metric="rmse",
                        early_stopping_rounds=PATIENCE if early_stop else None, **params)


def random_forest(kind):
    return XGBRegressor(n_estimators=1, num_parallel_tree=100, learning_rate=1.0,
                        reg_lambda=1e-5, max_depth=10, tree_method="hist", device=DEVICE,
                        n_jobs=-1, random_state=SEED, **TUNED_RF[kind])


log("==== grid search started %s (device=%s%s) ===="
    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), DEVICE, ", SMOKE TEST" if SMOKE else ""))

# ---- data (same rows and test days as model_gpu.py) -----------------------
df = pd.read_csv("machine_counts_per_minute.csv")
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
cap = pd.read_csv("hall_capacity.csv").set_index("hall")

LAGS = ["%s_available_fraction_%dm_ago" % (m, t)
        for m in ("washers", "dryers") for t in (30, 60, 90)]
FEATURES = ["minute", "hour", "day", "day_of_week", "month", "hall"] + LAGS
TARGETS = {  # kind: (fraction target, true count, hall capacity)
    "washers": ("washers_available_fraction", "washers_available", cap["washers"]),
    "dryers": ("dryers_available_fraction", "dryers_available", cap["dryers"]),
}

dates = df["timestamp"].str[:10]
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
train_idx, test_idx = next(gss.split(df, groups=dates))
if SMOKE:
    train_idx, test_idx = train_idx[::20], test_idx[::20]
train, test = df.iloc[train_idx], df.iloc[test_idx]
Xtr = train[FEATURES].to_numpy(np.float32)
Xte = test[FEATURES].to_numpy(np.float32)
folds = list(GroupKFold(n_splits=CV_FOLDS).split(Xtr, groups=dates.iloc[train_idx]))

combos = list(ParameterGrid(PARAM_GRID))
log("train %d rows / %d days, test %d rows / %d days, %d features"
    % (len(train), dates.iloc[train_idx].nunique(), len(test),
       dates.iloc[test_idx].nunique(), len(FEATURES)))
log("grid: %d combinations x %d folds x 2 targets = %d fits (early stop after %d rounds"
    " without improvement, max %d)" % (len(combos), CV_FOLDS, len(combos) * CV_FOLDS * 2,
                                       PATIENCE, MAX_ROUNDS))
for k, v in PARAM_GRID.items():
    log("    %-18s %s" % (k, v))


def to_machines(frac, hall, cap_series):
    return np.round(np.clip(frac, 0, 1) * cap_series.reindex(hall).to_numpy())


def rmse(pred, actual):
    return float(np.sqrt(np.mean((pred - actual) ** 2)))


summary, cv_tables, test_preds, best_params = [], {}, {}, {}
for kind, (target, count_col, cap_series) in TARGETS.items():
    log("\n---- %s ----" % kind)
    ytr = train[target].to_numpy(np.float32)
    hall_tr = train["hall"].to_numpy()
    count_tr = train[count_col].to_numpy()

    # 1. date-grouped CV with per-fold early stopping
    t_search = time.perf_counter()
    rows = []
    for i, params in enumerate(combos, 1):
        scores, rounds, secs = [], [], []
        for fit_pos, val_pos in folds:
            t0 = time.perf_counter()
            m = gb(MAX_ROUNDS, **params).fit(
                Xtr[fit_pos], ytr[fit_pos], eval_set=[(Xtr[val_pos], ytr[val_pos])],
                verbose=False)
            best = m.best_iteration + 1
            pred = m.predict(Xtr[val_pos], iteration_range=(0, best))
            scores.append(rmse(to_machines(pred, hall_tr[val_pos], cap_series),
                               count_tr[val_pos]))
            rounds.append(best)
            secs.append(time.perf_counter() - t0)
        rows.append(dict(**params, cv_rmse=np.mean(scores), cv_rmse_std=np.std(scores),
                         rounds=int(round(np.mean(rounds))), fit_s=np.mean(secs)))
        if i % 12 == 0 or i == len(combos):
            log("    %d/%d combinations, %.1f min" % (i, len(combos),
                                                       (time.perf_counter() - t_search) / 60))
    res = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    res.to_csv(os.path.join(OUT_DIR, "grid_gb_%s.csv" % kind), index=False)
    cv_tables[kind] = res
    log("top 10 by CV RMSE (machines):")
    log(res.head(10).to_string(index=False, float_format=lambda v: "%.4f" % v))

    best = res.iloc[0]
    # DataFrame rows come back as floats; restore each setting's grid type (depth is int)
    params = {k: type(PARAM_GRID[k][0])(best[k]) for k in PARAM_GRID}
    best_rounds = int(best["rounds"])
    best_params[kind] = dict(params, n_estimators=best_rounds)
    log("best: %s, %d rounds" % (params, best_rounds))

    # 2. refit on all training days, score once on the test days
    actual = test[count_col].to_numpy().astype(float)
    capacity = cap_series.reindex(test["hall"]).to_numpy()
    busy = actual <= BUSY * capacity
    candidates = {
        "Tuned gradient boosting": gb(best_rounds, early_stop=False, **params),
        "Untuned gradient boosting": gb(UNTUNED_ROUNDS[kind], early_stop=False, **UNTUNED),
        "Tuned random forest": random_forest(kind),
    }
    preds = {"Actual": actual}
    log("held-out test days (%d rows, %d busy):" % (len(actual), busy.sum()))
    log("    %-26s %8s %8s %8s %10s %10s %7s" % ("", "RMSE", "MAE", "bias", "busyRMSE",
                                                "busyBias", "fit s"))
    for name, model in list(candidates.items()) + [("Naive: 30 min ago", None)]:
        if model is None:
            frac, fit_s = test["%s_fraction_30m_ago" % count_col].to_numpy(), np.nan
        else:
            t0 = time.perf_counter()
            model.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            frac = model.predict(Xte)
        pm = to_machines(frac, test["hall"], cap_series)
        preds[name] = pm
        err = pm - actual
        r = dict(kind=kind, model=name, rmse=rmse(pm, actual), mae=np.mean(np.abs(err)),
                 bias=err.mean(), busy_rmse=rmse(pm[busy], actual[busy]),
                 busy_bias=err[busy].mean(), fit_s=fit_s)
        summary.append(r)
        log("    %-26s %8.4f %8.4f %+8.3f %10.4f %+10.3f %7.1f"
            % (name, r["rmse"], r["mae"], r["bias"], r["busy_rmse"], r["busy_bias"], fit_s))
    test_preds[kind] = preds

with open(os.path.join(OUT_DIR, "best_params.json"), "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=2)
log("\nsaved best settings per target to %s" % os.path.join(OUT_DIR, "best_params.json"))
summ = pd.DataFrame(summary)
summ.to_csv(os.path.join(OUT_DIR, "grid_gb_test_metrics.csv"), index=False)
log("bias = mean(predicted - actual), machines; positive = too optimistic")


# ---- charts ---------------------------------------------------------------
# One color per model in every chart; Actual is ink. Aqua and yellow are below
# 3:1 contrast, so bars carry value labels and lines carry dash patterns.
MODELS = ["Tuned gradient boosting", "Untuned gradient boosting", "Tuned random forest",
          "Naive: 30 min ago"]
COLORS = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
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
    return "depth %d · lr %.2f · leaf >= %d · rows %.0f%% · features %.0f%%" % (
        row["max_depth"], row["learning_rate"], row["min_child_weight"],
        100 * row["subsample"], 100 * row["colsample_bynode"])


log("")

# 1. held-out RMSE, all rows and busy rows
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
w = 0.2
for ax, kind in zip(axes, TARGETS):
    sub = summ[summ["kind"] == kind].set_index("model")
    x = np.arange(2)
    for i, name in enumerate(MODELS):
        vals = [sub.loc[name, "rmse"], sub.loc[name, "busy_rmse"]]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=COLORS[name], label=name,
                      edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=INK_2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["All rows", "Busy rows (<= %d%% free)" % (100 * BUSY)])
    ax.set_title(kind.capitalize(), loc="left", fontsize=11)
    gridlines(ax)
axes[0].set_ylabel("RMSE (machines, lower is better)")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.1), ncol=4, fontsize=9)
fig.suptitle("Tuned gradient boosting vs untuned and the tuned random forest: held-out error",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "test_rmse_vs_baselines.png")

# 2. top 10 settings by CV RMSE, with the untuned settings marked
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, kind in zip(axes, cv_tables):
    res = cv_tables[kind]
    top = res.head(10).iloc[::-1]
    y = np.arange(len(top))
    ax.errorbar(top["cv_rmse"], y, xerr=top["cv_rmse_std"], fmt="o", color=COLORS[MODELS[0]],
                markersize=7, elinewidth=1.5, capsize=0, markeredgecolor=SURFACE,
                markeredgewidth=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s · %d rounds" % (combo_label(r), r["rounds"])
                        for _, r in top.iterrows()], fontsize=8)
    is_untuned = np.all([np.isclose(res[k], v) for k, v in UNTUNED.items()], axis=0)
    if is_untuned.any():
        d = res.loc[is_untuned, "cv_rmse"].iloc[0]
        ax.axvline(d, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(d, 1.0, " untuned %.3f" % d, transform=ax.get_xaxis_transform(),
                ha="left", va="bottom", color=INK_2, fontsize=9)
    ax.set_xlabel("CV RMSE (machines) · mean ± 1 std over %d folds" % CV_FOLDS)
    ax.set_title("%s: best %d of %d settings" % (kind.capitalize(), len(top), len(res)),
                 loc="left", fontsize=11, pad=16)
    gridlines(ax, "x")
fig.suptitle("Gradient boosting grid search: best settings by date-grouped cross-validation",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "cv_top10_settings.png")

# 3. the same busy held-out day as the earlier example charts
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
shown = {"Tuned gradient boosting": (0, (4, 2)), "Tuned random forest": "-"}

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for ax, kind in zip(axes, TARGETS):
    actual = test_preds[kind]["Actual"][mask][order]
    ax.plot(times, actual, color=INK, linewidth=2, label="Actual")
    labels = []
    for name, dash in shown.items():
        yv = test_preds[kind][name][mask][order]
        ax.plot(times, yv, color=COLORS[name], linestyle=dash, linewidth=1.6, label=name)
        labels.append("%s %.2f" % (name.lower(), rmse(yv, actual)))
    ax.set_title("%s available (capacity %d) · RMSE this day: %s"
                 % (kind.capitalize(), TARGETS[kind][2][hall], ", ".join(labels)),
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
