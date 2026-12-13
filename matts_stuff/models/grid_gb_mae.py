"""Grid search for the general regressor, trained and chosen for MAE, on the v2 dataset.

Model: XGBoost gbtree, objective reg:absoluteerror (predicts the median), every row
weighted by its hall's capacity (weighted fraction error = error in machines), hall as a
category. Inputs: minute, hour, day, day_of_week, month, hall + washer and dryer fractions
10, 30, 60 and 90 minutes ago (machine_counts_per_minute_v2.csv).

Search:
  stage 1  the grid below at learning rate 0.1 (tree shape, leaf size, sampling)
  stage 2  the stage-1 winner again at learning rate 0.05 (more, smaller steps)
  also     the previous settings (grid_gb output/best_params.json, tuned for squared error)
The lowest CV MAE of all of these wins.

Cross-validation: 3 folds over the TRAINING days only, grouped by date. In each fold the
model early-stops on that fold's held-out days (weighted MAE) and is scored there at its
best round: MAE in whole machines, after rounding. Slightly optimistic, equally for every
combination. The winner is refit on all training days with the mean best round count and
scored once on the 91 test days next to the previous settings and the naive guess.

min_child_weight: with capacity weights the hessian of a row is its hall's capacity (8-48),
so 1 / 100 / 1000 mean roughly 1 / ~5 / ~50 rows per leaf.
Outputs: OUT_DIR/best_params.json (read by blend_gb.py), CSVs, log, charts.
Run with --smoke for a fast check on a small sample (results meaningless).
"""
import json
import os
import sys
import time
import warnings
from datetime import datetime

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
CV_FOLDS = 3
EVAL_BUSY = 0.2
MAX_ROUNDS, PATIENCE = 5000, 50
PARAM_GRID = {
    "max_depth": [6, 8, 10],
    "learning_rate": [0.1],
    "min_child_weight": [1, 100, 1000],
    "subsample": [0.5, 0.8],
    "colsample_bynode": [0.5, 0.8],
}
STAGE2_LR = 0.05
if SMOKE:
    PARAM_GRID = {"max_depth": [6, 8], "learning_rate": [0.1], "min_child_weight": [100],
                  "subsample": [0.8], "colsample_bynode": [0.5]}
    MAX_ROUNDS = 80

DATA = "machine_counts_per_minute_v2.csv"
PREV_PATH = os.path.join("grid_gb output", "best_params.json")
for path, how in ((DATA, "run build_dataset_v2.py"), (PREV_PATH, "run grid_gb.py")):
    if not os.path.exists(path):
        sys.exit("missing %s: %s first" % (path, how))
with open(PREV_PATH, encoding="utf-8") as f:
    PREV = {k: {p: v for p, v in d.items() if p != "n_estimators"} for k, d in json.load(f).items()}

OUT_DIR = "grid_gb_mae smoke output" if SMOKE else "grid_gb_mae output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "grid_gb_mae.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


TIME = ["minute", "hour", "day", "day_of_week", "month", "hall"]
FEATURES = TIME + ["%s_available_fraction_%dm_ago" % (m, t)
                   for m in ("washers", "dryers") for t in (10, 30, 60, 90)]
HALL_CAT = ["c" if c == "hall" else "q" for c in FEATURES]


def gb(rounds, early_stop=True, **params):
    return XGBRegressor(n_estimators=rounds, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED, objective="reg:absoluteerror", eval_metric="mae",
                        enable_categorical=True, feature_types=HALL_CAT,
                        early_stopping_rounds=PATIENCE if early_stop else None, **params)


log("==== MAE grid search started %s (device=%s%s) ===="
    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), DEVICE, ", SMOKE TEST" if SMOKE else ""))

cols = ["timestamp", "washers_available", "dryers_available", "washers_available_fraction",
        "dryers_available_fraction"] + FEATURES
dtypes = {c: np.float32 for c in cols if c != "timestamp"}
dtypes.update({c: np.int16 for c in TIME + ["washers_available", "dryers_available"]})
df = pd.read_csv(DATA, usecols=cols, dtype=dtypes)
cap = pd.read_csv("hall_capacity.csv").set_index("hall")

dates = df["timestamp"].str[:10]
train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                           .split(df, groups=dates))
if SMOKE:
    train_idx, test_idx = train_idx[::20], test_idx[::20]
train, test = df.iloc[train_idx], df.iloc[test_idx]
Xtr = train[FEATURES].to_numpy(np.float32)
Xte = test[FEATURES].to_numpy(np.float32)
folds = list(GroupKFold(n_splits=CV_FOLDS).split(Xtr, groups=dates.iloc[train_idx]))
combos = list(ParameterGrid(PARAM_GRID))
log("train %d rows / %d days, test %d rows / %d days, %d inputs (hall as a category)"
    % (len(train), dates.iloc[train_idx].nunique(), len(test), dates.iloc[test_idx].nunique(),
       len(FEATURES)))
log("stage 1: %d combinations x %d folds x 2 targets = %d fits (early stop after %d rounds"
    " without improvement, max %d); then stage 2 + previous settings"
    % (len(combos), CV_FOLDS, len(combos) * CV_FOLDS * 2, PATIENCE, MAX_ROUNDS))
for k, v in PARAM_GRID.items():
    log("    %-18s %s" % (k, v))

TARGETS = {"washers": ("washers_available_fraction", "washers_available"),
           "dryers": ("dryers_available_fraction", "dryers_available")}


def cv_score(params, ytr, wtr, count_tr, captr):
    """Mean over folds of machine MAE / RMSE at the early-stopped best round."""
    maes, rmses, rounds, secs = [], [], [], []
    for fit_pos, val_pos in folds:
        t0 = time.perf_counter()
        m = gb(MAX_ROUNDS, **params).fit(
            Xtr[fit_pos], ytr[fit_pos], sample_weight=wtr[fit_pos],
            eval_set=[(Xtr[val_pos], ytr[val_pos])], sample_weight_eval_set=[wtr[val_pos]],
            verbose=False)
        best = m.best_iteration + 1
        pm = np.round(np.clip(m.predict(Xtr[val_pos], iteration_range=(0, best)), 0, 1) * captr[val_pos])
        err = pm - count_tr[val_pos]
        maes.append(np.mean(np.abs(err)))
        rmses.append(np.sqrt(np.mean(err ** 2)))
        rounds.append(best)
        secs.append(time.perf_counter() - t0)
    return dict(cv_mae=np.mean(maes), cv_mae_std=np.std(maes), cv_rmse=np.mean(rmses),
                rounds=int(round(np.mean(rounds))), fit_s=np.mean(secs))


def typed(row):
    """DataFrame rows come back as floats; restore each setting's grid type."""
    return {k: type(PARAM_GRID[k][0])(row[k]) for k in PARAM_GRID}


summary, cv_tables, best_params = [], {}, {}
t_all = time.perf_counter()
for kind, (target, count_col) in TARGETS.items():
    log("\n---- %s ----" % kind)
    ytr = train[target].to_numpy(np.float32)
    captr = cap[kind].reindex(train["hall"]).to_numpy().astype(np.float32)
    capte = cap[kind].reindex(test["hall"]).to_numpy().astype(np.float32)
    count_tr = train[count_col].to_numpy().astype(np.float32)

    # stage 1
    t_search = time.perf_counter()
    rows = []
    for i, params in enumerate(combos, 1):
        rows.append(dict(**params, stage="1", **cv_score(params, ytr, captr, count_tr, captr)))
        if i % 6 == 0 or i == len(combos):
            el = time.perf_counter() - t_search
            log("    %d/%d combinations, %.1f min (about %.0f min left for %s)"
                % (i, len(combos), el / 60, el / i * (len(combos) - i) / 60, kind))
    res = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    log("stage 1, top 10 by CV MAE (machines):")
    log(res.head(10).drop(columns="stage").to_string(index=False, float_format=lambda v: "%.4f" % v))

    # stage 2: the winner at a lower learning rate; and the previous settings
    s2 = dict(typed(res.iloc[0]), learning_rate=STAGE2_LR)
    extra = [dict(**s2, stage="2: stage-1 winner at lr %.2f" % STAGE2_LR,
                  **cv_score(s2, ytr, captr, count_tr, captr)),
             dict(**PREV[kind], stage="previous (grid_gb, squared-error tuned)",
                  **cv_score(PREV[kind], ytr, captr, count_tr, captr))]
    for e in extra:
        log("%-42s CV MAE %.4f (+/- %.4f), %d rounds, %.0fs per fold"
            % (e["stage"], e["cv_mae"], e["cv_mae_std"], e["rounds"], e["fit_s"]))
    res = pd.concat([res, pd.DataFrame(extra)]).sort_values("cv_mae").reset_index(drop=True)
    res.to_csv(os.path.join(OUT_DIR, "grid_gb_mae_%s.csv" % kind), index=False)
    cv_tables[kind] = res

    best = res.iloc[0]
    params = {k: type(PARAM_GRID[k][0])(best[k]) for k in PARAM_GRID}
    best_rounds = int(best["rounds"])
    best_params[kind] = dict(params, n_estimators=best_rounds)
    prev_row = res[res["stage"].str.startswith("previous")].iloc[0]
    log("best (%s): %s, %d rounds" % (best["stage"], params, best_rounds))

    # refit on all training days, score once on the test days
    actual = test[count_col].to_numpy().astype(float)
    busy = actual <= EVAL_BUSY * capte
    candidates = {"Tuned for MAE": (params, best_rounds),
                  "Previous settings": (PREV[kind], int(prev_row["rounds"]))}
    log("held-out test days (%d rows, %d with <= 20%% free):" % (len(actual), busy.sum()))
    log("    %-20s %7s %7s %7s %8s %9s %10s %7s %7s"
        % ("", "MAE", "RMSE", "exact", "within1", "busy20MAE", "busy20RMSE", "rounds", "fit s"))
    for name in list(candidates) + ["Naive: 10 min ago"]:
        if name.startswith("Naive"):
            frac, fit_s, rounds = test["%s_fraction_10m_ago" % count_col].to_numpy(), np.nan, 0
        else:
            p, rounds = candidates[name]
            t0 = time.perf_counter()
            frac = gb(rounds, early_stop=False, **p).fit(Xtr, ytr, sample_weight=captr).predict(Xte)
            fit_s = time.perf_counter() - t0
        pm = np.round(np.clip(frac, 0, 1) * capte)
        err = pm - actual
        r = dict(kind=kind, model=name, mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err ** 2)),
                 exact=np.mean(err == 0), within1=np.mean(np.abs(err) <= 1),
                 busy20_mae=np.mean(np.abs(err[busy])), busy20_rmse=np.sqrt(np.mean(err[busy] ** 2)),
                 rounds=rounds, fit_s=fit_s)
        summary.append(r)
        log("    %-20s %7.4f %7.4f %6.1f%% %7.1f%% %9.4f %10.4f %7d %7.1f"
            % (name, r["mae"], r["rmse"], 100 * r["exact"], 100 * r["within1"], r["busy20_mae"],
               r["busy20_rmse"], rounds, fit_s))

with open(os.path.join(OUT_DIR, "best_params.json"), "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=2)
log("\nsaved best settings per target to %s" % os.path.join(OUT_DIR, "best_params.json"))
summ = pd.DataFrame(summary)
summ.to_csv(os.path.join(OUT_DIR, "grid_gb_mae_test_metrics.csv"), index=False)
log("total search time %.1f min" % ((time.perf_counter() - t_all) / 60))


# ---- charts ---------------------------------------------------------------
# Aqua and yellow are below 3:1 contrast, so bars carry value labels.
MODELS = ["Tuned for MAE", "Previous settings", "Naive: 10 min ago"]
COLORS = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#eda100"]))
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2, "text.color": INK, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("saved %s" % path)


# 1. held-out MAE, all rows and busy rows
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
w = 0.26
for ax, kind in zip(axes, TARGETS):
    sub = summ[summ["kind"] == kind].set_index("model")
    x = np.arange(2)
    for i, name in enumerate(MODELS):
        vals = [sub.loc[name, "mae"], sub.loc[name, "busy20_mae"]]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=COLORS[name], label=name,
                      edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.3f", padding=3, color=INK_2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["All rows", "Busy rows (<= 20% free)"])
    ax.set_title(kind.capitalize(), loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("MAE (machines, lower is better)")
fig.suptitle("MAE-tuned gradient boosting vs previous settings: held-out error",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 1))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
save(fig, "test_mae_vs_previous.png")


# 2. top 10 settings by CV MAE
def combo_label(row):
    tag = {"1": ""}.get(row["stage"], "  [previous]" if row["stage"].startswith("previous")
                        else "  [stage 2]")
    return "depth %d · lr %.2f · leaf >= %d · rows %.0f%% · features %.0f%%%s" % (
        row["max_depth"], row["learning_rate"], row["min_child_weight"],
        100 * row["subsample"], 100 * row["colsample_bynode"], tag)


fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, kind in zip(axes, cv_tables):
    res = cv_tables[kind]
    top = res.head(10).iloc[::-1]
    y = np.arange(len(top))
    ax.errorbar(top["cv_mae"], y, xerr=top["cv_mae_std"], fmt="o", color=COLORS[MODELS[0]],
                markersize=7, elinewidth=1.5, capsize=0, markeredgecolor=SURFACE,
                markeredgewidth=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s · %d rounds" % (combo_label(r), r["rounds"]) for _, r in top.iterrows()],
                       fontsize=8)
    prev = res[res["stage"].str.startswith("previous")]["cv_mae"].iloc[0]
    ax.axvline(prev, color=MUTED, linestyle="--", linewidth=1.2)
    ax.text(prev, 1.0, " previous %.4f" % prev, transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", color=INK_2, fontsize=9)
    ax.set_xlabel("CV MAE (machines) · mean ± 1 std over %d folds" % CV_FOLDS)
    ax.set_title("%s: best %d of %d settings" % (kind.capitalize(), len(top), len(res)),
                 loc="left", fontsize=11, pad=16)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
fig.suptitle("MAE grid search: best settings by date-grouped cross-validation",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "cv_top10_settings.png")

log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
