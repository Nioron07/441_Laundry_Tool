"""AdaBoost and gradient boosting vs the tuned random forest.

Families (all trees run on the GPU through XGBoost):
  Random forest      the tuned depth-10 forest (settings from grid_rf_depth10)
  AdaBoost           sklearn AdaBoostRegressor (AdaBoost.R2: reweight rows the
                     last trees got wrong, predict a weighted median), with a
                     single XGBoost tree as the weak learner. sklearn's own
                     trees are single-threaded CPU and far too slow at 2.2M rows.
  Gradient boosting  XGBoost gbtree on squared error, early-stopped.
                     (sklearn's GradientBoostingRegressor is single-threaded.)

Fair selection: 15% of the TRAINING days are held out as validation days.
Each family's candidate settings are scored there (RMSE in machines), the
winner is refit on all training days, and only then scored once on the same
91 test days as every other script. Gradient boosting's number of rounds comes
from early stopping on the validation days.

Same 90-minute history and fraction targets as hurdle_rf.py / quantile_rf.py.
"Busy" rows have 20% or fewer machines actually free.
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
from sklearn.ensemble import AdaBoostRegressor
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

warnings.filterwarnings(
    "ignore", message=r".*Falling back to prediction using DMatrix due to mismatched devices")

SMOKE = "--smoke" in sys.argv
DEVICE = "cuda"
SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.15       # share of training days used to pick settings
BUSY = 0.2
TUNED_RF = {
    "washers": {"colsample_bynode": 0.5, "subsample": 0.1, "min_child_weight": 1},
    "dryers": {"colsample_bynode": 0.5, "subsample": 0.3, "min_child_weight": 1},
}
ADA_ROUNDS = 100
ADA_DEPTHS = [6, 10]                  # weak-learner depth candidates
GB_DEPTHS = [6, 8, 10]                # gradient boosting depth candidates
GB_MAX_ROUNDS, GB_PATIENCE = 3000, 50
if SMOKE:
    ADA_ROUNDS, ADA_DEPTHS, GB_DEPTHS, GB_MAX_ROUNDS = 5, [6], [6], 50

OUT_DIR = "boosting smoke output" if SMOKE else "boosting output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "boosting.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


# ---- models ---------------------------------------------------------------
def random_forest(kind):
    return XGBRegressor(n_estimators=1, num_parallel_tree=100, learning_rate=1.0,
                        reg_lambda=1e-5, max_depth=10, tree_method="hist", device=DEVICE,
                        n_jobs=-1, random_state=SEED, **TUNED_RF[kind])


def adaboost(depth):
    """AdaBoost.R2; each weak learner is one plain regression tree on the GPU
    (one boosting round, learning rate 1, no L2: leaves = mean of their rows)."""
    tree = XGBRegressor(n_estimators=1, learning_rate=1.0, reg_lambda=0.0, max_depth=depth,
                        tree_method="hist", device=DEVICE, n_jobs=-1)
    return AdaBoostRegressor(estimator=tree, n_estimators=ADA_ROUNDS, learning_rate=1.0,
                             loss="linear", random_state=SEED)


def gradient_boosting(depth, rounds, early_stop=True):
    return XGBRegressor(n_estimators=rounds, learning_rate=0.1, max_depth=depth,
                        subsample=0.8, colsample_bynode=0.8, min_child_weight=1,
                        tree_method="hist", device=DEVICE, n_jobs=-1, random_state=SEED,
                        eval_metric="rmse",
                        early_stopping_rounds=GB_PATIENCE if early_stop else None)


log("==== started %s (device=%s%s) ===="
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
# validation days come out of the training days only
vss = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=SEED)
sub_pos, val_pos = next(vss.split(train_idx, groups=dates.iloc[train_idx]))
sub_idx, val_idx = train_idx[sub_pos], train_idx[val_pos]
if SMOKE:
    train_idx, test_idx, sub_idx, val_idx = (i[::20] for i in (train_idx, test_idx, sub_idx, val_idx))

parts = {name: df.iloc[idx] for name, idx in
         (("train", train_idx), ("test", test_idx), ("sub", sub_idx), ("val", val_idx))}
X = {k: v[FEATURES].to_numpy(np.float32) for k, v in parts.items()}
log("train %d rows / %d days (of which fit %d days, validation %d days), test %d rows / %d days"
    % (len(train_idx), dates.iloc[train_idx].nunique(), dates.iloc[sub_idx].nunique(),
       dates.iloc[val_idx].nunique(), len(test_idx), dates.iloc[test_idx].nunique()))


def machines(frac, part, kind):
    capacity = TARGETS[kind][2].reindex(parts[part]["hall"]).to_numpy()
    return np.round(np.clip(frac, 0, 1) * capacity)


def rmse_machines(frac, part, kind):
    actual = parts[part][TARGETS[kind][1]].to_numpy()
    return float(np.sqrt(np.mean((machines(frac, part, kind) - actual) ** 2)))


def timed_fit(model, Xfit, yfit, **kw):
    t0 = time.perf_counter()
    model.fit(Xfit, yfit, **kw)
    return model, time.perf_counter() - t0


FAMILIES = ["Random forest", "AdaBoost", "Gradient boosting"]
rows, preds, chosen = [], {}, {}
for kind, (target, count_col, cap_series) in TARGETS.items():
    y = {k: v[target].to_numpy(np.float32) for k, v in parts.items()}
    log("\n---- %s ----" % kind)

    # 1. pick settings on the validation days
    log("validation RMSE (machines), fitted on %d days:" % dates.iloc[sub_idx].nunique())
    rf, s = timed_fit(random_forest(kind), X["sub"], y["sub"])
    log("    %-38s %.4f   (%5.1fs)" % ("random forest (tuned, fixed)",
                                       rmse_machines(rf.predict(X["val"]), "val", kind), s))

    ada_scores = {}
    for d in ADA_DEPTHS:
        m, s = timed_fit(adaboost(d), X["sub"], y["sub"])
        ada_scores[d] = rmse_machines(m.predict(X["val"]), "val", kind)
        log("    %-38s %.4f   (%5.1fs, %d trees kept)"
            % ("AdaBoost, depth %d, %d rounds" % (d, ADA_ROUNDS), ada_scores[d], s,
               len(m.estimators_)))
    ada_depth = min(ada_scores, key=ada_scores.get)

    gb_scores = {}
    for d in GB_DEPTHS:
        m, s = timed_fit(gradient_boosting(d, GB_MAX_ROUNDS), X["sub"], y["sub"],
                         eval_set=[(X["val"], y["val"])], verbose=False)
        rounds = m.best_iteration + 1
        gb_scores[d] = (rmse_machines(m.predict(X["val"], iteration_range=(0, rounds)),
                                      "val", kind), rounds)
        log("    %-38s %.4f   (%5.1fs, best at %d rounds)"
            % ("gradient boosting, depth %d" % d, gb_scores[d][0], s, rounds))
    gb_depth = min(gb_scores, key=lambda d: gb_scores[d][0])
    gb_rounds = gb_scores[gb_depth][1]
    chosen[kind] = {"AdaBoost": "depth %d, %d rounds" % (ada_depth, ADA_ROUNDS),
                    "Gradient boosting": "depth %d, %d rounds" % (gb_depth, gb_rounds)}
    log("chosen: AdaBoost %s; gradient boosting %s"
        % (chosen[kind]["AdaBoost"], chosen[kind]["Gradient boosting"]))

    # 2. refit winners on all training days, score once on the test days
    final = {"Random forest": random_forest(kind), "AdaBoost": adaboost(ada_depth),
             "Gradient boosting": gradient_boosting(gb_depth, gb_rounds, early_stop=False)}
    actual = parts["test"][count_col].to_numpy().astype(float)
    capacity = cap_series.reindex(parts["test"]["hall"]).to_numpy()
    busy = actual <= BUSY * capacity
    p = {"Actual": actual}
    log("held-out test days (%d rows, %d busy):" % (len(actual), busy.sum()))
    log("    %-20s %8s %8s %8s %10s %10s %9s %9s"
        % ("", "RMSE", "MAE", "bias", "busyRMSE", "busyBias", "fit s", "predict s"))
    for name in FAMILIES + ["Naive: 30 min ago"]:
        if name.startswith("Naive"):
            frac, fit_s, pred_s = parts["test"]["%s_fraction_30m_ago" % count_col].to_numpy(), np.nan, np.nan
        else:
            model, fit_s = timed_fit(final[name], X["train"], y["train"])
            t0 = time.perf_counter()
            frac = model.predict(X["test"])
            pred_s = time.perf_counter() - t0
        pm = machines(frac, "test", kind)
        p[name] = pm
        err = pm - actual
        r = dict(kind=kind, model=name, rmse=np.sqrt(np.mean(err ** 2)),
                 mae=np.mean(np.abs(err)), bias=err.mean(),
                 busy_rmse=np.sqrt(np.mean(err[busy] ** 2)), busy_bias=err[busy].mean(),
                 fit_s=fit_s, predict_s=pred_s)
        rows.append(r)
        log("    %-20s %8.4f %8.4f %+8.3f %10.4f %+10.3f %9.1f %9.1f"
            % (name, r["rmse"], r["mae"], r["bias"], r["busy_rmse"], r["busy_bias"],
               fit_s, pred_s))
    preds[kind] = p

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT_DIR, "boosting_metrics.csv"), index=False)
log("\nbias = mean(predicted - actual), machines; positive = too optimistic")


# ---- charts ---------------------------------------------------------------
# One color per model in every chart; Actual is ink. Aqua and yellow are below
# 3:1 contrast, so bars carry value labels and lines carry dash patterns.
MODELS = FAMILIES + ["Naive: 30 min ago"]
COLORS = {"Random forest": "#2a78d6", "AdaBoost": "#eb6834",
          "Gradient boosting": "#1baf7a", "Naive: 30 min ago": "#eda100"}
DASHES = {"Random forest": "-", "AdaBoost": (0, (1, 1.5)),
          "Gradient boosting": (0, (4, 2)), "Naive: 30 min ago": (0, (6, 2, 1, 2))}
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


log("")

# 1. held-out RMSE, all rows and busy rows
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
w = 0.2
for ax, kind in zip(axes, TARGETS):
    sub = res[res["kind"] == kind].set_index("model")
    x = np.arange(2)
    for i, name in enumerate(MODELS):
        vals = [sub.loc[name, "rmse"], sub.loc[name, "busy_rmse"]]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=COLORS[name], label=name,
                      edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=INK_2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["All rows", "Busy rows (<= %d%% free)" % (100 * BUSY)])
    ax.set_title("%s · AdaBoost %s · gradient boosting %s"
                 % (kind.capitalize(), chosen[kind]["AdaBoost"],
                    chosen[kind]["Gradient boosting"]), loc="left", fontsize=10)
    gridlines(ax)
axes[0].set_ylabel("RMSE (machines, lower is better)")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.1), ncol=4, fontsize=9)
fig.suptitle("Boosting vs the tuned random forest: held-out error",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "rmse_all_vs_busy.png")

# 2. the same busy held-out day as the earlier example charts
test = parts["test"]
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
    actual = preds[kind]["Actual"][mask][order]
    ax.plot(times, actual, color=INK, linewidth=2, label="Actual")
    labels = []
    for name in FAMILIES:
        yv = preds[kind][name][mask][order]
        ax.plot(times, yv, color=COLORS[name], linestyle=DASHES[name], linewidth=1.6,
                label=name)
        labels.append("%s %.2f" % (name.lower(), np.sqrt(np.mean((yv - actual) ** 2))))
    ax.set_title("%s available (capacity %d) · RMSE this day: %s"
                 % (kind.capitalize(), TARGETS[kind][2][hall], ", ".join(labels)),
                 loc="left", fontsize=10)
    ax.set_ylabel("machines free")
    ax.set_ylim(bottom=0)
    gridlines(ax)
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=4, fontsize=9)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[1].set_xlabel("time of day")
fig.suptitle("%s, %s (held-out day)" % (hall_name, day), x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "example_day_%s_%s.png" % (hall_name.replace(" ", "_"), day))

log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
