"""Three-model switch on the v2 dataset (10-minute history), trained for MAE, hall as a category.

Data: machine_counts_per_minute_v2.csv (build_dataset_v2.py): *_10m_ago lags.
Busy (1 when 20% or fewer machines are free) is computed here from the counts, not read
from the dataset's washers_busy / dryers_busy columns (those now use 30%), so this script
still reproduces its original 20% results.
Inputs: minute, hour, day, day_of_week, month, hall + washer and dryer fractions
10, 30, 60 and 90 minutes ago.

MAE first:
  * regressors use objective reg:absoluteerror (they predict the median, not the mean)
  * the target is a fraction, so every row is weighted by its hall's capacity: weighted
    fraction error = error in machines, so big and small halls count per machine
  * early stopping watches validation MAE; the switch threshold is chosen by validation MAE
Hall as a category: XGBoost splits hall into any two groups of halls, instead of
"hall code <= 7.5" which lumps unrelated halls together by their code number.

Part 1, general regressor check (test days):
  squared error, hall number      the setup of the previous run
  squared error, hall category
  MAE, hall number
  MAE, hall category              used for part 2
  and the busy classifier with hall as a number vs a category
Part 2, the three-model switch from switch_gb.py:
  1. General regressor  grid_gb tuned settings, MAE objective
  2. Busy classifier    predicts <kind>_busy (never an input to anything)
  3. Busy regressor     same as 1, trained only on busy rows
Naive baseline: the value 10 minutes ago.

Rounds for every model come from early stopping on the validation days (15% of the
training days); models are then refit on all training days and scored once on the test
days. grid_gb's settings were tuned for squared error; re-tuning for MAE may add a bit.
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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings(
    "ignore", message=r".*Falling back to prediction using DMatrix due to mismatched devices")

SMOKE = "--smoke" in sys.argv
DEVICE = "cuda"
SEED = 42
BUSY = 0.2
MAX_ROUNDS, PATIENCE = 5000, 50
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
CLASSIFIER = dict(learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bynode=0.8,
                  min_child_weight=1)
if SMOKE:
    MAX_ROUNDS = 100

DATA = "machine_counts_per_minute_v2.csv"
BEST_PATH = os.path.join("grid_gb output", "best_params.json")
for path, how in ((DATA, "run build_dataset_v2.py"), (BEST_PATH, "run grid_gb.py")):
    if not os.path.exists(path):
        sys.exit("missing %s: %s first" % (path, how))
with open(BEST_PATH, encoding="utf-8") as f:
    BEST = {k: {p: v for p, v in d.items() if p != "n_estimators"} for k, d in json.load(f).items()}

OUT_DIR = "switch_gb_10m smoke output" if SMOKE else "switch_gb_10m output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "switch_gb_10m.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


# ---- data -------------------------------------------------------------------
TIME = ["minute", "hour", "day", "day_of_week", "month", "hall"]
FEATURES = TIME + ["%s_available_fraction_%dm_ago" % (m, t)
                   for m in ("washers", "dryers") for t in (10, 30, 60, 90)]
HALL_CAT = ["c" if c == "hall" else "q" for c in FEATURES]   # XGBoost feature types


# ---- models ---------------------------------------------------------------
def regressor(kind, rounds, early_stop=False, mae=True, cat=True):
    return XGBRegressor(n_estimators=rounds, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED,
                        objective="reg:absoluteerror" if mae else "reg:squarederror",
                        eval_metric="mae" if mae else "rmse",
                        enable_categorical=cat, feature_types=HALL_CAT if cat else None,
                        early_stopping_rounds=PATIENCE if early_stop else None, **BEST[kind])


def classifier(rounds, early_stop=False, cat=True):
    return XGBClassifier(n_estimators=rounds, objective="binary:logistic", tree_method="hist",
                         device=DEVICE, n_jobs=-1, random_state=SEED, eval_metric="logloss",
                         enable_categorical=cat, feature_types=HALL_CAT if cat else None,
                         early_stopping_rounds=PATIENCE if early_stop else None, **CLASSIFIER)


def fit_two_stage(make, data, weighted=False):
    """Early-stop on the validation days, then refit on all training days with that many
    rounds. data = {part: (X, y, weight)}. Returns (rounds, validation-fit model, final model)."""
    (Xs, ys, ws), (Xv, yv, wv), (Xt, yt, wt) = data["sub"], data["val"], data["train"]
    if not weighted:
        ws = wv = wt = None
    m = make(MAX_ROUNDS, True).fit(Xs, ys, sample_weight=ws, eval_set=[(Xv, yv)],
                                   sample_weight_eval_set=None if wv is None else [wv],
                                   verbose=False)
    rounds = m.best_iteration + 1
    final = make(rounds).fit(Xt, yt, sample_weight=wt)
    return rounds, m, final


log("==== started %s (device=%s%s) ===="
    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), DEVICE, ", SMOKE TEST" if SMOKE else ""))

cols = (["timestamp", "washers_available", "dryers_available", "washers_available_fraction",
         "dryers_available_fraction"] + FEATURES)
dtypes = {c: np.float32 for c in cols if c != "timestamp"}
dtypes.update({c: np.int16 for c in TIME + ["washers_available", "dryers_available"]})
df = pd.read_csv(DATA, usecols=cols, dtype=dtypes)
cap = pd.read_csv("hall_capacity.csv").set_index("hall")
assert not {"washers_busy", "dryers_busy"} & set(FEATURES)

dates = df["timestamp"].str[:10]
train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                           .split(df, groups=dates))
sub_pos, val_pos = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
                        .split(train_idx, groups=dates.iloc[train_idx]))
sub_idx, val_idx = train_idx[sub_pos], train_idx[val_pos]
if SMOKE:
    train_idx, test_idx, sub_idx, val_idx = (i[::20] for i in (train_idx, test_idx, sub_idx, val_idx))

parts = {name: df.iloc[idx] for name, idx in
         (("train", train_idx), ("test", test_idx), ("sub", sub_idx), ("val", val_idx))}
X = {k: v[FEATURES].to_numpy(np.float32) for k, v in parts.items()}
COL = {c: i for i, c in enumerate(FEATURES)}
log("data %s, %d inputs, hall as a category" % (DATA, len(FEATURES)))
log("train %d rows / %d days (of which fit %d days, validation %d days), test %d rows / %d days"
    % (len(train_idx), dates.iloc[train_idx].nunique(), dates.iloc[sub_idx].nunique(),
       dates.iloc[val_idx].nunique(), len(test_idx), dates.iloc[test_idx].nunique()))

TARGETS = {  # kind: (fraction target, true count, hall capacity)
    "washers": ("washers_available_fraction", "washers_available", cap["washers"]),
    "dryers": ("dryers_available_fraction", "dryers_available", cap["dryers"]),
}


def capacity_of(part, kind):
    return TARGETS[kind][2].reindex(parts[part]["hall"]).to_numpy().astype(np.float32)


def machines(frac, part, kind):
    return np.round(np.clip(frac, 0, 1) * capacity_of(part, kind))


def scores(pm, actual, busy):
    err = pm - actual
    return dict(mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err ** 2)), bias=err.mean(),
                exact=np.mean(err == 0), within1=np.mean(np.abs(err) <= 1),
                busy_mae=np.mean(np.abs(err[busy])), busy_rmse=np.sqrt(np.mean(err[busy] ** 2)),
                busy_bias=err[busy].mean())


def classifier_report(p, busy, t):
    flag = p >= t
    return ("threshold %.2f: flags %.2f%% of rows, precision %.3f, recall %.3f"
            % (t, 100 * flag.mean(), busy[flag].mean() if flag.any() else np.nan, flag[busy].mean()))


VARIANTS = {  # name: (MAE objective?, hall as category?)
    "squared error, hall number": (False, False),
    "squared error, hall category": (False, True),
    "MAE, hall number": (True, False),
    "MAE, hall category": (True, True),
}
MAIN = "MAE, hall category"
GEN, SW50, SWT, SOFT = "Tuned GB (general)", "Switch @ 0.50", "Switch @ tuned", "Soft blend"
ORACLE, NAIVE = "Oracle switch*", "Naive: 10 min ago"
ORDER = [GEN, SW50, SWT, SOFT, ORACLE, NAIVE]
rows, var_rows, thr_rows, preds, chosen = [], [], [], {}, {}
for kind, (target, count_col, cap_series) in TARGETS.items():
    y = {k: v[target].to_numpy(np.float32) for k, v in parts.items()}
    b = {k: (v[count_col].to_numpy() <= BUSY * capacity_of(k, kind)).astype(np.int8)
         for k, v in parts.items()}
    w = {k: capacity_of(k, kind) for k in parts}
    reg_data = {k: (X[k], y[k], w[k]) for k in parts}
    busy = b["test"] == 1
    actual = parts["test"][count_col].to_numpy().astype(float)
    actual_val = parts["val"][count_col].to_numpy().astype(float)
    log("\n================ %s ================" % kind)

    # ---- part 1: objective and hall encoding ----------------------------------
    log("general regressor (rounds by early stopping; test days):")
    log("    %-30s %7s %7s %7s %7s %8s %8s %9s %6s"
        % ("", "rounds", "MAE", "RMSE", "exact", "within1", "busyMAE", "busyBias", "fit s"))
    for name, (mae, cat) in VARIANTS.items():
        t0 = time.perf_counter()
        rounds, val_model, model = fit_two_stage(
            lambda r, es=False: regressor(kind, r, es, mae=mae, cat=cat), reg_data, weighted=mae)
        fit_s = time.perf_counter() - t0
        g = model.predict(X["test"])
        m = scores(machines(g, "test", kind), actual, busy)
        var_rows.append(dict(kind=kind, variant=name, rounds=rounds, fit_s=fit_s, **m))
        log("    %-30s %7d %7.4f %7.4f %6.1f%% %7.1f%% %8.4f %+9.3f %6.1f"
            % (name, rounds, m["mae"], m["rmse"], 100 * m["exact"], 100 * m["within1"],
               m["busy_mae"], m["busy_bias"], fit_s))
        if name == MAIN:
            g_val, g_test, gen_rounds = val_model.predict(X["val"]), g, rounds

    log("busy classifier:")
    clf_data = {k: (X[k], b[k], None) for k in parts}
    for cat in (False, True):
        c_rounds, c_val_model, c_model = fit_two_stage(lambda r, es=False: classifier(r, es, cat), clf_data)
        p = c_model.predict_proba(X["test"])[:, 1]
        log("    hall as a %-8s  %4d rounds, AUC %.4f, average precision %.4f"
            % ("category" if cat else "number", c_rounds, roc_auc_score(busy, p),
               average_precision_score(busy, p)))
    p_val, p_test, clf_rounds = c_val_model.predict_proba(X["val"])[:, 1], p, c_rounds

    # ---- part 2: three-model switch ---------------------------------------------
    bs, bv, tb = b["sub"] == 1, b["val"] == 1, b["train"] == 1
    busy_data = {"sub": (X["sub"][bs], y["sub"][bs], w["sub"][bs]),
                 "val": (X["val"][bv], y["val"][bv], w["val"][bv]),
                 "train": (X["train"][tb], y["train"][tb], w["train"][tb])}
    r_rounds, breg_val, breg = fit_two_stage(
        lambda r, es=False: regressor(kind, r, es), busy_data, weighted=True)
    r_val, r_test = breg_val.predict(X["val"]), breg.predict(X["test"])
    log("\nthree-model switch (%s)" % MAIN)
    log("rounds: general %d, classifier %d, busy regressor %d (on %d busy training rows)"
        % (gen_rounds, clf_rounds, r_rounds, tb.sum()))

    gen_val_mae = np.mean(np.abs(machines(g_val, "val", kind) - actual_val))
    log("validation MAE: general alone %.4f" % gen_val_mae)
    log("    %9s %9s %9s %9s" % ("threshold", "flagged", "MAE", "RMSE"))
    for t in THRESHOLDS:
        err = machines(np.where(p_val >= t, r_val, g_val), "val", kind) - actual_val
        thr_rows.append(dict(kind=kind, threshold=t, flagged=np.mean(p_val >= t),
                             mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err ** 2))))
        r = thr_rows[-1]
        log("    %9.2f %8.2f%% %9.4f %9.4f" % (t, 100 * r["flagged"], r["mae"], r["rmse"]))
    thr = pd.DataFrame([r for r in thr_rows if r["kind"] == kind])
    t_best = float(thr.loc[thr["mae"].idxmin(), "threshold"])
    chosen[kind] = dict(threshold=t_best, gen_val_mae=gen_val_mae)
    log("chosen threshold %.2f (validation MAE %.4f vs general alone %.4f)"
        % (t_best, thr["mae"].min(), gen_val_mae))

    log("held-out test days (%d rows, %d busy)" % (len(actual), busy.sum()))
    log("    " + classifier_report(p_test, busy, 0.5))
    log("    " + classifier_report(p_test, busy, t_best))
    fracs = {GEN: g_test, SW50: np.where(p_test >= 0.5, r_test, g_test),
             SWT: np.where(p_test >= t_best, r_test, g_test),
             SOFT: p_test * r_test + (1 - p_test) * g_test, ORACLE: np.where(busy, r_test, g_test),
             NAIVE: X["test"][:, COL["%s_fraction_10m_ago" % count_col]]}
    log("    %-20s %7s %7s %7s %7s %8s %8s %9s %9s"
        % ("", "MAE", "RMSE", "bias", "exact", "within1", "busyMAE", "busyRMSE", "busyBias"))
    preds[kind] = {"Actual": actual, "flag": p_test >= t_best}
    for name in ORDER:
        pm = machines(fracs[name], "test", kind)
        preds[kind][name] = pm
        m = dict(kind=kind, model=name, **scores(pm, actual, busy))
        rows.append(m)
        log("    %-20s %7.4f %7.4f %+7.3f %6.1f%% %7.1f%% %8.4f %9.4f %+9.3f"
            % (name, m["mae"], m["rmse"], m["bias"], 100 * m["exact"], 100 * m["within1"],
               m["busy_mae"], m["busy_rmse"], m["busy_bias"]))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT_DIR, "switch_gb_10m_test_metrics.csv"), index=False)
var = pd.DataFrame(var_rows)
var.to_csv(os.path.join(OUT_DIR, "general_regressor_variants.csv"), index=False)
thr_all = pd.DataFrame(thr_rows)
thr_all.to_csv(os.path.join(OUT_DIR, "validation_thresholds.csv"), index=False)
log("\nbias = mean(predicted - actual), machines; positive = too optimistic")
log("exact / within1 = share of rows predicted exactly / within 1 machine")
log("* oracle switch uses the true busy label: a ceiling, not a usable model")


# ---- charts ---------------------------------------------------------------
# Aqua and yellow are below 3:1 contrast, so bars carry value labels and lines dashes.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MODELS = [GEN, SW50, SWT, SOFT, NAIVE]
COLORS = {GEN: PALETTE[0], SW50: PALETTE[1], SWT: PALETTE[2], SOFT: PALETTE[4], NAIVE: PALETTE[3]}
DASHES = {GEN: "-", SW50: (0, (1, 1.5)), SWT: (0, (4, 2)), SOFT: (0, (6, 2, 1, 2)),
          NAIVE: (0, (2, 2))}
VAR_COLORS = dict(zip(list(VARIANTS) + [NAIVE], PALETTE))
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

# 1. general regressor: objective x hall encoding, against the naive guess
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
bw = 0.16
for ax, kind in zip(axes, TARGETS):
    v = var[var["kind"] == kind].set_index("variant")
    naive = res[(res["kind"] == kind) & (res["model"] == NAIVE)].iloc[0]
    x = np.arange(2)
    for i, name in enumerate(list(VARIANTS) + [NAIVE]):
        vals = ([naive["mae"], naive["busy_mae"]] if name == NAIVE
                else [v.loc[name, "mae"], v.loc[name, "busy_mae"]])
        bars = ax.bar(x + (i - 2) * bw, vals, bw, color=VAR_COLORS[name], label=name,
                      edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.3f", padding=3, color=INK_2, fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["All rows", "Busy rows (<= %d%% free)" % (100 * BUSY)])
    ax.set_title(kind.capitalize(), loc="left", fontsize=10)
    gridlines(ax)
axes[0].set_ylabel("MAE (machines, lower is better)")
fig.suptitle("General regressor: training objective and hall encoding (held-out test days)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 1))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9)
save(fig, "general_regressor_variants.png")

# 2. held-out MAE, all rows and busy rows
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, kind in zip(axes, TARGETS):
    sub = res[res["kind"] == kind].set_index("model")
    x = np.arange(2)
    for i, name in enumerate(MODELS):
        vals = [sub.loc[name, "mae"], sub.loc[name, "busy_mae"]]
        bars = ax.bar(x + (i - 2) * bw, vals, bw, color=COLORS[name], label=name,
                      edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=INK_2, fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["All rows", "Busy rows (<= %d%% free)" % (100 * BUSY)])
    ax.set_title("%s · tuned threshold %.2f · oracle switch %.3f / %.3f"
                 % (kind.capitalize(), chosen[kind]["threshold"], sub.loc[ORACLE, "mae"],
                    sub.loc[ORACLE, "busy_mae"]), loc="left", fontsize=10)
    gridlines(ax)
axes[0].set_ylabel("MAE (machines, lower is better)")
fig.suptitle("Busy classifier + switched regressors (MAE objective, hall as category): held-out error",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 1))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9)
save(fig, "mae_all_vs_busy.png")

# 3. validation MAE against the classifier threshold
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, kind in zip(axes, TARGETS):
    t = thr_all[thr_all["kind"] == kind]
    ax.axhline(chosen[kind]["gen_val_mae"], color=COLORS[GEN], linewidth=2, label=GEN)
    ax.plot(t["threshold"], t["mae"], color=COLORS[SWT], linestyle=DASHES[SWT], linewidth=2,
            marker="o", markersize=5, label="Switched model")
    tb = chosen[kind]["threshold"]
    best = t.loc[t["threshold"] == tb, "mae"].iloc[0]
    ax.annotate("chosen %.2f\nMAE %.4f" % (tb, best), (tb, best), textcoords="offset points",
                xytext=(0, 28), ha="center", color=INK_2, fontsize=9)
    ax.set_title("%s · validation days" % kind.capitalize(), loc="left", fontsize=10)
    ax.set_xlabel("classifier threshold (switch to the busy regressor when p(busy) >= threshold)")
    gridlines(ax, "both")
axes[0].set_ylabel("MAE (machines)")
axes[0].legend(loc="upper right", fontsize=9)
fig.suptitle("Choosing the switch threshold", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "validation_threshold.png")

# 4. the same busy held-out day as the earlier example charts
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
    flag = preds[kind]["flag"][mask][order]
    ax.fill_between(times, 0, 1, where=flag, transform=ax.get_xaxis_transform(),
                    color=GRID, linewidth=0, label="Classifier says busy")
    ax.plot(times, actual, color=INK, linewidth=2, label="Actual")
    labels = []
    for name in (GEN, SOFT, NAIVE):
        yv = preds[kind][name][mask][order]
        ax.plot(times, yv, color=COLORS[name], linestyle=DASHES[name], linewidth=1.6, label=name)
        labels.append("%s %.2f" % (name.split(":")[0].lower(), np.mean(np.abs(yv - actual))))
    ax.set_title("%s available (capacity %d) · MAE this day: %s"
                 % (kind.capitalize(), TARGETS[kind][2][hall], ", ".join(labels)),
                 loc="left", fontsize=10)
    ax.set_ylabel("machines free")
    ax.set_ylim(bottom=0)
    gridlines(ax)
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=5, fontsize=9)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[1].set_xlabel("time of day")
fig.suptitle("%s, %s (held-out day)" % (hall_name, day), x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "example_day_%s_%s.png" % (hall_name.replace(" ", "_"), day))

log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
