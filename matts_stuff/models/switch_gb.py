"""Switching model: a busy / not-busy classifier decides which regressor answers.

Three XGBoost models per target (washers, dryers), all on the GPU:
  1. General regressor  the tuned gradient boosting from grid_gb.py
                        (settings and rounds read from grid_gb output/best_params.json),
                        trained on every training row.
  2. Busy classifier    predicts the new 0/1 column <kind>_busy, which is 1 when
                        20% or fewer machines are actually free.
  3. Busy regressor     the same settings as 1, trained only on busy rows.
At prediction time, if the classifier's busy probability is at least the
threshold, the busy regressor answers; otherwise the general one does.

The busy column is only ever the classifier's target. It is never a regressor
feature, because it is computed from the answer and would leak it.

Choosing the threshold fairly: 15% of the TRAINING days are held out as
validation days. All three models are fitted on the remaining training days,
the threshold with the lowest validation MAE (machines) is chosen, the models
are refit on all training days, and only then scored once on the same 91 test
days as every other script. The classifier's and busy regressor's numbers of
rounds come from early stopping on the validation days.

Also reported (test days):
  Switch @ 0.50    the plain 50% cut-off
  Soft blend       p * busy regressor + (1 - p) * general regressor
  Oracle switch*   switches on the TRUE busy label: not usable in practice, it
                   shows the best this design could do with a perfect classifier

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
TEST_SIZE = 0.2
VAL_SIZE = 0.15          # share of training days used to choose the threshold
BUSY = 0.2               # busy = 20% or fewer machines actually free
MAX_ROUNDS, PATIENCE = 3000, 50
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
CLASSIFIER = dict(learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bynode=0.8,
                  min_child_weight=1)
if SMOKE:
    MAX_ROUNDS = 50

BEST_PATH = os.path.join("grid_gb output", "best_params.json")
if not os.path.exists(BEST_PATH):
    sys.exit("missing %s: run grid_gb.py first" % BEST_PATH)
with open(BEST_PATH, encoding="utf-8") as f:
    BEST = json.load(f)

OUT_DIR = "switch_gb smoke output" if SMOKE else "switch_gb output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "switch_gb.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


# ---- models ---------------------------------------------------------------
def regressor(kind, rounds=None, early_stop=False):
    """Tuned gradient boosting; rounds default to grid_gb's refit rounds."""
    params = dict(BEST[kind])
    default_rounds = params.pop("n_estimators")
    return XGBRegressor(n_estimators=rounds or default_rounds, tree_method="hist",
                        device=DEVICE, n_jobs=-1, random_state=SEED, eval_metric="rmse",
                        early_stopping_rounds=PATIENCE if early_stop else None, **params)


def classifier(rounds, early_stop=False):
    return XGBClassifier(n_estimators=rounds, objective="binary:logistic", tree_method="hist",
                         device=DEVICE, n_jobs=-1, random_state=SEED, eval_metric="logloss",
                         early_stopping_rounds=PATIENCE if early_stop else None, **CLASSIFIER)


def timed_fit(model, Xfit, yfit, **kw):
    t0 = time.perf_counter()
    model.fit(Xfit, yfit, **kw)
    return model, time.perf_counter() - t0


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

# the new feature: 1 when 20% or fewer machines are free (classifier target only)
for kind, (_, count_col, cap_series) in TARGETS.items():
    capacity = cap_series.reindex(df["hall"]).to_numpy()
    df[kind + "_busy"] = (df[count_col].to_numpy() <= BUSY * capacity).astype(np.int8)
assert not {"washers_busy", "dryers_busy"} & set(FEATURES)

dates = df["timestamp"].str[:10]
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
train_idx, test_idx = next(gss.split(df, groups=dates))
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
for kind in TARGETS:
    log("%s_busy = 1 on %.2f%% of training rows, %.2f%% of test rows"
        % (kind, 100 * parts["train"][kind + "_busy"].mean(),
           100 * parts["test"][kind + "_busy"].mean()))


def machines(frac, part, kind):
    capacity = TARGETS[kind][2].reindex(parts[part]["hall"]).to_numpy()
    return np.round(np.clip(frac, 0, 1) * capacity)


def scores(pm, actual, busy):
    err = pm - actual
    return dict(mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err ** 2)), bias=err.mean(),
                exact=np.mean(err == 0), within1=np.mean(np.abs(err) <= 1),
                busy_mae=np.mean(np.abs(err[busy])), busy_rmse=np.sqrt(np.mean(err[busy] ** 2)),
                busy_bias=err[busy].mean())


def classifier_report(p, busy, t):
    flag = p >= t
    return ("threshold %.2f: flags %.2f%% of rows, precision %.3f, recall %.3f"
            % (t, 100 * flag.mean(), busy[flag].mean() if flag.any() else np.nan,
               flag[busy].mean()))


GEN, SW50, SWT, SOFT = "Tuned GB (general)", "Switch @ 0.50", "Switch @ tuned", "Soft blend"
ORACLE, NAIVE = "Oracle switch*", "Naive: 30 min ago"
ORDER = [GEN, SW50, SWT, SOFT, ORACLE, NAIVE]
rows, thr_rows, preds, chosen = [], [], {}, {}
for kind, (target, count_col, cap_series) in TARGETS.items():
    busy_col = kind + "_busy"
    y = {k: v[target].to_numpy(np.float32) for k, v in parts.items()}
    b = {k: v[busy_col].to_numpy() for k, v in parts.items()}
    log("\n---- %s ----" % kind)

    # 1. fit on the fit days, choose rounds and threshold on the validation days
    gen, s_gen = timed_fit(regressor(kind), X["sub"], y["sub"])
    clf, s_clf = timed_fit(classifier(MAX_ROUNDS, early_stop=True), X["sub"], b["sub"],
                           eval_set=[(X["val"], b["val"])], verbose=False)
    clf_rounds = clf.best_iteration + 1
    bs, bv = b["sub"] == 1, b["val"] == 1
    breg, s_breg = timed_fit(regressor(kind, MAX_ROUNDS, early_stop=True), X["sub"][bs], y["sub"][bs],
                             eval_set=[(X["val"][bv], y["val"][bv])], verbose=False)
    breg_rounds = breg.best_iteration + 1
    log("fitted on %d days: general %d rounds (%.1fs), classifier best at %d rounds (%.1fs), "
        "busy regressor on %d busy rows, best at %d rounds (%.1fs)"
        % (dates.iloc[sub_idx].nunique(), BEST[kind]["n_estimators"], s_gen, clf_rounds, s_clf,
           bs.sum(), breg_rounds, s_breg))

    g_val = gen.predict(X["val"])
    p_val = clf.predict_proba(X["val"], iteration_range=(0, clf_rounds))[:, 1]
    r_val = breg.predict(X["val"], iteration_range=(0, breg_rounds))
    actual_val = parts["val"][count_col].to_numpy().astype(float)
    gen_val_mae = np.mean(np.abs(machines(g_val, "val", kind) - actual_val))
    log("validation classifier: AUC %.4f, average precision %.4f"
        % (roc_auc_score(bv, p_val), average_precision_score(bv, p_val)))
    log("validation MAE (machines): general alone %.4f" % gen_val_mae)
    log("    %9s %9s %9s %9s" % ("threshold", "flagged", "MAE", "RMSE"))
    for t in THRESHOLDS:
        pm = machines(np.where(p_val >= t, r_val, g_val), "val", kind)
        err = pm - actual_val
        thr_rows.append(dict(kind=kind, threshold=t, flagged=np.mean(p_val >= t),
                             mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err ** 2))))
        r = thr_rows[-1]
        log("    %9.2f %8.2f%% %9.4f %9.4f" % (t, 100 * r["flagged"], r["mae"], r["rmse"]))
    thr = pd.DataFrame([r for r in thr_rows if r["kind"] == kind])
    t_best = float(thr.loc[thr["mae"].idxmin(), "threshold"])
    chosen[kind] = dict(threshold=t_best, gen_val_mae=gen_val_mae, clf_rounds=clf_rounds,
                        breg_rounds=breg_rounds)
    log("chosen threshold %.2f (validation MAE %.4f vs general alone %.4f)"
        % (t_best, thr["mae"].min(), gen_val_mae))

    # 2. refit on all training days, score once on the test days
    tb = b["train"] == 1
    gen, s_gen = timed_fit(regressor(kind), X["train"], y["train"])
    clf, s_clf = timed_fit(classifier(clf_rounds), X["train"], b["train"])
    breg, s_breg = timed_fit(regressor(kind, breg_rounds), X["train"][tb], y["train"][tb])
    g = gen.predict(X["test"])
    p = clf.predict_proba(X["test"])[:, 1]
    r = breg.predict(X["test"])
    busy = b["test"] == 1
    actual = parts["test"][count_col].to_numpy().astype(float)

    log("held-out test days (%d rows, %d busy); refit %.1fs / %.1fs / %.1fs"
        % (len(actual), busy.sum(), s_gen, s_clf, s_breg))
    log("classifier: AUC %.4f, average precision %.4f"
        % (roc_auc_score(busy, p), average_precision_score(busy, p)))
    log("    " + classifier_report(p, busy, 0.5))
    log("    " + classifier_report(p, busy, t_best))
    fracs = {GEN: g, SW50: np.where(p >= 0.5, r, g), SWT: np.where(p >= t_best, r, g),
             SOFT: p * r + (1 - p) * g, ORACLE: np.where(busy, r, g),
             NAIVE: parts["test"]["%s_fraction_30m_ago" % count_col].to_numpy()}
    log("    %-20s %7s %7s %7s %7s %8s %8s %9s %9s"
        % ("", "MAE", "RMSE", "bias", "exact", "within1", "busyMAE", "busyRMSE", "busyBias"))
    preds[kind] = {"Actual": actual, "flag": p >= t_best}
    for name in ORDER:
        pm = machines(fracs[name], "test", kind)
        preds[kind][name] = pm
        m = dict(kind=kind, model=name, **scores(pm, actual, busy))
        rows.append(m)
        log("    %-20s %7.4f %7.4f %+7.3f %6.1f%% %7.1f%% %8.4f %9.4f %+9.3f"
            % (name, m["mae"], m["rmse"], m["bias"], 100 * m["exact"], 100 * m["within1"],
               m["busy_mae"], m["busy_rmse"], m["busy_bias"]))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT_DIR, "switch_gb_test_metrics.csv"), index=False)
thr_all = pd.DataFrame(thr_rows)
thr_all.to_csv(os.path.join(OUT_DIR, "switch_gb_validation_thresholds.csv"), index=False)
log("\nbias = mean(predicted - actual), machines; positive = too optimistic")
log("exact / within1 = share of rows predicted exactly / within 1 machine")
log("* oracle switch uses the true busy label: a ceiling, not a usable model")


# ---- charts ---------------------------------------------------------------
# One color per model in every chart; Actual is ink. Aqua and yellow are below
# 3:1 contrast, so bars carry value labels and lines carry dash patterns.
MODELS = [GEN, SW50, SWT, SOFT, NAIVE]
COLORS = {GEN: "#2a78d6", SW50: "#eb6834", SWT: "#1baf7a", SOFT: "#e87ba4", NAIVE: "#eda100"}
DASHES = {GEN: "-", SW50: (0, (1, 1.5)), SWT: (0, (4, 2)), SOFT: (0, (6, 2, 1, 2)),
          NAIVE: (0, (2, 2))}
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

# 1. held-out MAE, all rows and busy rows
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
w = 0.16
for ax, kind in zip(axes, TARGETS):
    sub = res[res["kind"] == kind].set_index("model")
    x = np.arange(2)
    for i, name in enumerate(MODELS):
        vals = [sub.loc[name, "mae"], sub.loc[name, "busy_mae"]]
        bars = ax.bar(x + (i - 2) * w, vals, w, color=COLORS[name], label=name,
                      edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=INK_2, fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["All rows", "Busy rows (<= %d%% free)" % (100 * BUSY)])
    ax.set_title("%s · tuned threshold %.2f · oracle switch %.3f / %.3f"
                 % (kind.capitalize(), chosen[kind]["threshold"], sub.loc[ORACLE, "mae"],
                    sub.loc[ORACLE, "busy_mae"]), loc="left", fontsize=10)
    gridlines(ax)
axes[0].set_ylabel("MAE (machines, lower is better)")
fig.suptitle("Busy classifier + switched regressors: held-out error",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 1))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9)
save(fig, "mae_all_vs_busy.png")

# 2. validation MAE against the classifier threshold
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

# 3. the same busy held-out day as the earlier example charts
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
    for name in (GEN, SWT):
        yv = preds[kind][name][mask][order]
        ax.plot(times, yv, color=COLORS[name], linestyle=DASHES[name], linewidth=1.6, label=name)
        labels.append("%s %.2f" % (name.lower(), np.mean(np.abs(yv - actual))))
    ax.set_title("%s available (capacity %d) · threshold %.2f · MAE this day: %s"
                 % (kind.capitalize(), TARGETS[kind][2][hall], chosen[kind]["threshold"],
                    ", ".join(labels)), loc="left", fontsize=10)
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
