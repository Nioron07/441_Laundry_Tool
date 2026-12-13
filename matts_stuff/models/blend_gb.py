"""Final pipeline: MAE-tuned general regressor + soft blend with a busy model.

Data: machine_counts_per_minute_v2.csv (build_dataset_v2.py): 10/30/60/90-minute history
and washers_busy / dryers_busy = 1 when 30% or fewer machines are free.
Inputs (all three models): minute, hour, day, day_of_week, month, hall (as a category)
+ washer and dryer fractions 10, 30, 60 and 90 minutes ago. The busy flag is only the
classifier's target, never an input.

  general regressor   grid_gb_mae settings + round count (reg:absoluteerror, capacity weights)
  busy classifier     p = probability that <= 30% of machines are free right now
  busy regressor      same settings as the general one, trained only on truly busy rows
  prediction          p * busy regressor + (1 - p) * general regressor   (soft blend)

Why a soft blend and not a switch: busy_routing.py showed hard switches (on true-busy or
classifier-routed rows, at any threshold) never beat the general model, while the blend
cut busy-row RMSE by 11-15% at the 30% busy level for ~0.002 MAE.

Classifier and busy-regressor rounds come from early stopping on validation days (15% of
the training days); everything is then refit on all training days and scored once on the
91 test days. Busy-row metrics use the same <= 20% free rows as every earlier script
("busy20"); "busy30" is this script's own busy definition.
The three fitted models are saved to OUT_DIR/models as XGBoost JSON.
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
EVAL_BUSY = 0.2
MAX_ROUNDS, PATIENCE = 5000, 50
CLASSIFIER = dict(learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bynode=0.8,
                  min_child_weight=1)
if SMOKE:
    MAX_ROUNDS = 100

DATA = "machine_counts_per_minute_v2.csv"
PARAMS_PATH = os.path.join("grid_gb_mae smoke output" if SMOKE else "grid_gb_mae output",
                           "best_params.json")
for path, how in ((DATA, "run build_dataset_v2.py"), (PARAMS_PATH, "run grid_gb_mae.py")):
    if not os.path.exists(path):
        sys.exit("missing %s: %s first" % (path, how))
with open(PARAMS_PATH, encoding="utf-8") as f:
    TUNED = json.load(f)

OUT_DIR = "blend_gb smoke output" if SMOKE else "blend_gb output"
os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
_log = open(os.path.join(OUT_DIR, "blend_gb.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


TIME = ["minute", "hour", "day", "day_of_week", "month", "hall"]
FEATURES = TIME + ["%s_available_fraction_%dm_ago" % (m, t)
                   for m in ("washers", "dryers") for t in (10, 30, 60, 90)]
HALL_CAT = ["c" if c == "hall" else "q" for c in FEATURES]


def regressor(kind, rounds=None, early_stop=False):
    p = dict(TUNED[kind])
    n = p.pop("n_estimators")
    return XGBRegressor(n_estimators=rounds or n, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED, objective="reg:absoluteerror", eval_metric="mae",
                        enable_categorical=True, feature_types=HALL_CAT,
                        early_stopping_rounds=PATIENCE if early_stop else None, **p)


def classifier(rounds, early_stop=False):
    return XGBClassifier(n_estimators=rounds, objective="binary:logistic", tree_method="hist",
                         device=DEVICE, n_jobs=-1, random_state=SEED, eval_metric="logloss",
                         enable_categorical=True, feature_types=HALL_CAT,
                         early_stopping_rounds=PATIENCE if early_stop else None, **CLASSIFIER)


log("==== started %s (device=%s%s) ===="
    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), DEVICE, ", SMOKE TEST" if SMOKE else ""))
log("settings from %s" % PARAMS_PATH)
for kind, p in TUNED.items():
    log("    %-8s %s" % (kind, p))

cols = (["timestamp", "washers_available", "dryers_available", "washers_available_fraction",
         "dryers_available_fraction", "washers_busy", "dryers_busy"] + FEATURES)
dtypes = {c: np.float32 for c in cols if c != "timestamp"}
dtypes.update({c: np.int16 for c in TIME + ["washers_available", "dryers_available"]})
dtypes.update({"washers_busy": np.int8, "dryers_busy": np.int8})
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
parts = {k: df.iloc[i] for k, i in
         (("train", train_idx), ("test", test_idx), ("sub", sub_idx), ("val", val_idx))}
X = {k: v[FEATURES].to_numpy(np.float32) for k, v in parts.items()}
COL = {c: i for i, c in enumerate(FEATURES)}
log("train %d rows / %d days (fit %d, validation %d days), test %d rows / %d days"
    % (len(train_idx), dates.iloc[train_idx].nunique(), dates.iloc[sub_idx].nunique(),
       dates.iloc[val_idx].nunique(), len(test_idx), dates.iloc[test_idx].nunique()))

TARGETS = {"washers": ("washers_available_fraction", "washers_available"),
           "dryers": ("dryers_available_fraction", "dryers_available")}
GEN, BLEND, NAIVE = "Tuned GB (general)", "Soft blend", "Naive: 10 min ago"
MODELS = [GEN, BLEND, NAIVE]
rows, preds = [], {}
for kind, (target, count_col) in TARGETS.items():
    capk = {k: cap[kind].reindex(v["hall"]).to_numpy().astype(np.float32) for k, v in parts.items()}
    y = {k: v[target].to_numpy(np.float32) for k, v in parts.items()}
    b = {k: v[kind + "_busy"].to_numpy() for k, v in parts.items()}
    actual = parts["test"][count_col].to_numpy().astype(float)
    busy20 = actual <= EVAL_BUSY * capk["test"]
    busy30 = b["test"] == 1
    log("\n---- %s (busy = <= 30%% free on %.2f%% of training rows) ----" % (kind, 100 * b["train"].mean()))

    t0 = time.perf_counter()
    gen = regressor(kind).fit(X["train"], y["train"], sample_weight=capk["train"])
    log("general regressor: %d rounds (%.0fs)" % (TUNED[kind]["n_estimators"], time.perf_counter() - t0))

    c = classifier(MAX_ROUNDS, True).fit(X["sub"], b["sub"], eval_set=[(X["val"], b["val"])], verbose=False)
    c_rounds = c.best_iteration + 1
    clf = classifier(c_rounds).fit(X["train"], b["train"])

    bs, bv, bt = b["sub"] == 1, b["val"] == 1, b["train"] == 1
    r = regressor(kind, MAX_ROUNDS, True).fit(
        X["sub"][bs], y["sub"][bs], sample_weight=capk["sub"][bs],
        eval_set=[(X["val"][bv], y["val"][bv])], sample_weight_eval_set=[capk["val"][bv]], verbose=False)
    r_rounds = r.best_iteration + 1
    breg = regressor(kind, r_rounds).fit(X["train"][bt], y["train"][bt], sample_weight=capk["train"][bt])
    log("busy classifier: %d rounds; busy regressor: %d rounds on %d busy training rows"
        % (c_rounds, r_rounds, bt.sum()))

    g = gen.predict(X["test"])
    p = clf.predict_proba(X["test"])[:, 1]
    rb = breg.predict(X["test"])
    log("classifier on test days: AUC %.4f, average precision %.4f"
        % (roc_auc_score(busy30, p), average_precision_score(busy30, p)))
    for name, m in (("general", gen), ("busy_classifier", clf), ("busy_regressor", breg)):
        m.save_model(os.path.join(OUT_DIR, "models", "%s_%s.json" % (kind, name)))

    fracs = {GEN: g, BLEND: p * rb + (1 - p) * g,
             NAIVE: X["test"][:, COL["%s_fraction_10m_ago" % count_col]]}
    log("held-out test days (%d rows; %d with <= 20%% free, %d with <= 30%% free):"
        % (len(actual), busy20.sum(), busy30.sum()))
    log("    %-20s %7s %7s %7s %7s %8s %10s %11s %11s %11s"
        % ("", "MAE", "RMSE", "bias", "exact", "within1", "busy20MAE", "busy20RMSE", "busy20bias",
           "busy30RMSE"))
    preds[kind] = {"Actual": actual, "p": p}
    for name in MODELS:
        pm = np.round(np.clip(fracs[name], 0, 1) * capk["test"])
        preds[kind][name] = pm
        err = pm - actual
        m = dict(kind=kind, model=name, mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err ** 2)),
                 bias=err.mean(), exact=np.mean(err == 0), within1=np.mean(np.abs(err) <= 1),
                 busy20_mae=np.mean(np.abs(err[busy20])), busy20_rmse=np.sqrt(np.mean(err[busy20] ** 2)),
                 busy20_bias=err[busy20].mean(), busy30_rmse=np.sqrt(np.mean(err[busy30] ** 2)))
        rows.append(m)
        log("    %-20s %7.4f %7.4f %+7.3f %6.1f%% %7.1f%% %10.4f %11.4f %+11.3f %11.4f"
            % (name, m["mae"], m["rmse"], m["bias"], 100 * m["exact"], 100 * m["within1"],
               m["busy20_mae"], m["busy20_rmse"], m["busy20_bias"], m["busy30_rmse"]))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT_DIR, "blend_gb_test_metrics.csv"), index=False)
log("\nbias = mean(predicted - actual), machines; positive = too optimistic")
log("exact / within1 = share of rows predicted exactly / within 1 machine")
log("models saved to %s" % os.path.join(OUT_DIR, "models"))


# ---- charts ---------------------------------------------------------------
# Yellow is below 3:1 contrast: bars carry value labels, lines carry dash patterns.
COLORS = {GEN: "#2a78d6", BLEND: "#e87ba4", NAIVE: "#eda100"}
DASHES = {GEN: "-", BLEND: (0, (6, 2, 1, 2)), NAIVE: (0, (2, 2))}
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
# 1. MAE and busy-row RMSE
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
w = 0.26
for ax, kind in zip(axes, TARGETS):
    sub = res[res["kind"] == kind].set_index("model")
    x = np.arange(3)
    for i, name in enumerate(MODELS):
        vals = [sub.loc[name, "mae"], sub.loc[name, "busy20_mae"], sub.loc[name, "busy20_rmse"]]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=COLORS[name], label=name,
                      edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.3f", padding=3, color=INK_2, fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["MAE, all rows", "MAE, <= 20% free", "RMSE, <= 20% free"])
    ax.set_title(kind.capitalize(), loc="left", fontsize=11)
    ax.set_ylabel("machines (lower is better)")
    gridlines(ax)
fig.suptitle("Final pipeline: MAE-tuned gradient boosting + soft blend (held-out test days)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 1))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
save(fig, "test_metrics.png")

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
    p = preds[kind]["p"][mask][order]
    ax.fill_between(times, 0, p, transform=ax.get_xaxis_transform(), color=GRID, linewidth=0,
                    step="mid", label="Busy probability (band height)")
    ax.plot(times, actual, color=INK, linewidth=2, label="Actual")
    labels = []
    for name in MODELS:
        yv = preds[kind][name][mask][order]
        ax.plot(times, yv, color=COLORS[name], linestyle=DASHES[name], linewidth=1.6, label=name)
        labels.append("%s %.2f" % (name.split(":")[0].split(" (")[0].lower(), np.mean(np.abs(yv - actual))))
    ax.set_title("%s available (capacity %d) · MAE this day: %s"
                 % (kind.capitalize(), cap.loc[hall, kind], ", ".join(labels)), loc="left", fontsize=10)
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
