"""Busy regressor trained on the rows the CLASSIFIER calls busy, at several busy definitions.

Before (switch_gb_10m.py) the busy regressor was trained on rows that truly were busy, but
at prediction time it answers for rows the classifier flags, about a third of which are not
busy. Here a second version ("routed") is trained on exactly the rows it will serve:
training rows whose classifier busy probability is >= the routing threshold t.

Those training-row probabilities must be OUT-OF-FOLD: a classifier scoring its own training
rows is overconfident, so its picks there would just be the truly busy rows. Each training
row gets its probability from a classifier trained on the other days (GroupKFold(5) by day).

Busy definitions swept: 10, 20, 30, 40, 50% or fewer machines free (count <= level x capacity).
For each level and machine type:
  classifier       predicts busy at that level (rounds by early stopping on validation days)
  true-busy model  busy regressor trained on truly busy rows (the old way), hard switch,
                   threshold chosen by validation MAE; also its soft blend
  routed model     busy regressor trained on out-of-fold classifier-flagged rows, hard
                   switch, routing threshold t in 0.2..0.8 chosen by validation MAE
The general regressor (MAE objective, hall as category, capacity weights) does not depend on
the busy level and is fitted once. All regressors: grid_gb tuned settings, reg:absoluteerror.

So results compare across levels, busy RMSE / MAE are always measured on the same rows: the
<= 20% free rows used by every earlier script ("busy20"). Each level's own busy rows are
reported too ("own").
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
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings(
    "ignore", message=r".*Falling back to prediction using DMatrix due to mismatched devices")

SMOKE = "--smoke" in sys.argv
DEVICE = "cuda"
SEED = 42
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]
EVAL_BUSY = 0.2
ROUTE_T = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SWITCH_T = np.round(np.arange(0.05, 0.951, 0.05), 2)
OOF_FOLDS = 5
MIN_ROUTED = (200, 50)          # need this many routed fit / validation rows to try a t
MAX_ROUNDS, PATIENCE = 5000, 50
CLASSIFIER = dict(learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bynode=0.8,
                  min_child_weight=1)
if SMOKE:
    MAX_ROUNDS, LEVELS, ROUTE_T = 100, [0.2, 0.5], [0.3, 0.5, 0.7]

DATA = "machine_counts_per_minute_v2.csv"
BEST_PATH = os.path.join("grid_gb output", "best_params.json")
for path, how in ((DATA, "run build_dataset_v2.py"), (BEST_PATH, "run grid_gb.py")):
    if not os.path.exists(path):
        sys.exit("missing %s: %s first" % (path, how))
with open(BEST_PATH, encoding="utf-8") as f:
    BEST = {k: {p: v for p, v in d.items() if p != "n_estimators"} for k, d in json.load(f).items()}

OUT_DIR = "busy_routing smoke output" if SMOKE else "busy_routing output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "busy_routing.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


TIME = ["minute", "hour", "day", "day_of_week", "month", "hall"]
FEATURES = TIME + ["%s_available_fraction_%dm_ago" % (m, t)
                   for m in ("washers", "dryers") for t in (10, 30, 60, 90)]
HALL_CAT = ["c" if c == "hall" else "q" for c in FEATURES]


# ---- models ---------------------------------------------------------------
def regressor(kind, rounds, early_stop=False):
    return XGBRegressor(n_estimators=rounds, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED, objective="reg:absoluteerror", eval_metric="mae",
                        enable_categorical=True, feature_types=HALL_CAT,
                        early_stopping_rounds=PATIENCE if early_stop else None, **BEST[kind])


def classifier(rounds, early_stop=False):
    return XGBClassifier(n_estimators=rounds, objective="binary:logistic", tree_method="hist",
                         device=DEVICE, n_jobs=-1, random_state=SEED, eval_metric="logloss",
                         enable_categorical=True, feature_types=HALL_CAT,
                         early_stopping_rounds=PATIENCE if early_stop else None, **CLASSIFIER)


def fit_reg(kind, Xs, ys, ws, Xv, yv, wv):
    """Early-stopped regressor; returns (model, rounds)."""
    m = regressor(kind, MAX_ROUNDS, True).fit(Xs, ys, sample_weight=ws, eval_set=[(Xv, yv)],
                                              sample_weight_eval_set=[wv], verbose=False)
    return m, m.best_iteration + 1


def oof_proba(Xp, yp, groups, rounds):
    """Out-of-fold busy probability for every row (folds = whole days)."""
    p = np.zeros(len(yp), dtype=np.float32)
    for tr, va in GroupKFold(n_splits=OOF_FOLDS).split(Xp, groups=groups):
        if yp[tr].sum() == 0:
            continue
        p[va] = classifier(rounds).fit(Xp[tr], yp[tr]).predict_proba(Xp[va])[:, 1]
    return p


log("==== started %s (device=%s%s) ===="
    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), DEVICE, ", SMOKE TEST" if SMOKE else ""))

# ---- data -------------------------------------------------------------------
cols = (["timestamp", "washers_available", "dryers_available", "washers_available_fraction",
         "dryers_available_fraction"] + FEATURES)
dtypes = {c: np.float32 for c in cols if c != "timestamp"}
dtypes.update({c: np.int16 for c in TIME + ["washers_available", "dryers_available"]})
df = pd.read_csv(DATA, usecols=cols, dtype=dtypes)
cap = pd.read_csv("hall_capacity.csv").set_index("hall")

dates = df["timestamp"].str[:10]
train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                           .split(df, groups=dates))
sub_pos, val_pos = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
                        .split(train_idx, groups=dates.iloc[train_idx]))
sub_idx, val_idx = train_idx[sub_pos], train_idx[val_pos]
if SMOKE:
    train_idx, test_idx, sub_idx, val_idx = (i[::20] for i in (train_idx, test_idx, sub_idx, val_idx))
IDX = {"train": train_idx, "test": test_idx, "sub": sub_idx, "val": val_idx}
parts = {k: df.iloc[i] for k, i in IDX.items()}
X = {k: v[FEATURES].to_numpy(np.float32) for k, v in parts.items()}
day = {k: dates.iloc[i].to_numpy() for k, i in IDX.items()}
COL = {c: i for i, c in enumerate(FEATURES)}
log("train %d rows / %d days (fit %d, validation %d days), test %d rows / %d days; "
    "%d inputs, hall as a category, MAE objective"
    % (len(train_idx), len(set(day["train"])), len(set(day["sub"])), len(set(day["val"])),
       len(test_idx), len(set(day["test"])), len(FEATURES)))

KINDS = {"washers": ("washers_available_fraction", "washers_available"),
         "dryers": ("dryers_available_fraction", "dryers_available")}


def metrics(pm, actual, busy20, own):
    err = pm - actual
    return dict(mae=np.mean(np.abs(err)), rmse=np.sqrt(np.mean(err ** 2)),
                busy20_mae=np.mean(np.abs(err[busy20])), busy20_rmse=np.sqrt(np.mean(err[busy20] ** 2)),
                busy20_bias=err[busy20].mean(),
                own_rmse=np.sqrt(np.mean(err[own] ** 2)) if own is not None and own.any() else np.nan)


GEN, NAIVE = "General alone", "Naive: 10 min ago"
OLD, NEW, SOFT = "Switch, true-busy model", "Switch, routed model", "Soft blend, true-busy model"
rows, route_rows = [], []
t_start = time.perf_counter()
for kind, (target, count_col) in KINDS.items():
    capk = {k: cap[kind].reindex(v["hall"]).to_numpy().astype(np.float32) for k, v in parts.items()}
    y = {k: v[target].to_numpy(np.float32) for k, v in parts.items()}
    count = {k: v[count_col].to_numpy().astype(np.float32) for k, v in parts.items()}

    def machines(frac, part):
        return np.round(np.clip(frac, 0, 1) * capk[part])

    def val_scores(frac):
        err = machines(frac, "val") - count["val"]
        b = count["val"] <= EVAL_BUSY * capk["val"]
        return np.mean(np.abs(err)), np.sqrt(np.mean(err[b] ** 2))

    busy20 = count["test"] <= EVAL_BUSY * capk["test"]
    log("\n================ %s (%d test rows, %d busy at 20%%) ================"
        % (kind, len(busy20), busy20.sum()))

    # general regressor: fitted once
    t0 = time.perf_counter()
    gm, g_rounds = fit_reg(kind, X["sub"], y["sub"], capk["sub"], X["val"], y["val"], capk["val"])
    g_val = gm.predict(X["val"])
    g_test = regressor(kind, g_rounds).fit(X["train"], y["train"], sample_weight=capk["train"]).predict(X["test"])
    log("general regressor: %d rounds (%.0fs)" % (g_rounds, time.perf_counter() - t0))
    for name, frac in ((GEN, g_test), (NAIVE, X["test"][:, COL["%s_fraction_10m_ago" % count_col]])):
        rows.append(dict(kind=kind, level=np.nan, model=name,
                         **metrics(machines(frac, "test"), count["test"], busy20, None)))
    gen_row, naive_row = rows[-2], rows[-1]
    log("    %-30s MAE %.4f  RMSE %.4f  busy20 MAE %.4f  busy20 RMSE %.4f"
        % (GEN, gen_row["mae"], gen_row["rmse"], gen_row["busy20_mae"], gen_row["busy20_rmse"]))
    log("    %-30s MAE %.4f  RMSE %.4f  busy20 MAE %.4f  busy20 RMSE %.4f"
        % (NAIVE, naive_row["mae"], naive_row["rmse"], naive_row["busy20_mae"], naive_row["busy20_rmse"]))

    for level in LEVELS:
        t0 = time.perf_counter()
        lab = {k: (count[k] <= level * capk[k]).astype(np.int8) for k in parts}
        own = lab["test"] == 1
        log("\n---- %s, busy = %d%% or fewer free (%.2f%% of training rows) ----"
            % (kind, 100 * level, 100 * lab["train"].mean()))

        # classifier: rounds on validation days, final on all training days
        c = classifier(MAX_ROUNDS, True).fit(X["sub"], lab["sub"], eval_set=[(X["val"], lab["val"])],
                                             verbose=False)
        c_rounds = c.best_iteration + 1
        p_val = c.predict_proba(X["val"])[:, 1]
        p_test = classifier(c_rounds).fit(X["train"], lab["train"]).predict_proba(X["test"])[:, 1]
        p_oof_sub = oof_proba(X["sub"], lab["sub"], day["sub"], c_rounds)
        p_oof_train = oof_proba(X["train"], lab["train"], day["train"], c_rounds)
        ap = average_precision_score(own, p_test) if own.any() else np.nan
        log("classifier: %d rounds, test average precision %.4f; out-of-fold average precision "
            "on training days %.4f" % (c_rounds, ap, average_precision_score(lab["train"], p_oof_train)))

        # (a) true-busy regressor, the old way
        bs, bv, bt = lab["sub"] == 1, lab["val"] == 1, lab["train"] == 1
        om, o_rounds = fit_reg(kind, X["sub"][bs], y["sub"][bs], capk["sub"][bs],
                               X["val"][bv], y["val"][bv], capk["val"][bv])
        o_val = om.predict(X["val"])
        o_test = regressor(kind, o_rounds).fit(X["train"][bt], y["train"][bt],
                                               sample_weight=capk["train"][bt]).predict(X["test"])
        old_val = [val_scores(np.where(p_val >= t, o_val, g_val))[0] for t in SWITCH_T]
        t_old = float(SWITCH_T[int(np.argmin(old_val))])

        # (b) routed regressor: trained on out-of-fold classifier-flagged rows
        log("routed model, validation days (busy20 = rows with <= 20% free):")
        log("    %5s %9s %9s %7s %9s %12s" % ("t", "fit rows", "val rows", "rounds", "val MAE", "busy20 RMSE"))
        best = None
        for t in ROUTE_T:
            ms, mv = p_oof_sub >= t, p_val >= t
            if ms.sum() < MIN_ROUTED[0] or mv.sum() < MIN_ROUTED[1]:
                log("    %5.2f %9d %9d   (too few rows, skipped)" % (t, ms.sum(), mv.sum()))
                continue
            rm, r_rounds = fit_reg(kind, X["sub"][ms], y["sub"][ms], capk["sub"][ms],
                                   X["val"][mv], y["val"][mv], capk["val"][mv])
            frac = g_val.copy()
            frac[mv] = rm.predict(X["val"][mv])
            mae, b_rmse = val_scores(frac)
            route_rows.append(dict(kind=kind, level=level, t=t, fit_rows=int(ms.sum()),
                                   val_rows=int(mv.sum()), rounds=r_rounds, val_mae=mae,
                                   val_busy20_rmse=b_rmse))
            log("    %5.2f %9d %9d %7d %9.4f %12.4f" % (t, ms.sum(), mv.sum(), r_rounds, mae, b_rmse))
            if best is None or mae < best[1]:
                best = (t, mae, r_rounds)
        if best is None:
            log("no routing threshold had enough rows; level skipped")
            continue
        t_new, _, r_rounds = best
        mt = p_oof_train >= t_new
        rm = regressor(kind, r_rounds).fit(X["train"][mt], y["train"][mt], sample_weight=capk["train"][mt])
        flag = p_test >= t_new
        new_test = g_test.copy()
        if flag.any():
            new_test[flag] = rm.predict(X["test"][flag])

        log("chosen: true-busy switch at %.2f, routed switch at %.2f (routed model trained on %d rows, "
            "%.0f%% of them truly busy at this level; %d rounds)"
            % (t_old, t_new, mt.sum(), 100 * lab["train"][mt].mean(), r_rounds))
        log("held-out test days:")
        log("    %-30s %7s %7s %10s %11s %10s %9s" % ("", "MAE", "RMSE", "busy20MAE", "busy20RMSE",
                                                     "busy20bias", "ownRMSE"))
        for name, frac in ((GEN, g_test), (OLD, np.where(p_test >= t_old, o_test, g_test)),
                           (NEW, new_test), (SOFT, p_test * o_test + (1 - p_test) * g_test)):
            m = metrics(machines(frac, "test"), count["test"], busy20, own)
            if name != GEN:
                rows.append(dict(kind=kind, level=level, model=name, **m,
                                 threshold={OLD: t_old, NEW: t_new}.get(name, np.nan)))
            log("    %-30s %7.4f %7.4f %10.4f %11.4f %+10.3f %9.4f"
                % (name, m["mae"], m["rmse"], m["busy20_mae"], m["busy20_rmse"], m["busy20_bias"], m["own_rmse"]))
        log("(%.0fs for this level; %.1f min so far)" % (time.perf_counter() - t0, (time.perf_counter() - t_start) / 60))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT_DIR, "busy_routing_test_metrics.csv"), index=False)
pd.DataFrame(route_rows).to_csv(os.path.join(OUT_DIR, "routing_thresholds_validation.csv"), index=False)

log("\nsummary, held-out test days (busy20 = rows with <= 20% free, the same rows at every level)")
for kind in KINDS:
    r = res[res["kind"] == kind]
    gen, naive = r[r["model"] == GEN].iloc[0], r[r["model"] == NAIVE].iloc[0]
    log("\n%s: general alone MAE %.4f, busy20 RMSE %.4f | naive MAE %.4f, busy20 RMSE %.4f"
        % (kind, gen["mae"], gen["busy20_rmse"], naive["mae"], naive["busy20_rmse"]))
    log("    %6s | %-26s | %-26s | %-26s" % ("level", "true-busy switch", "routed switch", "soft blend (true-busy)"))
    log("    %6s | %-26s | %-26s | %-26s" % ("", "MAE    busy20RMSE", "MAE    busy20RMSE", "MAE    busy20RMSE"))
    for level in sorted(r["level"].dropna().unique()):
        cells = []
        for name in (OLD, NEW, SOFT):
            m = r[(r["level"] == level) & (r["model"] == name)].iloc[0]
            cells.append("%.4f  %.4f" % (m["mae"], m["busy20_rmse"]))
        log("    %5d%% | %-26s | %-26s | %-26s" % (100 * level, *cells))


# ---- chart ------------------------------------------------------------------
# Aqua and yellow are below 3:1 contrast: lines carry dash patterns and markers.
COLORS = {GEN: "#2a78d6", OLD: "#eb6834", NEW: "#1baf7a", SOFT: "#e87ba4", NAIVE: "#eda100"}
DASHES = {GEN: "-", OLD: (0, (1, 1.5)), NEW: (0, (4, 2)), SOFT: (0, (6, 2, 1, 2)), NAIVE: (0, (2, 2))}
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2, "text.color": INK, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
for row, kind in enumerate(KINDS):
    r = res[res["kind"] == kind]
    for col, (metric, label) in enumerate((("busy20_rmse", "busy-row RMSE (rows with <= 20% free)"),
                                           ("mae", "MAE, all rows"))):
        ax = axes[row, col]
        levels = sorted(r["level"].dropna().unique())
        xs = [100 * l for l in levels]
        for name in (GEN, NAIVE):
            v = r[r["model"] == name][metric].iloc[0]
            ax.plot(xs, [v] * len(xs), color=COLORS[name], linestyle=DASHES[name], linewidth=2, label=name)
        for name in (OLD, NEW, SOFT):
            v = [r[(r["level"] == l) & (r["model"] == name)][metric].iloc[0] for l in levels]
            ax.plot(xs, v, color=COLORS[name], linestyle=DASHES[name], linewidth=2, marker="o",
                    markersize=5, label=name)
            if name == NEW:
                for xx, vv in zip(xs, v):
                    ax.annotate("%.3f" % vv, (xx, vv), textcoords="offset points", xytext=(0, 8),
                                ha="center", fontsize=8, color=INK_2)
        ax.set_xticks(xs)
        ax.set_xticklabels(["<= %d%%" % x for x in xs])
        ax.set_title("%s · %s" % (kind.capitalize(), label), loc="left", fontsize=10)
        ax.set_ylabel("machines")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
axes[1, 0].set_xlabel("busy definition used to train the classifier and busy model (share free)")
axes[1, 1].set_xlabel("busy definition used to train the classifier and busy model (share free)")
fig.suptitle("Training the busy model on classifier-flagged rows, by busy definition (held-out test days)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 1))
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9)
path = os.path.join(OUT_DIR, "busy_routing.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
log("\nsaved %s" % path)
log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
