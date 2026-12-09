"""Stacked recursive forecaster: general + busy + typical day, combined by a meta-model.

Base models (level 0), per machine type, inputs = stack_features.NEW_FEATURES
(time, hall as a category, 10/30/60/90-minute history, typical / dev / trend):
  general   grid_gb_mae settings, reg:absoluteerror, capacity weights
  busy      same settings, trained only on rows with <= 30% free (<kind>_busy)
  typical   the typical-day value itself (no model)
Meta-model (level 1), per machine type: XGBoost reg:absoluteerror on the three base
predictions (machines) + horizon, hour, weekday, hall, capacity and the real state at the
forecast origin. It STARTS FROM the general model's prediction (base_margin) and only learns
corrections, so where the general model is already right (short horizons) it can stay close.

Training on its own predictions (DAgger-style):
  * training days are split into 5 folds of whole days; for each fold the base models are
    fitted on the other folds, with a typical-day table that also leaves out ALL of the
    fold's days (no leak through the averages), and forecast the fold's days recursively
    (origins every hour, 10-minute steps to 23:50) -> out-of-fold meta rows
  * iteration 1 feeds back the general model's predictions; iteration i > 1 feeds back the
    iteration i-1 meta-model's own outputs. Each meta-model trains on the rows of all
    iterations so far.
  * iterations stop once no machine type's honest validation MAE (below) improves by at
    least MIN_GAIN (1%) over the previous iteration, or at MAX_ITER.
Honest validation: 20% of training days ("validation days") never give meta-model training
rows. Each iteration's meta-model is run as a true rest-of-day forecaster (feeding back its
own outputs) on those days; that MAE by horizon picks the final iteration per machine type.
Meta rounds: early stopping on 15% of the remaining days' rows. Final models: base models
refit on all training days; meta-models refit on all rows with the chosen rounds.
Outputs: models + stack_config.json in OUT_DIR/models, log, CSV and charts.
Run with --smoke for a fast check (results meaningless).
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
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

from recursion import make_origins, recurse, subset
from stack_features import KINDS, NEW_FEATURES, Data, Typical, ftypes, matrix, predict

warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix")
warnings.filterwarnings("ignore", message=r".*mismatched devices")

SMOKE = "--smoke" in sys.argv
DEVICE, SEED, FOLDS = "cuda", 42, 5
MAX_ITER = 20            # hard cap on meta iterations
MIN_GAIN = 0.01         # stop once no machine type improves validation MAE by >= 1% over the previous iteration
VAL_DAY_SHARE = 0.2
MAX_ROUNDS, PATIENCE = 5000, 50
META = ["gen", "busy", "typ", "horizon", "hour", "day_of_week", "hall", "cap",
        "origin_count", "origin_dev", "origin_trend"]
META_PARAMS = dict(max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bynode=0.8,
                   min_child_weight=50)
ORIGIN_HOURS = range(23)
REPORT_H = [10, 60, 180, 360, 720]
if SMOKE:
    MAX_ROUNDS = 60

OUT_DIR = "stack_gb smoke output" if SMOKE else "stack_gb output"
os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
_log = open(os.path.join(OUT_DIR, "stack_gb.log"), "w", encoding="utf-8", buffering=1)
T0 = time.perf_counter()


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


def elapsed():
    return "%.1f min" % ((time.perf_counter() - T0) / 60)


with open(os.path.join("grid_gb_mae output", "best_params.json"), encoding="utf-8") as f:
    TUNED = {k: {p: v for p, v in d.items() if p != "n_estimators"} for k, d in json.load(f).items()}


def base_model(kind, rounds, early_stop=False):
    return XGBRegressor(n_estimators=rounds, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED, objective="reg:absoluteerror", eval_metric="mae",
                        enable_categorical=True, feature_types=ftypes(NEW_FEATURES),
                        early_stopping_rounds=PATIENCE if early_stop else None, **TUNED[kind])


def meta_model(rounds, early_stop=False):
    return XGBRegressor(n_estimators=rounds, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED, objective="reg:absoluteerror", eval_metric="mae",
                        enable_categorical=True, feature_types=ftypes(META),
                        early_stopping_rounds=PATIENCE if early_stop else None, **META_PARAMS)


def meta_X(src, kind):
    return matrix({n: src["%s_%s" % (kind, n)] if "%s_%s" % (kind, n) in src else src[n] for n in META}, META)


log("==== started %s%s ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ", SMOKE TEST" if SMOKE else ""))
data = Data(smoke=SMOKE)
log("data loaded (%s): train %d rows / %d days, test %d rows / %d days; %d base inputs"
    % (elapsed(), len(data.train_idx), len(data.train_days), len(data.test_idx), len(data.test_days),
       len(NEW_FEATURES)))
Y = {k: data.frac[k] for k in KINDS}
B = {k: data.df["%s_busy" % k].to_numpy() == 1 for k in KINDS}


def fit_base(idx, rounds, typical):
    """General + busy per kind on rows idx (fixed rounds), inputs built with `typical`."""
    X = data.X(idx, NEW_FEATURES, typical)
    out = {}
    for k in KINDS:
        out[k] = {}
        for which in ("general", "busy"):
            sel = B[k][idx] if which == "busy" else np.ones(len(idx), bool)
            r = idx[sel]
            out[k][which] = base_model(k, rounds[k][which]).fit(
                X[sel], Y[k][r], sample_weight=data.capk[k][r]).get_booster()
    return out


# ---- 1. base-model rounds by early stopping on the validation days ----------------------
rounds = {}
Xs, Xv = data.X(data.sub_idx, NEW_FEATURES), data.X(data.val_idx, NEW_FEATURES)
for k in KINDS:
    rounds[k] = {}
    for which in ("general", "busy"):
        ss = B[k][data.sub_idx] if which == "busy" else np.ones(len(data.sub_idx), bool)
        vs = B[k][data.val_idx] if which == "busy" else np.ones(len(data.val_idx), bool)
        rs, rv = data.sub_idx[ss], data.val_idx[vs]
        m = base_model(k, MAX_ROUNDS, True).fit(
            Xs[ss], Y[k][rs], sample_weight=data.capk[k][rs], eval_set=[(Xv[vs], Y[k][rv])],
            sample_weight_eval_set=[data.capk[k][rv]], verbose=False)
        rounds[k][which] = m.best_iteration + 1
        log("    %s %-7s %4d rounds" % (k, which, rounds[k][which]))
del Xs, Xv
log("base rounds chosen (%s)" % elapsed())


# ---- step functions ---------------------------------------------------------------------
def base_step(models):
    def step(feats, ctx):
        X = matrix(feats, NEW_FEATURES)
        extra = {}
        for k in KINDS:
            cap = ctx["%s_cap" % k]
            extra["%s_gen" % k] = np.clip(predict(models[k]["general"], X, NEW_FEATURES), 0, 1) * cap
            extra["%s_busy" % k] = np.clip(predict(models[k]["busy"], X, NEW_FEATURES), 0, 1) * cap
            extra["%s_typ" % k] = feats["%s_typical" % k] * cap
        return extra
    return step


def general_step(models):
    base = base_step(models)

    def step(feats, ctx):
        extra = base(feats, ctx)
        return {k: extra["%s_gen" % k].copy() for k in KINDS}, extra
    return step


def stacked_step(models, metas):
    base = base_step(models)

    def step(feats, ctx):
        extra = base(feats, ctx)
        src = {**ctx, **extra}
        return {k: predict(metas[k], meta_X(src, k), META, base_margin=extra["%s_gen" % k])
                for k in KINDS}, extra
    return step


# ---- 2. folds: fold-aware typical tables, base models, origins ---------------------------
rng = np.random.default_rng(SEED)
days_shuffled = rng.permutation(data.train_days)
val_days = np.sort(days_shuffled[:int(VAL_DAY_SHARE * len(days_shuffled))])
fold_days = np.array_split(rng.permutation(data.train_days), FOLDS)
if SMOKE:
    fold_days = [d[::12] for d in fold_days]
full_day = data.day_no[data.train_full]
fit_day = data.day_no[data.train_idx]
folds = []
for f, days in enumerate(fold_days):
    typ = Typical(data, data.train_full[~np.isin(full_day, days)])        # no fold-f days at all
    models = fit_base(data.train_idx[~np.isin(fit_day, days)], rounds, typ)
    O = make_origins(data, days, ORIGIN_HOURS, typical=typ, uid_offset=f * 10 ** 6)
    is_val = np.isin(O["day"], val_days)
    folds.append(dict(models=models, O=O, O_val=subset(O, is_val)))
    log("fold %d: %d held-out days (%d of them validation days), %d origins (%s)"
        % (f + 1, len(days), np.isin(days, val_days).sum(), len(O["hall"]), elapsed()))


def run(step_factory, which="O"):
    recs = []
    for f, fd in enumerate(folds):
        if len(fd[which]["hall"]) == 0:
            continue
        r = recurse(data, fd[which], step_factory(fd["models"]))
        r["fold"] = np.full(len(r["horizon"]), f, dtype=np.int8)
        recs.append(r)
    return {n: np.concatenate([r[n] for r in recs]) for n in recs[0]}


def curve(recs, kind, pred):
    """MAE / bias by horizon on validation-day rows."""
    v = np.isin(recs["origin_day"], val_days)
    err = np.round(np.clip(pred[v], 0, None)) - recs["%s_actual" % kind][v]
    df = pd.DataFrame({"horizon": recs["horizon"][v], "err": err})
    return df.assign(abs=df["err"].abs()).groupby("horizon").agg(mae=("abs", "mean"), bias=("err", "mean"), n=("err", "size"))


def fit_meta(recs):
    """Meta per kind on rows from non-validation days; rounds by early stopping on 15% of
    those days. Returns (that early-stopped booster, final booster refit on all rows, rounds)."""
    train_rows = ~np.isin(recs["origin_day"], val_days)
    idx = np.nonzero(train_rows)[0]
    days = recs["origin_day"][idx]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(idx, groups=days))
    fit_i, es_i = idx[a], idx[b]
    val_fit, final, r_out = {}, {}, {}
    for k in KINDS:
        X, y, g = meta_X(recs, k), recs["%s_actual" % k], recs["%s_gen" % k]
        m = meta_model(MAX_ROUNDS, True).fit(X[fit_i], y[fit_i], base_margin=g[fit_i],
                                             eval_set=[(X[es_i], y[es_i])], base_margin_eval_set=[g[es_i]],
                                             verbose=False)
        r = m.best_iteration + 1
        r_out[k] = r
        val_fit[k] = m.get_booster()[0:r]          # fitted without validation-day rows
        final[k] = meta_model(r).fit(X, y, base_margin=g).get_booster()
    return val_fit, final, r_out


# ---- 3. iterations ------------------------------------------------------------------------
def overall_mae(c):
    return float(np.average(c["mae"], weights=c["n"]))


curves = []                      # (method, kind, horizon, mae, bias, n)
all_recs, metas_val, metas_final, meta_rounds, val_recs, scores = [], [], [], [], [], []
recs = run(general_step)          # iteration-1 rows: the general model feeding back its own predictions
for k in KINDS:                   # ... which is also the general-recursive baseline, plus the others
    for name, p in (("General recursive", recs["%s_feed" % k]), ("Typical day", recs["%s_typ" % k]),
                    ("Flat (last value)", recs["%s_origin_count" % k])):
        curves.append(curve(recs, k, p).assign(method=name, kind=k))
it = 0
while True:
    it += 1
    all_recs.append(recs)
    agg = {n: np.concatenate([r[n] for r in all_recs]) for n in recs}
    log("iteration %d: %d new meta rows (%d total); fitting meta-models (%s)"
        % (it, len(recs["horizon"]), len(agg["horizon"]), elapsed()))
    v, fnl, r = fit_meta(agg)
    del agg
    metas_val.append(v)
    metas_final.append(fnl)
    meta_rounds.append(r)

    # honest validation of this iteration: rest-of-day forecasts on the validation days
    vr = run(lambda models: stacked_step(models, metas_val[-1]), which="O_val")
    val_recs.append(vr)
    score = {}
    for k in KINDS:
        c = curve(vr, k, vr["%s_feed" % k])
        curves.append(c.assign(method="Stacked, iteration %d" % it, kind=k))
        score[k] = overall_mae(c)
    scores.append(score)
    gains = {k: (scores[-2][k] - score[k]) / scores[-2][k] for k in KINDS} if it > 1 else None
    log("    meta rounds %s; validation MAE %s%s (%s)"
        % (r, ", ".join("%s %.4f" % kv for kv in score.items()),
           "" if gains is None else "; gain vs previous " + ", ".join("%s %+.1f%%" % (k, 100 * g) for k, g in gains.items()),
           elapsed()))
    if gains is not None and all(g < MIN_GAIN for g in gains.values()):
        log("stopping: no machine type improved by >= %.1f%% over iteration %d" % (100 * MIN_GAIN, it - 1))
        break
    if it == MAX_ITER:
        log("stopping: reached the maximum of %d iterations" % MAX_ITER)
        break
    # next iteration's rows: forecasts feeding back this iteration's own outputs
    recs = run(lambda models: stacked_step(models, metas_val[-1]))
N_ITER = it
cur = pd.concat([c.reset_index() for c in curves], ignore_index=True)
cur.to_csv(os.path.join(OUT_DIR, "validation_by_horizon.csv"), index=False)

# ---- 4. report and pick the iteration -----------------------------------------------------
STACKED = ["Stacked, iteration %d" % i for i in range(1, N_ITER + 1)]
METHODS = ["General recursive"] + STACKED + ["Flat (last value)", "Typical day"]
best_iter = {}
log("\nhonest validation: true rest-of-day forecasts on %d validation days (never meta training rows)"
    % len(val_days))
for k in KINDS:
    c = cur[cur["kind"] == k]
    log("---- %s: MAE by horizon (bias in brackets) ----" % k)
    log("    %-24s" % "" + "".join("%15s" % ("%dm" % h if h < 60 else "%gh" % (h / 60)) for h in REPORT_H) + "%9s" % "all")
    overall = {}
    for m in METHODS:
        x = c[c["method"] == m].set_index("horizon")
        overall[m] = np.average(x["mae"], weights=x["n"])
        cells = ["%7.3f (%+.2f)" % (x.loc[h, "mae"], x.loc[h, "bias"]) if h in x.index else "-" for h in REPORT_H]
        log("    %-24s" % m + "".join("%15s" % s for s in cells) + "%9.3f" % overall[m])
    best_iter[k] = int(min(STACKED, key=overall.get).split()[-1])
    log("    chosen for %s: iteration %d" % (k, best_iter[k]))

# ---- 5. final base models; save -------------------------------------------------------------
final = fit_base(data.train_idx, rounds, data.typical)
mdir = os.path.join(OUT_DIR, "models")
for name in os.listdir(mdir):                      # drop models of earlier runs
    os.remove(os.path.join(mdir, name))
for k in KINDS:
    final[k]["general"].save_model(os.path.join(mdir, "%s_general.json" % k))
    final[k]["busy"].save_model(os.path.join(mdir, "%s_busy.json" % k))
    for i, m in enumerate(metas_final, 1):
        m[k].save_model(os.path.join(mdir, "%s_meta_iter%d.json" % (k, i)))
with open(os.path.join(mdir, "stack_config.json"), "w", encoding="utf-8") as f:
    json.dump({"base_features": NEW_FEATURES, "meta_features": META, "meta_base_margin": "gen",
               "n_iter": N_ITER, "best_iter": best_iter, "base_rounds": rounds,
               "meta_rounds": meta_rounds, "base_params": TUNED, "meta_params": META_PARAMS}, f, indent=2)
log("\nfinal base models fitted on all training days; models saved to %s (%s)" % (mdir, elapsed()))


# ---- 6. charts ----------------------------------------------------------------------------
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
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


# 1. honest validation MAE and bias by horizon, per iteration (max 5 series: palette size)
shown = ["General recursive"] + STACKED[-3:] + ["Typical day"]
style = {m: (PALETTE[i], ["-", (0, (1, 1.5)), (0, (4, 2)), (0, (6, 2, 1, 2)), (0, (2, 2))][i])
         for i, m in enumerate(shown)}
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
for row, k in enumerate(KINDS):
    c = cur[(cur["kind"] == k) & (cur["horizon"] <= 720)]
    for col, (metric, label) in enumerate((("mae", "MAE (machines, lower is better)"),
                                           ("bias", "bias (machines, + = too optimistic)"))):
        ax = axes[row, col]
        for m in shown:
            x = c[c["method"] == m]
            ax.plot(x["horizon"] / 60, x[metric], color=style[m][0], linestyle=style[m][1], linewidth=2, label=m)
        if metric == "bias":
            ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_title("%s · %s" % (k.capitalize(), label), loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
for ax in axes[1]:
    ax.set_xlabel("hours after the forecast origin")
    ax.set_xticks(range(0, 13, 2))
fig.suptitle("Honest validation: rest-of-day forecasts feeding back their own predictions (validation days)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 1))
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=9)
save(fig, "validation_by_iteration.png")

# 2. what the chosen meta-models rely on (gain)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, k in zip(axes, KINDS):
    gain = metas_final[best_iter[k] - 1][k].get_score(importance_type="gain")
    s = pd.Series({META[int(f[1:])] if f.startswith("f") and f[1:].isdigit() else f: v for f, v in gain.items()})
    s = (s / s.sum()).reindex(META).fillna(0).sort_values()
    bars = ax.barh(s.index, s.values, color=PALETTE[0], height=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=3, color=INK_2, fontsize=8)
    ax.set_title("%s · meta-model, iteration %d" % (k.capitalize(), best_iter[k]), loc="left", fontsize=10)
    ax.set_xlabel("share of total gain")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
fig.suptitle("What the meta-model uses to correct the general model", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "meta_importance.png")

# 3. one validation-day forecast: the busiest afternoon start
r1 = all_recs[0]
ex_iter = best_iter["washers"]
rl = val_recs[ex_iter - 1]
cand = np.unique(rl["uid"][(rl["horizon"] == 10)])
start_hour = {}
for u, hr, hz in zip(rl["uid"], rl["hour"], rl["horizon"]):
    if hz == 10:
        start_hour[u] = hr
cand = [u for u in cand if 12 <= start_hour[u] <= 15]
if cand:
    spread = pd.Series(rl["washers_actual"]).groupby(rl["uid"]).std().reindex(cand)
    u = spread.idxmax()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, k in zip(axes, KINDS):
        a = rl["uid"] == u
        g = r1["uid"] == u
        hz = rl["horizon"][a] / 60
        ax.plot(hz, rl["%s_actual" % k][a], color=INK, linewidth=2, label="Actual")
        ax.plot(r1["horizon"][g] / 60, r1["%s_feed" % k][g], color=PALETTE[0], linewidth=1.8, label="General recursive")
        ax.plot(hz, rl["%s_typ" % k][a], color=PALETTE[3], linestyle=(0, (2, 2)), linewidth=1.6, label="Typical day")
        ax.plot(hz, rl["%s_feed" % k][a], color=PALETTE[4], linestyle=(0, (6, 2, 1, 2)), linewidth=2,
                label="Stacked, iteration %d (chosen)" % ex_iter)
        ax.set_title("%s available (capacity %d)" % (k.capitalize(), rl["%s_cap" % k][a][0]), loc="left", fontsize=10)
        ax.set_ylabel("machines free")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[1].set_xlabel("hours after the forecast origin")
    hall_name = data.cap.loc[int(rl["hall"][rl["uid"] == u][0]), "hall_name"]
    day = np.datetime64(int(rl["origin_day"][rl["uid"] == u][0]), "D")
    fig.suptitle("Rest-of-day forecast from %s %02d:00, %s (validation day)" % (day, start_hour[u], hall_name),
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9)
    save(fig, "example_forecast.png")

log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
