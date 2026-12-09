"""Recursive rest-of-day forecast evaluation on the held-out test days.

Every method forecasts the rest of the day from each origin (every hour 00:00-22:00 of every
test day, every hall with 90 minutes of real history), stepping 10 minutes at a time and
feeding back its own predictions (rounded to whole machines). See recursion.py.

Methods
  Old recursive general      blend_gb general model (no typical-day inputs)
  Old recursive blend        blend_gb soft blend (busy classifier + busy regressor)
  General + typical inputs   stack_gb general model alone (typical / dev / trend inputs)
  Stacked, iteration 1       stack_gb base models + meta-model trained on general-fed recursion
  Stacked, iteration 2       ... meta-model also trained on its own fed-back recursion
  Flat (last value)          the real value at the origin, held all day
  Typical day                median count for that hall, weekday and hour on training days
Long horizons only come from early origins (12 hours ahead needs an origin before noon).
Run with --smoke for a fast check on a few days (results meaningless).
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
import xgboost as xgb

from recursion import STEP, make_origins, recurse
from stack_features import KINDS, NEW_FEATURES, OLD_FEATURES, Data, matrix, predict

warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix")
warnings.filterwarnings("ignore", message=r".*mismatched devices")

SMOKE = "--smoke" in sys.argv
REPORT_H = [10, 30, 60, 120, 180, 360, 720]
OLD_DIR = os.path.join("blend_gb output", "models")
NEW_DIR = os.path.join("stack_gb smoke output" if SMOKE else "stack_gb output", "models")
OUT_DIR = "recursive_eval smoke output" if SMOKE else "recursive_eval output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "recursive_eval.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


def load(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        sys.exit("missing %s (run blend_gb.py / stack_gb.py first)" % path)
    b = xgb.Booster()
    b.load_model(path)
    b.set_param({"device": "cuda"})
    return b


OLD = {k: {n: load(OLD_DIR, "%s_%s.json" % (k, n)) for n in ("general", "busy_classifier", "busy_regressor")}
       for k in KINDS}
with open(os.path.join(NEW_DIR, "stack_config.json"), encoding="utf-8") as f:
    CONFIG = json.load(f)
META, N_ITER, BEST_ITER = CONFIG["meta_features"], CONFIG["n_iter"], CONFIG["best_iter"]
NEW = {k: {n: load(NEW_DIR, "%s_%s.json" % (k, n))
           for n in ["general", "busy"] + ["meta_iter%d" % i for i in range(1, N_ITER + 1)]}
       for k in KINDS}


def meta_X(src, kind):
    return matrix({n: src["%s_%s" % (kind, n)] if "%s_%s" % (kind, n) in src else src[n] for n in META}, META)


def old_general(feats, ctx):
    X = matrix(feats, OLD_FEATURES)
    return {k: np.clip(predict(OLD[k]["general"], X, OLD_FEATURES), 0, 1) * ctx["%s_cap" % k] for k in KINDS}, {}


def old_blend(feats, ctx):
    X = matrix(feats, OLD_FEATURES)
    out = {}
    for k in KINDS:
        g = predict(OLD[k]["general"], X, OLD_FEATURES)
        p = predict(OLD[k]["busy_classifier"], X, OLD_FEATURES)
        r = predict(OLD[k]["busy_regressor"], X, OLD_FEATURES)
        out[k] = np.clip(p * r + (1 - p) * g, 0, 1) * ctx["%s_cap" % k]
    return out, {}


def new_base(feats, ctx):
    X = matrix(feats, NEW_FEATURES)
    extra = {}
    for k in KINDS:
        cap = ctx["%s_cap" % k]
        extra["%s_gen" % k] = np.clip(predict(NEW[k]["general"], X, NEW_FEATURES), 0, 1) * cap
        extra["%s_busy" % k] = np.clip(predict(NEW[k]["busy"], X, NEW_FEATURES), 0, 1) * cap
        extra["%s_typ" % k] = feats["%s_typical" % k] * cap
    return extra


def new_general(feats, ctx):
    extra = new_base(feats, ctx)
    return {k: extra["%s_gen" % k].copy() for k in KINDS}, {}


def stacked(iters):
    """iters: {kind: meta iteration}; the meta-model starts from the general prediction."""
    def step(feats, ctx):
        extra = new_base(feats, ctx)
        src = {**ctx, **extra}
        return {k: predict(NEW[k]["meta_iter%d" % iters[k]], meta_X(src, k), META,
                           base_margin=extra["%s_gen" % k]) for k in KINDS}, {}
    return step


log("==== started %s%s ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ", SMOKE TEST" if SMOKE else ""))
data = Data(smoke=False)
days = data.test_days[::15] if SMOKE else data.test_days
O = make_origins(data, days)
log("%d test days -> %d forecasts with 90 minutes of real history (%d dropped); up to %d steps of %d minutes"
    % (len(days), len(O["hall"]), O["n_dropped"], int(O["n_steps"].max()), STEP))

# typical-day baseline: median count per (hall, weekday, hour) on training days
tr = data.train_idx
med = {k: pd.Series(data.counts[k][tr]).groupby(
    [data.hall[tr], data.df["day_of_week"].to_numpy()[tr], data.df["hour"].to_numpy()[tr]]).median()
       for k in KINDS}

RECURSIVE = {"Old recursive general": old_general, "Old recursive blend": old_blend,
             "General + typical inputs": new_general}
for i in range(1, N_ITER + 1):
    RECURSIVE["Stacked, iteration %d" % i] = stacked({k: i for k in KINDS})
CHOSEN = "Stacked, chosen (%s)" % ", ".join("%s it. %d" % (k, BEST_ITER[k]) for k in KINDS)
RECURSIVE[CHOSEN] = stacked(BEST_ITER)
errs, base = [], None
for name, fn in RECURSIVE.items():
    t0 = time.perf_counter()
    r = recurse(data, O, fn)
    base = base if base is not None else r
    for k in KINDS:
        errs.append(pd.DataFrame({"method": name, "kind": k, "horizon": r["horizon"],
                                  "err": r["%s_feed" % k] - r["%s_actual" % k]}))
    log("    %-40s %.0fs" % (name, time.perf_counter() - t0))
for k in KINDS:
    a = base["%s_actual" % k]
    errs.append(pd.DataFrame({"method": "Flat (last value)", "kind": k, "horizon": base["horizon"],
                              "err": base["%s_origin_count" % k] - a}))
    cell = pd.MultiIndex.from_arrays([base["hall"].astype(np.int64), base["day_of_week"].astype(np.int64),
                                      base["hour"].astype(np.int64)])
    typ = med[k].reindex(cell).to_numpy()
    hall_med = pd.Series(data.counts[k][tr]).groupby(data.hall[tr]).median()
    typ = np.where(np.isnan(typ), hall_med.reindex(base["hall"].astype(np.int64)).to_numpy(), typ)
    errs.append(pd.DataFrame({"method": "Typical day", "kind": k, "horizon": base["horizon"],
                              "err": np.round(typ) - a}))
E = pd.concat(errs, ignore_index=True)
res = (E.assign(abs=E["err"].abs()).groupby(["method", "kind", "horizon"], sort=False)
       .agg(n=("err", "size"), mae=("abs", "mean"), bias=("err", "mean")).reset_index())
res.to_csv(os.path.join(OUT_DIR, "mae_by_horizon.csv"), index=False)

METHODS = list(RECURSIVE) + ["Flat (last value)", "Typical day"]
for k in KINDS:
    r = res[res["kind"] == k]
    log("\n---- %s: MAE (machines) by horizon; bias in brackets (+ = too optimistic) ----" % k)
    log("    %-40s" % "" + "".join("%15s" % ("%d min" % h if h < 60 else "%g h" % (h / 60)) for h in REPORT_H)
        + "%10s" % "all")
    for m in METHODS:
        x = r[r["method"] == m].set_index("horizon")
        cells = ["%7.3f (%+.2f)" % (x.loc[h, "mae"], x.loc[h, "bias"]) if h in x.index else "-" for h in REPORT_H]
        overall = np.average(x["mae"], weights=x["n"])
        log("    %-40s" % m + "".join("%15s" % c for c in cells) + "%10.3f" % overall)
    typ = r[r["method"] == "Typical day"].set_index("horizon")["mae"]
    for m in list(RECURSIVE):
        a = r[r["method"] == m].set_index("horizon")["mae"]
        worse = a[a > typ.reindex(a.index)]
        log("    %-40s worse than the typical day from: %s"
            % (m, "%d min" % worse.index.min() if len(worse) else "never"))
    x = r[r["method"] == METHODS[0]].set_index("horizon")["n"]
    log("    forecasts per horizon: " + ", ".join("%s %d" % ("%dm" % h if h < 60 else "%gh" % (h / 60), x.get(h, 0))
                                                   for h in REPORT_H))

# ---- charts -----------------------------------------------------------------------------
SHOWN = {"Old recursive general": ("#2a78d6", "-"), "General + typical inputs": ("#eb6834", (0, (1, 1.5))),
         CHOSEN: ("#e87ba4", (0, (6, 2, 1, 2))), "Flat (last value)": ("#eda100", (0, (2, 2))),
         "Typical day": ("#1baf7a", (0, (4, 2)))}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2, "text.color": INK, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
log("")
for metric, label, fname in (("mae", "MAE (machines, lower is better)", "mae_by_horizon.png"),
                             ("bias", "bias (machines, + = too optimistic)", "bias_by_horizon.png")):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, k in zip(axes, KINDS):
        r = res[(res["kind"] == k) & (res["horizon"] <= 12 * 60)]
        for m, (color, dash) in SHOWN.items():
            x = r[r["method"] == m]
            ax.plot(x["horizon"] / 60, x[metric], color=color, linestyle=dash, linewidth=2, label=m)
        if metric == "bias":
            ax.axhline(0, color=AXIS, linewidth=1)
        else:
            ax.set_ylim(bottom=0)
        ax.set_title(k.capitalize(), loc="left", fontsize=11)
        ax.set_xlabel("hours after the forecast origin")
        ax.set_ylabel(label)
        ax.set_xticks(range(0, 13, 2))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Rest-of-day forecasts from the model's own predictions: %s (held-out test days)"
                 % metric.upper() if metric == "mae" else
                 "Rest-of-day forecasts from the model's own predictions: bias (held-out test days)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9)
    path = os.path.join(OUT_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("saved %s" % path)
log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
