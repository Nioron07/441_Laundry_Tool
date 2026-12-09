"""Final evaluation of the stacked meta-model (stack_gb.py, chosen iteration per machine type).

Test setup (same as recursive_eval.py): from every hour 00:00-22:00 of every held-out test
day, for every hall with 90 minutes of real history, the model forecasts the rest of the day
in 10-minute steps, feeding back its own predictions (rounded to whole machines). Nothing
from the test days was used to train or choose anything.

Reports (log + CSVs in OUT_DIR):
  * overall and by horizon band: MAE, RMSE, bias, exactly right %, within 1 machine %
  * busy rows (actual <= 20% free) by horizon band
  * per hall: MAE in machines and as % of capacity
  * by forecast start hour x horizon band (MAE)
Charts: horizon.png (MAE + bias by horizon), by_hall.png, start_hour_heatmap.png.
Run with --smoke for a fast check on a few test days.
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
from matplotlib.colors import LinearSegmentedColormap

from recursion import make_origins, recurse
from stack_features import KINDS, NEW_FEATURES, Data, matrix, predict

warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix")
warnings.filterwarnings("ignore", message=r".*mismatched devices")

SMOKE = "--smoke" in sys.argv
BUSY = 0.2
BANDS = [(10, 60, "0-1 h"), (70, 180, "1-3 h"), (190, 360, "3-6 h"), (370, 720, "6-12 h"),
         (730, 1440, "12-24 h")]
MDIR = os.path.join("stack_gb output", "models")
OUT_DIR = "meta_eval smoke output" if SMOKE else "meta_eval output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "meta_eval.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


# ---- models -----------------------------------------------------------------------------
with open(os.path.join(MDIR, "stack_config.json"), encoding="utf-8") as f:
    CONFIG = json.load(f)
META, BEST = CONFIG["meta_features"], CONFIG["best_iter"]


def load(name):
    path = os.path.join(MDIR, name)
    if not os.path.exists(path):
        sys.exit("missing %s: run stack_gb.py first" % path)
    b = xgb.Booster()
    b.load_model(path)
    b.set_param({"device": "cuda"})
    return b


M = {k: {"general": load("%s_general.json" % k), "busy": load("%s_busy.json" % k),
         "meta": load("%s_meta_iter%d.json" % (k, BEST[k]))} for k in KINDS}


def stacked(feats, ctx):
    X = matrix(feats, NEW_FEATURES)
    src, out = dict(ctx), {}
    for k in KINDS:
        cap = ctx["%s_cap" % k]
        src["%s_gen" % k] = np.clip(predict(M[k]["general"], X, NEW_FEATURES), 0, 1) * cap
        src["%s_busy" % k] = np.clip(predict(M[k]["busy"], X, NEW_FEATURES), 0, 1) * cap
        src["%s_typ" % k] = feats["%s_typical" % k] * cap
    for k in KINDS:
        Xm = matrix({n: src["%s_%s" % (k, n)] if "%s_%s" % (k, n) in src else src[n] for n in META}, META)
        out[k] = predict(M[k]["meta"], Xm, META, base_margin=src["%s_gen" % k])
    return out, {}


# ---- run ----------------------------------------------------------------------------------
log("==== started %s%s ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ", SMOKE TEST" if SMOKE else ""))
log("models: %s, meta iteration %s" % (MDIR, ", ".join("%s %d" % kv for kv in BEST.items())))
data = Data()
days = data.test_days[::15] if SMOKE else data.test_days
O = make_origins(data, days)
log("%d test days -> %d forecasts (%d start points dropped: under 90 minutes of real history)"
    % (len(days), len(O["hall"]), O["n_dropped"]))
t0 = time.perf_counter()
r = recurse(data, O, stacked)
log("forecasts done in %.0fs: %d scored (forecast, horizon) points" % (time.perf_counter() - t0, len(r["horizon"])))

start_hour = (O["origin"] // 60 % 24)[r["origin_id"]]
frames = []
for k in KINDS:
    a, p, cap = r["%s_actual" % k], r["%s_feed" % k], r["%s_cap" % k]
    frames.append(pd.DataFrame({"kind": k, "horizon": r["horizon"].astype(int), "hall": r["hall"].astype(int),
                                "start_hour": start_hour, "cap": cap, "actual": a, "pred": p,
                                "err": p - a, "busy": a <= BUSY * cap}))
E = pd.concat(frames, ignore_index=True)
E["band"] = None
for lo, hi, name in BANDS:
    E.loc[(E["horizon"] >= lo) & (E["horizon"] <= hi), "band"] = name
BAND_NAMES = [b[2] for b in BANDS]


def summary(g):
    e = g["err"]
    return pd.Series({"n": len(e), "mae": e.abs().mean(), "rmse": np.sqrt((e ** 2).mean()), "bias": e.mean(),
                      "exact": (e == 0).mean(), "within1": (e.abs() <= 1).mean()})


overall = E.groupby("kind", sort=False).apply(summary)
by_band = E.groupby(["kind", "band"], sort=False).apply(summary).reindex(BAND_NAMES, level=1)
busy_band = E[E["busy"]].groupby(["kind", "band"], sort=False).apply(summary).reindex(BAND_NAMES, level=1)
by_h = E.groupby(["kind", "horizon"], sort=False).apply(summary).reset_index()
hall = E.groupby(["kind", "hall"]).apply(summary).reset_index()
hall["cap"] = [data.cap.loc[h, k] for k, h in zip(hall["kind"], hall["hall"])]
hall["name"] = data.cap.loc[hall["hall"], "hall_name"].to_numpy()
hall["mae_pct_cap"] = 100 * hall["mae"] / hall["cap"]
heat = E.groupby(["kind", "start_hour", "band"])["err"].apply(lambda e: e.abs().mean()).unstack("band")[BAND_NAMES]

for name, df in (("overall", overall), ("by_band", by_band), ("busy_by_band", busy_band), ("by_horizon", by_h),
                 ("by_hall", hall), ("start_hour_x_band", heat)):
    df.to_csv(os.path.join(OUT_DIR, "%s.csv" % name))


def fmt_table(df):
    if "n" in df:
        df = df.assign(n=df["n"].astype(int))
    return "\n".join("    " + line for line in df.to_string(float_format=lambda v: "%.3f" % v).splitlines())


log("\nbias = mean(predicted - actual) in machines (+ = too optimistic); exact / within1 = share of points")
log("\n---- overall (all horizons) ----\n" + fmt_table(overall))
for k in KINDS:
    log("\n---- %s by horizon band ----\n" % k + fmt_table(by_band.loc[k]))
    log("  busy rows only (actual <= %d%% free):\n" % (100 * BUSY) + fmt_table(busy_band.loc[k]))
    h = hall[hall["kind"] == k].sort_values("mae")[["name", "cap", "n", "mae", "mae_pct_cap", "bias", "within1"]]
    log("  by hall:\n" + fmt_table(h.set_index("name")))

# ---- charts ---------------------------------------------------------------------------------
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLORS = {"washers": "#2a78d6", "dryers": "#eb6834"}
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


log("")
# 1. MAE and bias by horizon
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (metric, label) in zip(axes, (("mae", "MAE (machines, lower is better)"),
                                      ("bias", "bias (machines, + = too optimistic)"))):
    for k in KINDS:
        x = by_h[by_h["kind"] == k]
        x = x[x["n"] >= 0.1 * x["n"].max()]          # long horizons only come from early starts: skip thin ones
        ax.plot(x["horizon"] / 60, x[metric], color=COLORS[k], linewidth=2, label=k.capitalize())
        last = x.iloc[-1]
        ax.annotate("%.2f" % last[metric], (last["horizon"] / 60, last[metric]), textcoords="offset points",
                    xytext=(4, 0), va="center", fontsize=8, color=INK_2)
    if metric == "bias":
        ax.axhline(0, color=AXIS, linewidth=1)
    else:
        ax.set_ylim(bottom=0)
    ax.set_title(label, loc="left", fontsize=10)
    ax.set_xlabel("hours after the forecast start")
    ax.set_xticks(range(0, 25, 4))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].legend(loc="upper left", fontsize=9)
fig.suptitle("Stacked meta-model: rest-of-day forecasts on held-out test days, by horizon",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "horizon.png")

# 2. MAE by hall (as % of capacity, so big and small halls compare)
order = hall.groupby("name")["mae_pct_cap"].mean().sort_values().index
fig, ax = plt.subplots(figsize=(10, 0.45 * len(order) + 1.5))
y = np.arange(len(order))
for i, k in enumerate(KINDS):
    h = hall[hall["kind"] == k].set_index("name").reindex(order)
    bars = ax.barh(y + (i - 0.5) * 0.38, h["mae_pct_cap"], 0.38, color=COLORS[k], label=k.capitalize(),
                   edgecolor=SURFACE, linewidth=1.5)
    ax.bar_label(bars, labels=["%.1f%% (%.2f)" % (p, m) if np.isfinite(p) else "" for p, m in zip(h["mae_pct_cap"], h["mae"])],
                 padding=3, fontsize=7.5, color=INK_2)
caps = hall.pivot(index="name", columns="kind", values="cap").reindex(order)
ax.set_yticks(y)
ax.set_yticklabels(["%s (W %d / D %d)" % (n, caps.loc[n, "washers"], caps.loc[n, "dryers"]) for n in order])
ax.set_xlabel("MAE as % of the hall's machines (MAE in machines in brackets), all horizons")
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("Stacked meta-model error by hall (held-out test days)", loc="left", fontsize=12)
fig.tight_layout()
save(fig, "by_hall.png")

# 3. MAE by forecast start hour x horizon band (sequential: one hue, light -> dark)
cmap = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#2a78d6", "#0d2f5c"])
fig, axes = plt.subplots(1, 2, figsize=(12, 8))
vmax = np.nanmax(heat.to_numpy())
for ax, k in zip(axes, KINDS):
    hm = heat.loc[k]
    im = ax.imshow(hm.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    for (i, j), v in np.ndenumerate(hm.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=7.5,
                    color=SURFACE if v > 0.55 * vmax else INK)
    ax.set_xticks(range(len(BAND_NAMES)))
    ax.set_xticklabels(BAND_NAMES)
    ax.set_yticks(range(len(hm.index)))
    ax.set_yticklabels(["%02d:00" % h for h in hm.index])
    ax.set_xlabel("forecast horizon")
    ax.set_title(k.capitalize(), loc="left", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_ylabel("forecast start time")
fig.colorbar(im, ax=axes, shrink=0.6, label="MAE (machines)")
fig.suptitle("Stacked meta-model: MAE by forecast start time and horizon (held-out test days)",
             x=0.01, ha="left", fontsize=12)
save(fig, "start_hour_heatmap.png")

log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
