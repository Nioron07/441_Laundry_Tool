"""Final evaluation of the temporal CNN on the held-out test days.

Test setup (same as Matt's meta_eval.py / recursive_eval.py): from every hour 00:00-22:00 of every
test day, for every hall with the history Matt's trees need, the model forecasts the rest of the
day in 10-minute steps to 23:50. Forecasts are rounded to whole machines and clipped to capacity.

Model: the temporal CNN (models/temporal_cnn/model.py) trained by refit.py on all 364 training days
(fit and validation days), once per seed: the runs final_seed<seed> in runs/temporal_cnn/. Its
settings and number of epochs were chosen on validation days by select_config.py. Nothing from the
test days was used to choose them. Per forecast it is given the hall's washers and dryers (fraction
free) at the origin and the 80 minutes before it, the hall, and the calendar of each forecast step.

Every seed is scored; the report gives the mean and the spread over the seeds. The detailed tables
and charts are for the seed whose test MAE is the median.

Reports (log + CSVs in OUT_DIR, same tables as meta_eval.py):
  * seeds.csv: test MAE of every seed, with the mean and spread
  * every method by horizon (mae_by_horizon.csv): the CNN, Chronos-2 zero-shot (read from its own
    test_eval output, not scored again), Matt's stacked trees, flat, typical day
  * overall and by horizon band: MAE, RMSE, bias, exactly right %, within 1 machine %
  * busy rows (actual <= 20% free) by horizon band
  * per hall: MAE in machines and as % of capacity, next to Matt's stacked trees
  * by forecast start hour x horizon band (MAE)
Charts: mae_by_horizon.png, bias_by_horizon.png, by_hall.png, by_hall_vs_matt.png,
start_hour_heatmap.png, example_forecast.png.
Run with --smoke for a fast check on a few test days (results meaningless).
"""
import re
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from josephs_stuff import cnn
from josephs_stuff import data as D
from josephs_stuff import report as R
from josephs_stuff.baselines import hold_last, typical_day
from josephs_stuff.protocol import score
from model import TemporalCNN

warnings.filterwarnings("ignore")
SMOKE = "--smoke" in sys.argv
CHRONOS, ZERO, MATT = "Temporal CNN", "Chronos-2 zero-shot", "Matt's stacked trees"
ZERO_DIR = D.PROJECT / "models" / "chronos2_zero_shot" / "test_eval output"
MATT_DIR = D.PROJECT.parent / "matts_stuff" / "models"

rep = R.Report(__file__, SMOKE)
log = rep.log
data = D.load()
tensors = cnn.Tensors(data)
days = data.days("test")[::15] if SMOKE else data.days("test")
check = cnn.Validator(data, tensors, days)             # the same scoring, pointed at the test days
O = check.origins
log("%d test days -> %d forecasts (%d start points dropped: without the history Matt's trees need); up to %d steps of 10 minutes"
    % (len(days), len(O), O.n_dropped, int(O.n_steps.max())))

# ---- the refitted models, one per seed --------------------------------------------------------------
finals = [r for r in cnn.finished_runs(SMOKE) if re.fullmatch(r"final_seed\d+", r["name"]) and r["settings"]["train_sets"] == ["fit", "validation"]]
assert finals, "no refitted models found; run refit.py first"
st = finals[0]["settings"]
log("model: temporal CNN trained on all training days for %d epochs: learning rate %.3g, %d channels, kernel %d, dropout %.2f, batch %d, hall embedding %d; %d seeds"
    % (st["epochs"], st["learning_rate"], st["channels"], st["kernel_size"], st["dropout"], st["batch_size"], st["hall_embedding"], len(finals)))
preds = {r["name"]: check.machines(cnn.load(TemporalCNN, r["dir"], tensors)) for r in finals}
seeds = pd.DataFrame([{"run": n, "seed": r["settings"]["seed"], **score(data, O, preds[n]).overall()} for n, r in zip(preds, finals)]).set_index("run")
seeds["mean"] = seeds[list(D.KINDS)].mean(axis=1)
rep.csv(pd.concat([seeds, seeds.drop(columns="seed").agg(["mean", "std", "min", "max"])]), "seeds.csv")
log("\n---- test MAE (machines) of every seed ----")
log(R.fmt_table(seeds))
log("    over the %d seeds: " % len(seeds) + "; ".join("%s %.3f (sd %.3f, %.3f to %.3f)" % (k, seeds[k].mean(), seeds[k].std(), seeds[k].min(), seeds[k].max()) for k in D.KINDS))
median = seeds["mean"].sort_values().index[(len(seeds) - 1) // 2]
log("    shown in detail below: %s, the seed with the median test MAE" % median)
pred = preds[median]
S = {CHRONOS: score(data, O, pred), R.FLAT: score(data, O, hold_last(data, O)),
     R.TYPICAL: score(data, O, typical_day(data, O, ("fit", "validation")))}
E = {m: R.error_rows(data, O, s) for m, s in S.items()}
log("%d scored (forecast, horizon) points per machine type" % S[CHRONOS].n_points("washers"))

# ---- every method by horizon ----------------------------------------------------------------
curves = [R.method_curve(E[CHRONOS], CHRONOS)]
METHODS = [CHRONOS]
if not SMOKE:                                   # zero-shot's and Matt's numbers are for all 91 test days
    z = pd.read_csv(ZERO_DIR / "mae_by_horizon.csv")
    curves.append(z[z["method"] == ZERO])
    m = pd.read_csv(MATT_DIR / "recursive_eval output" / "mae_by_horizon.csv")
    curves.append(m[m["method"].str.startswith("Stacked, chosen")].assign(method=MATT))
    METHODS += [ZERO, MATT]
curves += [R.method_curve(E[R.FLAT], R.FLAT), R.method_curve(E[R.TYPICAL], R.TYPICAL)]
METHODS += [R.FLAT, R.TYPICAL]
res = pd.concat(curves, ignore_index=True)
rep.csv(res, "mae_by_horizon.csv", index=False)
if not SMOKE:
    log("%s: from %s" % (ZERO, "models/chronos2_zero_shot/test_eval output/mae_by_horizon.csv (scored on Dec 11, not scored again)"))
    log("%s: from %s" % (MATT, "matts_stuff/models/recursive_eval output/mae_by_horizon.csv (his chosen iteration)"))
R.log_methods(rep, res, METHODS)

# ---- the CNN in detail (Matt's meta_eval tables) --------------------------------------------
T_ = R.tables(data, E[CHRONOS])
for name, df in T_.items():
    rep.csv(df, "%s.csv" % name)
log("\n======== %s in detail ========" % CHRONOS)
R.log_tables(rep, T_)

# ---- next to Matt's stacked trees -------------------------------------------------------------
if not SMOKE:
    mo = pd.read_csv(MATT_DIR / "meta_eval output" / "overall.csv", index_col=0)
    mb = pd.read_csv(MATT_DIR / "meta_eval output" / "by_band.csv", index_col=[0, 1])
    mh = pd.read_csv(MATT_DIR / "meta_eval output" / "by_hall.csv", index_col=0).set_index(["kind", "hall"])
    assert (mo["n"].astype(int) == T_["overall"]["n"].reindex(mo.index)).all(), "scored points differ from Matt's"
    band = T_["by_band"][["n", "mae", "bias"]].join(mb[["mae", "bias"]].add_prefix("matt_"))
    band.insert(0, "method", CHRONOS)
    rep.csv(band, "vs_matt_by_band.csv")
    h = T_["by_hall"].set_index(["kind", "hall"])
    assert (mh["n"].astype(int) == h["n"].reindex(mh.index)).all(), "scored points per hall differ from Matt's"
    vs = h[["name", "cap", "n", "mae", "bias"]].join(mh[["mae", "bias"]].add_prefix("matt_"))
    vs["mae_minus_matt"] = vs["mae"] - vs["matt_mae"]
    rep.csv(vs, "vs_matt_by_hall.csv")
    log("\n======== next to %s (matts_stuff/models/meta_eval output) ========" % MATT)
    log("the scored points are the same as Matt's, overall and in every hall")
    log("\n---- overall ----")
    zo = pd.read_csv(ZERO_DIR / "overall.csv", index_col=0)
    both = pd.concat({CHRONOS: T_["overall"], ZERO: zo.reindex(T_["overall"].index), MATT: mo.reindex(T_["overall"].index)},
                     names=["method"]).swaplevel().sort_index(level=0, sort_remaining=False)
    log(R.fmt_table(both.reindex(D.KINDS, level=0)))
    for k in D.KINDS:
        log("\n---- %s by horizon band: MAE and bias, the temporal CNN then Matt's ----\n" % k + R.fmt_table(band.loc[k].drop(columns="method")))
        x = vs.loc[k].sort_values("mae_minus_matt").set_index("name")
        log("  by hall (mae_minus_matt < 0: the temporal CNN is better):\n" + R.fmt_table(x))
        log("    the temporal CNN has the lower MAE in %d of %d halls" % ((x["mae_minus_matt"] < 0).sum(), len(x)))

# ---- charts ---------------------------------------------------------------------------------
log("")
shown = {CHRONOS: (R.BLUE, "-")}
if not SMOKE:
    shown[ZERO] = (R.ORANGE, (0, (1, 1.5)))
    shown[MATT] = R.MATT_STYLE
shown.update(R.BASELINE_STYLE)
R.chart_methods(rep, res, shown, "held-out test days")
R.chart_by_hall(rep, T_["by_hall"], "Temporal CNN error by hall (held-out test days)")
R.chart_heatmap(rep, T_["start_hour_x_band"], "Temporal CNN: MAE by forecast start time and horizon (held-out test days)")
R.chart_example(rep, data, O, {CHRONOS: (pred, R.BLUE, "-"),
                               R.FLAT: (hold_last(data, O), *R.BASELINE_STYLE[R.FLAT]),
                               R.TYPICAL: (typical_day(data, O, ("fit", "validation")), *R.BASELINE_STYLE[R.TYPICAL])}, "test day")

if not SMOKE:        # MAE per hall, the temporal CNN next to Matt's stacked trees
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * 17 + 1.6), sharey=True)
    order = vs.groupby("name")["matt_mae"].mean().sort_values().index
    y = np.arange(len(order))
    for ax, k in zip(axes, D.KINDS):
        x = vs.loc[k].set_index("name").reindex(order)
        for i, (col, label, color) in enumerate((("mae", CHRONOS, R.BLUE), ("matt_mae", MATT, R.PINK))):
            bars = ax.barh(y + (0.5 - i) * 0.38, x[col], 0.38, color=color, label=label, edgecolor=R.SURFACE, linewidth=1.5)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=7.5, color=R.INK_2)
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.set_xlabel("MAE (machines, lower is better), all horizons")
        ax.set_title(k.capitalize(), loc="left", fontsize=11)
        ax.grid(axis="x", color=R.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Temporal CNN next to Matt's stacked trees, by hall (held-out test days)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=2, fontsize=9)
    rep.save(fig, "by_hall_vs_matt.png")

rep.close()
