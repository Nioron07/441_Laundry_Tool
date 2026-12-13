"""Temporal CNN: compare the search trials and the seed reruns on the validation days and choose one.

Reads every finished run in runs/temporal_cnn/: the trials of search.py and, if rerun_seeds.py has
been run, the seed reruns of the best trials. With seed reruns, the chosen configuration is the one
with the lowest validation MAE (washers and dryers averaged) on average over its seeds; without
them, it is the best trial. The number of epochs for the refit is the median of the epochs at which
the chosen configuration's runs were stopped. No test day is scored.

The chosen configuration is then shown in detail, using the run whose validation MAE is the median
of its seeds: it forecasts every validation origin (every hour 00:00-22:00 of the 55 validation
days, every hall with the history Matt's trees need, 10-minute steps to 23:50).

Reports (log + CSVs in OUT_DIR):
  * trials.csv: settings and validation results of every search trial
  * seeds.csv, seed_summary.csv: the seed reruns and their mean and spread per configuration
  * chosen.json: the chosen configuration and its number of epochs, read by refit.py
  * training_history.csv: every epoch of every run
  * every method by horizon (mae_by_horizon.csv): the CNN, Chronos-2 zero-shot, flat, typical day
  * for the chosen run, Matt's meta_eval tables: overall, by horizon band, busy rows, per hall,
    start hour x horizon band
Charts: search.png, training_curves.png, seeds.png, mae_by_horizon.png, bias_by_horizon.png,
by_hall.png, start_hour_heatmap.png, example_forecast.png.
Run with --smoke to read the smoke runs instead, on a few validation days (results meaningless).
"""
import json
import re
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from josephs_stuff import chronos_io as C
from josephs_stuff import cnn
from josephs_stuff import data as D
from josephs_stuff import report as R
from josephs_stuff.baselines import hold_last, typical_day
from josephs_stuff.protocol import score
from model import TemporalCNN

warnings.filterwarnings("ignore")
SMOKE = "--smoke" in sys.argv
CNN, ZERO = "Temporal CNN", "Chronos-2 zero-shot"
ZERO_CONTEXT = 8192
SETTINGS = ["learning_rate", "channels", "kernel_size", "dropout", "batch_size", "hall_embedding"]
SERIES = [(R.BLUE, "-", "o"), (R.ORANGE, (0, (5, 2)), "s"), (R.GREEN, (0, (1, 1.5)), "^")]

rep = R.Report(__file__, SMOKE)
log = rep.log
data = D.load()
tensors = cnn.Tensors(data)
check = cnn.Validator(data, tensors, data.days("validation")[::10] if SMOKE else None)
O = check.origins
log("model: temporal CNN (models/temporal_cnn/model.py), trained on the fit days; runs read from %s" % cnn.RUNS.relative_to(D.PROJECT))
log("%d forecasts on the validation days (%d start points dropped: without the history Matt's trees need); up to %d steps of 10 minutes"
    % (len(O), O.n_dropped, int(O.n_steps.max())))

# ---- the runs -----------------------------------------------------------------------------------
runs = [r for r in cnn.finished_runs(SMOKE) if r["settings"]["train_sets"] == ["fit"]]
row = lambda r: {"run": r["name"], **{k: r["settings"][k] for k in SETTINGS}, "seed": r["settings"]["seed"], "kept_epoch": r["result"]["kept_epoch"],
                 "epochs_run": r["result"]["epochs_run"], "minutes": r["result"]["minutes"], "val_loss": r["result"]["val_loss"],
                 "washers": r["result"]["val_washers"], "dryers": r["result"]["val_dryers"], "mean": r["result"]["val_mean"]}
trials = [r for r in runs if re.fullmatch(r"trial_\d+", r["name"])]
reruns = [r for r in runs if re.fullmatch(r"trial_\d+_seed\d+", r["name"])]
if not trials:
    log("no finished search trials found; run search.py first")
    rep.close()
    sys.exit()
by_name = {r["name"]: r for r in runs}
T = pd.DataFrame([row(r) for r in trials]).set_index("run").sort_values("mean")
rep.csv(T, "trials.csv")
log("\n---- the %d search trials, best first: settings, epochs, and validation loss and MAE (machines) ----" % len(T))
shown = T.copy()
for c, f in (("learning_rate", "%.2g"), ("dropout", "%.2f"), ("minutes", "%.1f"), ("val_loss", "%.4f")):
    shown[c] = [f % v for v in shown[c]]
log(R.fmt_table(shown))
log("    search time: %.1f min in all; %d of %d trials stopped early" % (T["minutes"].sum(), int((T["epochs_run"] < [by_name[n]["settings"]["epochs"] for n in T.index]).sum()), len(T)))

# ---- seed reruns and the choice -------------------------------------------------------------------
if reruns:
    Sd = pd.DataFrame([{"trial": r["name"].rsplit("_seed", 1)[0], **row(r)} for r in reruns]).set_index("run")
    rep.csv(Sd, "seeds.csv")
    summary = Sd.groupby("trial").agg(seeds=("mean", "size"), mean_mae=("mean", "mean"), sd_mae=("mean", "std"), lowest=("mean", "min"),
                                      highest=("mean", "max"), washers=("washers", "mean"), dryers=("dryers", "mean"),
                                      median_kept_epoch=("kept_epoch", "median")).sort_values("mean_mae")
    summary.insert(1, "in_search", [T.loc[t, "mean"] for t in summary.index])
    rep.csv(summary, "seed_summary.csv")
    log("\n---- seed reruns: validation MAE (machines, washers and dryers averaged) over the seeds of each configuration ----")
    log(R.fmt_table(summary))
    trial = summary.index[0]
    members = [by_name[n] for n in Sd.index[Sd["trial"] == trial]]
    log("    chosen: %s, the lowest mean over its %d seeds (%.3f, spread %.3f to %.3f)"
        % (trial, len(members), summary.loc[trial, "mean_mae"], summary.loc[trial, "lowest"], summary.loc[trial, "highest"]))
else:
    trial, members = T.index[0], [by_name[T.index[0]]]
    log("\n    no seed reruns yet (rerun_seeds.py): the best single trial is taken for now")
    log("    chosen: %s, the lowest validation MAE of the search (%.3f)" % (trial, T.loc[trial, "mean"]))
members = sorted(members, key=lambda r: r["result"]["val_mean"])
shown_run = members[(len(members) - 1) // 2]                          # the run with the median validation MAE
config = {k: by_name[trial]["settings"][k] for k in SETTINGS}
refit_epochs = int(round(float(np.median([r["result"]["kept_epoch"] for r in members]))))
(rep.dir / "chosen.json").write_text(json.dumps({"trial": trial, "config": config, "refit_epochs": refit_epochs,
                                                 "kept_epochs": [r["result"]["kept_epoch"] for r in members],
                                                 "runs": [r["name"] for r in members], "shown_in_detail": shown_run["name"]}, indent=2))
log("    settings: " + ", ".join("%s %s" % (k.replace("_", " "), "%.3g" % v if isinstance(v, float) else v) for k, v in config.items()))
log("    epochs for the refit: %d, the median of the epochs its runs were stopped at (%s)"
    % (refit_epochs, ", ".join(str(r["result"]["kept_epoch"]) for r in members)))
log("    shown in detail below: %s (validation MAE %.3f, the median of its runs)" % (shown_run["name"], shown_run["result"]["val_mean"]))

history = pd.concat([r["history"].assign(run=r["name"]) for r in runs], ignore_index=True)
rep.csv(history, "training_history.csv", index=False)

# ---- forecasts and scores of the run shown -------------------------------------------------------
P = {CNN: check.machines(cnn.load(TemporalCNN, shown_run["dir"], tensors))}
S = {CNN: score(data, O, P[CNN])}
assert abs(np.mean([S[CNN].mae(k) for k in D.KINDS]) - shown_run["result"]["val_mean"]) < 1e-6, "the saved model does not reproduce its recorded validation MAE"
if not SMOKE:
    P[ZERO], note = C.forecast(data, O, ZERO_CONTEXT, D.PROJECT / "runs" / "chronos2_zero_shot" / ("validation_ctx%d.npz" % ZERO_CONTEXT))
    S[ZERO] = score(data, O, P[ZERO])
    log("\n%s (its own chosen history, %d steps): %s" % (ZERO, ZERO_CONTEXT, note))
P[R.FLAT], P[R.TYPICAL] = hold_last(data, O), typical_day(data, O, ("fit",))
S[R.FLAT], S[R.TYPICAL] = score(data, O, P[R.FLAT]), score(data, O, P[R.TYPICAL])
E = {m: R.error_rows(data, O, s) for m, s in S.items()}
log("%d scored (forecast, horizon) points per machine type" % S[R.FLAT].n_points("washers"))

METHODS = list(S)
res = pd.concat([R.method_curve(E[m], m) for m in METHODS], ignore_index=True)
rep.csv(res, "mae_by_horizon.csv", index=False)
R.log_methods(rep, res, METHODS)

tables = R.tables(data, E[CNN])
for tname, df in tables.items():
    rep.csv(df, "%s.csv" % tname)
log("\n======== %s, %s, in detail ========" % (CNN, shown_run["name"]))
R.log_tables(rep, tables)

# ---- charts ---------------------------------------------------------------------------------------
log("")
# the search: validation MAE against learning rate; colour = channels, marker = kernel size
fig, ax = plt.subplots(figsize=(9, 5))
sizes, kernels = sorted(T["channels"].unique()), sorted(T["kernel_size"].unique())
for i, ch in enumerate(sizes):
    for j, k in enumerate(kernels):
        x = T[(T["channels"] == ch) & (T["kernel_size"] == k)]
        if x.empty:
            continue
        ax.scatter(x["learning_rate"], x["mean"], s=70, color=SERIES[i % 3][0], marker=SERIES[j % 3][2], edgecolor=R.SURFACE, linewidth=1.5,
                   label="%d channels, kernel %d" % (ch, k), zorder=3)
for name in T.index[:3]:
    ax.annotate(name.replace("trial_", "#"), (T.loc[name, "learning_rate"], T.loc[name, "mean"]), textcoords="offset points", xytext=(7, 5), fontsize=8, color=R.INK_2)
ax.set_xscale("log")
ax.set_xlabel("learning rate")
ax.set_ylabel("validation MAE (machines, washers and dryers averaged)")
ax.grid(axis="y", color=R.GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.set_title("Temporal CNN: the %d search trials (the three best are numbered)" % len(T), loc="left", fontsize=12)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9)
rep.save(fig, "search.png")

# training curves of the three best trials: training loss and validation loss on separate panels
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
for (color, dash, _), name in zip(SERIES, T.index[:3]):
    h = by_name[name]["history"]
    axes[0].plot(h["epoch"], h["train_loss"], color=color, linestyle=dash, linewidth=2, label="%s (validation MAE %.3f)" % (name.replace("trial_", "trial "), T.loc[name, "mean"]))
    axes[1].plot(h["epoch"], h["val_loss"], color=color, linestyle=dash, linewidth=2)
    kept = h[h["epoch"] == T.loc[name, "kept_epoch"]]
    axes[1].plot(kept["epoch"], kept["val_loss"], "o", color=color, markersize=8, markeredgecolor=R.SURFACE, markeredgewidth=2)
for ax, title in zip(axes, ("Training loss", "Validation loss (dot = the epoch kept)")):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("epoch")
    ax.set_ylabel("capacity-weighted absolute error on the fraction")
    ax.grid(axis="y", color=R.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
fig.suptitle("Temporal CNN: the three best search trials while training", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9)
rep.save(fig, "training_curves.png")

if reruns:      # every seed of each rerun configuration, with the mean
    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(summary) + 2), 4.8))
    for i, t in enumerate(summary.index):
        v = Sd.loc[Sd["trial"] == t, "mean"]
        ax.scatter(np.full(len(v), i), v, s=70, color=R.BLUE, edgecolor=R.SURFACE, linewidth=1.5, zorder=3, label="one seed" if i == 0 else None)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=R.INK, linewidth=2, label="mean over the seeds" if i == 0 else None)
        ax.annotate("%.3f" % v.mean(), (i + 0.27, v.mean()), va="center", fontsize=9, color=R.INK_2)
    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels([t.replace("trial_", "trial ") for t in summary.index])
    ax.set_xlim(-0.6, len(summary) - 0.3)
    ax.set_ylabel("validation MAE (machines, washers and dryers averaged)")
    ax.grid(axis="y", color=R.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Temporal CNN: the best configurations trained again with other seeds", loc="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=9)
    rep.save(fig, "seeds.png")

lines = {CNN: (R.BLUE, "-")}
if not SMOKE:
    lines[ZERO] = (R.ORANGE, (0, (1, 1.5)))
lines.update(R.BASELINE_STYLE)
R.chart_methods(rep, res, lines, "validation days")
R.chart_by_hall(rep, tables["by_hall"], "Temporal CNN error by hall (validation days)")
R.chart_heatmap(rep, tables["start_hour_x_band"], "Temporal CNN: MAE by forecast start time and horizon (validation days)")
R.chart_example(rep, data, O, {m: (P[m], *lines[m]) for m in lines}, "validation day")
rep.close()
