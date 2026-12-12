"""Chronos-2 fine-tuned: compare the fine-tuning runs on the validation days and choose one.

Reads every run that fine_tune.py left in runs/chronos2_fine_tuned/. For each, the kept model
forecasts every validation origin: every hour 00:00-22:00 of the 55 validation days, for every
hall with the history Matt's trees need, in 10-minute steps to 23:50. The run with the lowest MAE
(washers and dryers averaged) is the chosen configuration: its history length, its training
settings, and the step at which its model was kept. No test day is scored.

Runs trained with --all-training-days are left out: they have seen the validation days.

Reports (log + CSVs in OUT_DIR):
  * configs.csv: settings and validation MAE per run, next to zero-shot Chronos-2 at the same
    history lengths and the flat and typical-day baselines
  * training_history.csv: what every run recorded while it trained
  * every method by horizon (mae_by_horizon.csv)
  * for the chosen run, Matt's meta_eval tables: overall, by horizon band, busy rows, per hall,
    start hour x horizon band
Charts: training_curves.png, mae_by_config.png, mae_by_horizon.png, bias_by_horizon.png,
by_hall.png, start_hour_heatmap.png, example_forecast.png.
Forecasts are kept next to each run's checkpoint and reused if they are there.
Run with --smoke to read the smoke runs instead, on a few validation days (results meaningless).
"""
import json
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from josephs_stuff import chronos_io as C
from josephs_stuff import chronos_tune as T
from josephs_stuff import data as D
from josephs_stuff import report as R
from josephs_stuff.baselines import hold_last, typical_day
from josephs_stuff.protocol import make_origins, score

warnings.filterwarnings("ignore")
SMOKE = "--smoke" in sys.argv
LENGTH = {144: "1 day", 1008: "1 week", 4032: "4 weeks", 8192: "maximum (57 days)"}
ZERO = "Zero-shot, %s history"
ZERO_OWN = 8192                      # the history length zero-shot Chronos-2 chose for itself
LR_STYLE = [(R.BLUE, "-"), (R.ORANGE, (0, (5, 2))), (R.GREEN, (0, (1, 1.5))), (R.YELLOW, (0, (6, 2, 1, 2))), (R.PINK, (0, (3, 1)))]

rep = R.Report(__file__, SMOKE)
log = rep.log
data = D.load()
days = data.days("validation")[::10] if SMOKE else data.days("validation")
O = make_origins(data, days)
log("model: %s, fine-tuned with LoRA; runs read from %s" % (C.MODEL_ID, T.RUNS.relative_to(D.PROJECT)))
log("%d validation days -> %d forecasts (%d start points dropped: without the history Matt's trees need); up to %d steps of 10 minutes"
    % (len(days), len(O), O.n_dropped, int(O.n_steps.max())))

# ---- the runs -----------------------------------------------------------------------------------
runs = []
for d in sorted(T.RUNS.glob("*")) if T.RUNS.exists() else []:
    if not d.is_dir() or d.name.startswith("smoke_") != SMOKE:
        continue
    if not all((d / f).exists() for f in ("settings.json", "history.csv", "kept.json", "checkpoint")):
        log("    skipped %s: no kept checkpoint or no history" % d.name)
        continue
    st = json.loads((d / "settings.json").read_text())
    if st.get("hide") != ["validation", "test"]:
        log("    skipped %s: trained on the validation days" % d.name)
        continue
    kept = json.loads((d / "kept.json").read_text())
    hist = pd.read_csv(d / "history.csv")
    runs.append({"dir": d, "run": d.name, **st, "kept_step": kept["step"], "steps_run": int(hist["step"].max()),
                 "minutes": float(hist["minutes"].max()), "history": hist})
if not runs:
    log("no fine-tuning runs found; run fine_tune.py first")
    rep.close()
    sys.exit()
for r in runs:
    r["label"] = "Fine-tuned, %s, lr %g" % (LENGTH.get(r["context_steps"], "%d steps" % r["context_steps"]), r["learning_rate"])
labels = [r["label"] for r in runs]
for r in runs:
    if labels.count(r["label"]) > 1:
        r["label"] += " (%s)" % r["run"]

# ---- forecasts and scores ---------------------------------------------------------------------
S, P = {}, {}
for r in runs:
    cache = None if SMOKE else r["dir"] / ("validation_step%d.npz" % r["kept_step"])
    P[r["label"]], note = C.forecast(data, O, r["context_steps"], cache, pipe=lambda r=r: T.load(r["dir"] / "checkpoint"))
    S[r["label"]] = score(data, O, P[r["label"]])
    log("    %-44s kept at step %d of %d; %s" % (r["label"], r["kept_step"], r["steps_run"], note))
contexts = sorted({r["context_steps"] for r in runs} | (set() if SMOKE else {ZERO_OWN}))
for c in contexts:
    m = ZERO % LENGTH.get(c, "%d steps" % c)
    P[m], note = C.forecast(data, O, c, None if SMOKE else D.PROJECT / "runs" / "chronos2_zero_shot" / ("validation_ctx%d.npz" % c))
    S[m] = score(data, O, P[m])
    log("    %-44s %s" % (m, note))
S[R.FLAT] = score(data, O, hold_last(data, O))
S[R.TYPICAL] = score(data, O, typical_day(data, O, ("fit",)))
E = {m: R.error_rows(data, O, s) for m, s in S.items()}
log("%d scored (forecast, horizon) points per machine type" % S[R.FLAT].n_points("washers"))

# ---- the configurations ---------------------------------------------------------------------------
by_label = {r["label"]: r for r in runs}
cols = ["run", "context_steps", "learning_rate", "batch_size", "seed", "steps_run", "kept_step", "minutes"]
configs = pd.DataFrame([{"method": m, **{c: by_label[m][c] for c in cols if m in by_label}, **{k: s.mae(k) for k in D.KINDS}}
                        for m, s in S.items()]).set_index("method")
configs["mean"] = configs[list(D.KINDS)].mean(axis=1)
rep.csv(configs, "configs.csv")
log("\n---- validation MAE (machines) per run, on all validation origins; mean = washers and dryers averaged ----")
shown_cfg = configs.drop(columns="run")
for c, f in (("context_steps", "%d"), ("learning_rate", "%g"), ("batch_size", "%d"), ("seed", "%d"), ("steps_run", "%d"), ("kept_step", "%d"), ("minutes", "%.1f")):
    shown_cfg[c] = [f % v if pd.notna(v) else "" for v in shown_cfg[c]]
log(R.fmt_table(shown_cfg))
CHOSEN = min(by_label, key=lambda m: configs.loc[m, "mean"])
best = by_label[CHOSEN]
same = ZERO % LENGTH.get(best["context_steps"], "%d steps" % best["context_steps"])
log("    chosen: %s (run %s), the lowest mean: %d steps of history, learning rate %g, batch %d, kept at step %d"
    % (CHOSEN, best["run"], best["context_steps"], best["learning_rate"], best["batch_size"], best["kept_step"]))
log("    against zero-shot at the same history length: mean %.3f fine-tuned, %.3f zero-shot (%+.3f)"
    % (configs.loc[CHOSEN, "mean"], configs.loc[same, "mean"], configs.loc[CHOSEN, "mean"] - configs.loc[same, "mean"]))

history = pd.concat([r["history"].assign(run=r["run"], method=r["label"], context_steps=r["context_steps"],
                                         learning_rate=r["learning_rate"]) for r in runs], ignore_index=True)
rep.csv(history, "training_history.csv", index=False)

# ---- every method by horizon --------------------------------------------------------------------
METHODS = list(S)
res = pd.concat([R.method_curve(E[m], m) for m in METHODS], ignore_index=True)
rep.csv(res, "mae_by_horizon.csv", index=False)
R.log_methods(rep, res, METHODS)

# ---- the chosen run in detail (Matt's meta_eval tables) -----------------------------------------
tables = R.tables(data, E[CHOSEN])
for tname, df in tables.items():
    rep.csv(df, "%s.csv" % tname)
log("\n======== %s (chosen) in detail ========" % CHOSEN)
R.log_tables(rep, tables)

# ---- charts ---------------------------------------------------------------------------------------
log("")
# training curves: one column per history length, one line per learning rate; loss and validation MAE on separate rows
ctxs = sorted({r["context_steps"] for r in runs})
rates = sorted({r["learning_rate"] for r in runs})
style = {lr: LR_STYLE[i] if i < len(LR_STYLE) else (R.MUTED, "-") for i, lr in enumerate(rates)}
has_val = "val_mean" in history
fig, axes = plt.subplots(2 if has_val else 1, len(ctxs), figsize=(6.5 * len(ctxs), 7.5 if has_val else 4), squeeze=False, sharex="col")
for j, c in enumerate(ctxs):
    for r in (r for r in runs if r["context_steps"] == c):
        h, (color, dash) = r["history"], style[r["learning_rate"]]
        axes[0, j].plot(h["step"], h["train_loss"], color=color, linestyle=dash, linewidth=2, label="learning rate %g" % r["learning_rate"])
        if has_val and "val_mean" in h:
            v = h.dropna(subset=["val_mean"])
            axes[1, j].plot(v["step"], v["val_mean"], color=color, linestyle=dash, linewidth=2)
            k = v[v["step"] == r["kept_step"]]
            axes[1, j].plot(k["step"], k["val_mean"], "o", color=color, markersize=8, markeredgecolor=R.SURFACE, markeredgewidth=2)
    axes[0, j].set_title("%s history" % LENGTH.get(c, "%d steps" % c).capitalize(), loc="left", fontsize=11)
    axes[-1, j].set_xlabel("training step")
axes[0, 0].set_ylabel("training loss (quantile loss, as recorded)")
if has_val:
    axes[1, 0].set_ylabel("validation MAE at the checks\n(machines, washers and dryers averaged)")
# each panel has its own vertical scale: the history lengths differ far more than the runs within one
for ax in axes.ravel():
    ax.grid(axis="y", color=R.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
fig.suptitle("Chronos-2 fine-tuning runs: training loss%s" % (" and validation MAE while training (dot = the model kept)" if has_val else ""),
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 1))
seen = {}
for ax in axes[0]:
    seen.update(dict(zip(*ax.get_legend_handles_labels()[::-1])))
fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=5, fontsize=9)
rep.save(fig, "training_curves.png")

short = lambda m: m.replace("Fine-tuned, ", "Fine-tuned\n").replace("Zero-shot, ", "Zero-shot\n").replace(" history", "").replace(", lr", "\nlr").replace(" (57 days)", "").replace(" (", "\n(")
R.chart_bars(rep, configs.rename(index=short), "Chronos-2 fine-tuned: validation MAE per run, next to zero-shot and the baselines (validation days)",
             "mae_by_config.png", "fine-tuning runs  |  zero-shot Chronos-2  |  baselines")
shown = {CHOSEN: (R.BLUE, "-"), same: (R.ORANGE, (0, (1, 1.5)))}
if not SMOKE and best["context_steps"] != ZERO_OWN:
    shown[ZERO % LENGTH[ZERO_OWN]] = (R.MUTED, (0, (6, 2, 1, 2)))
shown.update(R.BASELINE_STYLE)
R.chart_methods(rep, res, shown, "validation days")
R.chart_by_hall(rep, tables["by_hall"], "Chronos-2 fine-tuned (%s) error by hall (validation days)" % CHOSEN.replace("Fine-tuned, ", ""))
R.chart_heatmap(rep, tables["start_hour_x_band"], "Chronos-2 fine-tuned (%s): MAE by forecast start time and horizon (validation days)" % CHOSEN.replace("Fine-tuned, ", ""))
R.chart_example(rep, data, O, {CHOSEN: (P[CHOSEN], R.BLUE, "-"), same: (P[same], R.ORANGE, (0, (1, 1.5))),
                               R.FLAT: (hold_last(data, O), *R.BASELINE_STYLE[R.FLAT]),
                               R.TYPICAL: (typical_day(data, O, ("fit",)), *R.BASELINE_STYLE[R.TYPICAL])}, "validation day")
rep.close()
