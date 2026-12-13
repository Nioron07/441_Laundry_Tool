"""Chronos-2 zero-shot: choose the history length on the validation days.

The model is not trained. For each history length (1 day, 1 week, 4 weeks, the model's maximum)
it forecasts every validation origin: every hour 00:00-22:00 of the 55 validation days, for every
hall with the history Matt's trees need, in 10-minute steps to 23:50. The length with the lowest
MAE (washers and dryers averaged) is the one zero-shot Chronos-2 uses; it is the model's only
setting. No test day is scored.

Per forecast the model is given the hall's washers and dryers (fraction free) up to the origin,
jointly, plus time of day and weekday; no hall input. An origin's history is real past data and
may include earlier held-out days, as the plan's shared rules allow.

Before forecasting: a leak test (a forecast must not change when all data after its origin changes).

Reports (log + CSVs in OUT_DIR):
  * history_lengths.csv: MAE per history length, next to the flat and typical-day baselines
  * every method by horizon (mae_by_horizon.csv)
  * for the chosen length, Matt's meta_eval tables: overall, by horizon band, busy rows,
    per hall, start hour x horizon band
Charts: mae_by_history_length.png, mae_by_horizon.png, bias_by_horizon.png, by_hall.png,
start_hour_heatmap.png, example_forecast.png.
Forecasts are kept in runs/chronos2_zero_shot/ and reused if they are there (delete the files to forecast again).
Run with --smoke for a fast check on a few validation days (results meaningless).
"""
import dataclasses
import sys
import warnings

import numpy as np
import pandas as pd

from josephs_stuff import chronos_io as C
from josephs_stuff import data as D
from josephs_stuff import report as R
from josephs_stuff.baselines import hold_last, typical_day
from josephs_stuff.protocol import make_origins, score

warnings.filterwarnings("ignore")
SMOKE = "--smoke" in sys.argv
CONTEXTS = {144: "1 day", 1008: "1 week", 4032: "4 weeks", 8192: "maximum (57 days)"}
NAME = {c: "Chronos-2, %s history" % label for c, label in CONTEXTS.items()}

rep = R.Report(__file__, SMOKE)
log = rep.log
data = D.load()
days = data.days("validation")[::10] if SMOKE else data.days("validation")
O = make_origins(data, days)
log("model: %s, zero-shot (no training); history lengths tried: %s"
    % (C.MODEL_ID, ", ".join("%s (%d steps)" % (label, c) for c, label in CONTEXTS.items())))
log("%d validation days -> %d forecasts (%d start points dropped: without the history Matt's trees need); up to %d steps of 10 minutes"
    % (len(days), len(O), O.n_dropped, int(O.n_steps.max())))

# ---- leak test: replace every value after one origin time, forecast again ---------------------
times = np.unique(O.t0)
t0 = times[len(times) // 2]
same = O.subset(O.t0 == t0)
changed = dataclasses.replace(data, counts={k: np.concatenate(
    [data.counts[k][:, :t0 + 1], data.cap[k][:, None] - data.counts[k][:, t0 + 1:]], axis=1) for k in D.KINDS})
a, b = C.predict(C.pipeline(), data, same, 1008), C.predict(C.pipeline(), changed, same, 1008)
leak = max(float(np.abs(a[k] - b[k]).max()) for k in D.KINDS)
log("leak test: %d forecasts from one start time, all later data replaced: largest change in a forecast %.2g machines" % (len(same), leak))
assert leak < 1e-4, "forecasts depend on data after the origin"

# ---- forecasts and scores ---------------------------------------------------------------------
S, P = {}, {}
for c in CONTEXTS:
    P[c], note = C.forecast(data, O, c, None if SMOKE else D.PROJECT / "runs" / "chronos2_zero_shot" / ("validation_ctx%d.npz" % c))
    S[NAME[c]] = score(data, O, P[c])
    log("    %-36s %s" % (NAME[c], note))
S[R.FLAT] = score(data, O, hold_last(data, O))
S[R.TYPICAL] = score(data, O, typical_day(data, O, ("fit",)))
E = {m: R.error_rows(data, O, s) for m, s in S.items()}
log("%d scored (forecast, horizon) points per machine type" % S[R.FLAT].n_points("washers"))

lengths = pd.DataFrame([{"method": m, "context_steps": {NAME[c]: c for c in CONTEXTS}.get(m, 0),
                         **{k: s.mae(k) for k in D.KINDS}} for m, s in S.items()]).set_index("method")
lengths["mean"] = lengths[list(D.KINDS)].mean(axis=1)
rep.csv(lengths, "history_lengths.csv")
log("\n---- validation MAE (machines) by history length; mean = washers and dryers averaged ----")
log(R.fmt_table(lengths.assign(context_steps=lengths["context_steps"].astype(int))))
best = min(CONTEXTS, key=lambda c: lengths.loc[NAME[c], "mean"])
CHOSEN = NAME[best]
log("    chosen: %s (%d steps), the lowest mean" % (CONTEXTS[best], best))

# ---- every method by horizon --------------------------------------------------------------------
METHODS = list(S)
res = pd.concat([R.method_curve(E[m], m) for m in METHODS], ignore_index=True)
rep.csv(res, "mae_by_horizon.csv", index=False)
R.log_methods(rep, res, METHODS)

# ---- the chosen length in detail (Matt's meta_eval tables) -------------------------------------
T = R.tables(data, E[CHOSEN])
for name, df in T.items():
    rep.csv(df, "%s.csv" % name)
log("\n======== %s (chosen) in detail ========" % CHOSEN)
R.log_tables(rep, T)

# ---- charts ---------------------------------------------------------------------------------------
log("")
R.chart_bars(rep, lengths.rename(index=lambda m: m.replace("Chronos-2, ", "").replace(" history", "").replace(" (57 days)", "\n(57 days)")),
             "Chronos-2 zero-shot: validation MAE by history length, next to the baselines (validation days)",
             "mae_by_history_length.png", "history given to Chronos-2 at each forecast  |  baselines")
# five lines at most (palette size): the 4-week line is left out, it is in the table and the CSV
shown = {CHOSEN: (R.BLUE, "-"), NAME[1008]: (R.ORANGE, (0, (1, 1.5))), NAME[144]: (R.MUTED, (0, (6, 2, 1, 2))), **R.BASELINE_STYLE}
R.chart_methods(rep, res, shown, "validation days")
R.chart_by_hall(rep, T["by_hall"], "Chronos-2 zero-shot (%s history) error by hall (validation days)" % CONTEXTS[best])
R.chart_heatmap(rep, T["start_hour_x_band"], "Chronos-2 zero-shot (%s history): MAE by forecast start time and horizon (validation days)" % CONTEXTS[best])
R.chart_example(rep, data, O, {CHOSEN: (P[best], R.BLUE, "-"), NAME[144]: (P[144], R.MUTED, (0, (6, 2, 1, 2))),
                               R.FLAT: (hold_last(data, O), *R.BASELINE_STYLE[R.FLAT]),
                               R.TYPICAL: (typical_day(data, O, ("fit",)), *R.BASELINE_STYLE[R.TYPICAL])}, "validation day")
rep.close()
