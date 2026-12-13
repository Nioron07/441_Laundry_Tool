"""Final comparison: every model that has rest-of-day results, Joseph's and Matt's, in one set of tables.

The test is the same for every row: forecasts start every hour 00:00-22:00 of each day, run in
10-minute steps to 23:50, are clipped to [0, capacity] and rounded, and MAE is pooled over every
scored point (9,997 forecasts / 769,319 points per machine type on the 91 test days; 6,164 / 474,628
on the 55 validation days).

No model is trained or run here. Each row comes from files that already exist:

  Joseph's models (owner "Joseph"), read from the tables their own scripts wrote
    Temporal CNN            models/temporal_cnn: test_eval output, select_config output
    Chronos-2 zero-shot     models/chronos2_zero_shot: test_eval output, select_history_length output
    Chronos-2 fine-tuned    models/chronos2_fine_tuned: test_eval output, select_config output
  Matt's models (owner "Matt")
    Stacked trees, final    final_model.py. His saved forecasts (final_model output/forecasts_*.npz) are
                            scored here with Joseph's protocol.score and must equal his own CSVs.
    Stacked trees, earlier  stack_gb.py, scored by meta_eval.py (meta_eval output); test days only
    XGBoost                 blend_gb.py's general model: final_rescore output/results.csv, and by horizon
                            from recursive_eval output ("Old recursive general": the same numbers)
    Random forest           final_rescore output/results.csv (overall and by group of halls only)
    XGBoost soft blend, XGBoost with typical-day inputs, and rounds 1-5 of the earlier stacked trees
                            recursive_eval output/mae_by_horizon.csv (MAE and bias by horizon; test days only)
  Baselines (owner "baseline"): hold last value and typical day, scored here with Joseph's baselines.py.

Each row is one trained model, as Matt's are. The temporal CNN was trained with five seeds; its row is
the seed with the median MAE, and cnn_seeds.csv gives every seed and their mean.

Validation numbers come from models trained on the 309 fit days only. For every model they are the
numbers its own selection looked at, so they are optimistic; the test numbers are not.

Checks (the script stops if one fails): Matt's forecasts start at the same origins as Joseph's; his
numbers and the baselines scored here equal his CSVs; every model has the same scored points overall,
per horizon and per hall; every model's overall MAE equals the pooled MAE of its by-hall and
by-horizon rows.

Run from "josephs stuff" (its uv environment has the packages, the data cache and the day list):
    uv run python ../final-comparison/compare_models.py
Outputs: final-comparison/output/ (compare_models.log, CSV tables, charts).
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from josephs_stuff import data as D
from josephs_stuff import report as R
from josephs_stuff.baselines import hold_last, typical_day
from josephs_stuff.protocol import make_origins, score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
JOE = REPO / "josephs stuff" / "models"
MATT = REPO / "matts stuff" / "models"
KINDS = D.KINDS
M = R.METRICS                                           # n, mae, rmse, bias, exact, within1
EXPECT = {"validation": (6164, 474628), "test": (9997, 769319)}
TRAIN_SETS = {"validation": ("fit",), "test": ("fit", "validation")}
LONG = ("Bousfield", "FAR", "Orchard Downs")
GROUPS = ("3 long-history halls", "14 short-history halls")
BREAKDOWNS = ("overall", "horizon", "band", "group", "hall")
COLS = ["split", "model", "owner", "kind", "breakdown", "level"] + M + ["how", "source"]

CNN, ZERO, TUNED = "Temporal CNN", "Chronos-2 zero-shot", "Chronos-2 fine-tuned"
FINAL, EARLIER = "Stacked trees, final", "Stacked trees, earlier"
XGB, RF = "XGBoost", "Random forest"
BLEND, GEN_TYP = "XGBoost soft blend", "XGBoost with typical-day inputs"
ROUNDS = ["Stacked trees, earlier, round %d" % i for i in range(1, 6)]
HOLD, TYPICAL = "Hold last value", "Typical day"
ORDER = [CNN, ZERO, TUNED, FINAL, EARLIER, XGB, RF, BLEND, GEN_TYP] + ROUNDS + [HOLD, TYPICAL]
OWNER = {**{m: "Joseph" for m in (CNN, ZERO, TUNED)}, **{m: "baseline" for m in (HOLD, TYPICAL)}}
OWNER = {m: OWNER.get(m, "Matt") for m in ORDER}
WHAT = {
    CNN: "Temporal CNN: dilated causal convolutions with residual blocks; one network for both machine types and all halls",
    ZERO: "Chronos-2 (amazon/chronos-2) as downloaded, no training on this data; 8,192 steps of history",
    TUNED: "Chronos-2 with LoRA adapters trained on this data",
    FINAL: "Matt's final model (final_model.py): general and busy XGBoost models, typical day, and an XGBoost meta-model; every choice on the shared split",
    EARLIER: "Matt's earlier stacked model (stack_gb.py, scored by meta_eval.py): same recipe, meta-model round chosen on 72 days of its own",
    XGB: "Matt's XGBoost general model (blend_gb.py), stepping 10 minutes at a time on its own predictions",
    RF: "Matt's random forest (settings from grid_rf_depth10.py, retrained in final_rescore.py), stepping on its own predictions",
    BLEND: "Matt's blend_gb soft blend (busy classifier + busy regressor), stepping on its own predictions",
    GEN_TYP: "The general base model of Matt's earlier stacked trees alone (with typical-day inputs)",
    **{r: "Matt's earlier stacked trees with the meta-model after %s of 6 rounds (round 6 is the row '%s')" % (r[-1], EARLIER) for r in ROUNDS},
    HOLD: "The count at the origin, held for the rest of the day",
    TYPICAL: "Median count for that hall, weekday and hour on the training days",
}
VIOLET = "#6a4ce2"                                      # sixth colour; the other five are Matt's (report.py)
LINES = {TUNED: (R.BLUE, "-", "o"), ZERO: (R.ORANGE, (0, (1, 1.5)), "s"), CNN: (VIOLET, "-", "D"),
         FINAL: (*R.MATT_STYLE, "^"), HOLD: (*R.BASELINE_STYLE[R.FLAT], None), TYPICAL: (*R.BASELINE_STYLE[R.TYPICAL], None)}


class Out(R.Report):
    """Report, writing to final-comparison/output/ in place of "<script> output/"."""

    def __init__(self):
        self.dir = HERE / "output"
        self.dir.mkdir(exist_ok=True)
        self.rel = "output"
        self._log = open(self.dir / "compare_models.log", "w", encoding="utf-8", buffering=1)
        R.style()
        self.log("==== started %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


rep = Out()
log = rep.log
rel = lambda p: os.path.relpath(p, REPO).replace(os.sep, "/")
N_CHECKS = 0


def check(ok: bool, what: str):
    global N_CHECKS
    assert ok, "CHECK FAILED: " + what
    N_CHECKS += 1


def close(a, b, tol: float) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol))


# ---- one long table: a row per split, model, machine type, breakdown and level ------------------------
ROWS: list[pd.DataFrame] = []


def put(split: str, model: str, breakdown: str, df: pd.DataFrame, how: str, source: str):
    x = df.copy()
    for c in M:
        if c not in x:
            x[c] = np.nan
    x["level"] = [str(int(v)) if breakdown == "horizon" else str(v) for v in x["level"]]
    ROWS.append(x.assign(split=split, model=model, owner=OWNER[model], breakdown=breakdown, how=how, source=source)[COLS])


def pool(x: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pool rows into coarser groups, weighting by their points. Exact for every metric."""
    def one(g):
        w = g["n"].to_numpy(dtype=float)
        out = {"n": w.sum()}
        for c in ("mae", "bias", "exact", "within1"):
            out[c] = np.average(g[c], weights=w) if c in g and g[c].notna().all() else np.nan
        out["rmse"] = np.sqrt(np.average(g["rmse"] ** 2, weights=w)) if "rmse" in g and g["rmse"].notna().all() else np.nan
        return pd.Series(out)
    return x.groupby(by, sort=False).apply(one, include_groups=False).reset_index()


def from_tables(T: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The tables of report.py / meta_eval.py (overall, by_band, by_horizon, by_hall) as breakdowns."""
    hall = T["by_hall"].rename(columns={"name": "level"})
    hall["group"] = np.where(hall["level"].isin(LONG), GROUPS[0], GROUPS[1])
    return {"overall": T["overall"].assign(level="all"),
            "band": T["by_band"].rename(columns={"band": "level"}),
            "horizon": T["by_horizon"].rename(columns={"horizon": "level"}),
            "hall": hall,
            "group": pool(hall, ["kind", "group"]).rename(columns={"group": "level"})}


def read_folder(folder: Path) -> dict[str, pd.DataFrame]:
    T = {n: pd.read_csv(folder / ("%s.csv" % n)) for n in ("overall", "by_band", "by_horizon", "by_hall")}
    return from_tables({n: t.drop(columns=[c for c in t.columns if c.startswith("Unnamed")]) for n, t in T.items()})


def scored_here(s) -> dict[str, pd.DataFrame]:
    T = R.tables(data, R.error_rows(data, O, s))
    return from_tables({"overall": T["overall"].reset_index(), "by_band": T["by_band"].reset_index(),
                        "by_horizon": T["by_horizon"], "by_hall": T["by_hall"]})


def from_curve(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """recursive_eval.py's rows (kind, horizon, n, mae, bias) as overall, by band and by horizon."""
    x = x[["kind", "horizon", "n", "mae", "bias"]].copy()
    x["band"] = pd.cut(x["horizon"], [b[0] - 1 for b in R.BANDS] + [R.BANDS[-1][1]], labels=R.BAND_NAMES).astype(str)
    return {"overall": pool(x, ["kind"]).assign(level="all"),
            "band": pool(x, ["kind", "band"]).rename(columns={"band": "level"}),
            "horizon": x.rename(columns={"horizon": "level"})}


def add(split: str, model: str, B: dict[str, pd.DataFrame], how: str, source: str):
    for b, df in B.items():
        put(split, model, b, df, how, source)


data = D.load()
log("data: %d halls, %d days: fit %d / validation %d / test %d"
    % (len(data.halls), data.n_days, len(data.days("fit")), len(data.days("validation")), len(data.days("test"))))
NOTE: dict[tuple[str, str], str] = {}                   # (split, model) -> what exactly the row is

# ---- Joseph's models: the tables their own scripts wrote ----------------------------------------------
OURS = {"test": {CNN: JOE / "temporal_cnn" / "test_eval output", ZERO: JOE / "chronos2_zero_shot" / "test_eval output",
                 TUNED: JOE / "chronos2_fine_tuned" / "test_eval output"},
        "validation": {CNN: JOE / "temporal_cnn" / "select_config output", ZERO: JOE / "chronos2_zero_shot" / "select_history_length output",
                       TUNED: JOE / "chronos2_fine_tuned" / "select_config output"}}
for split, folders in OURS.items():
    for model, folder in folders.items():
        add(split, model, read_folder(folder), "read from the model's own tables", rel(folder))
NOTE.update({
    ("test", ZERO): "scored once on the test days, at the history length chosen on the validation days",
    ("validation", ZERO): "the history length that was chosen (the model's maximum)",
    ("test", TUNED): "one model: the chosen configuration trained again on all 364 training days",
    ("validation", TUNED): "one model: the chosen run of the search, trained on the 309 fit days, at the step it was kept at",
})

# the temporal CNN's row is one seed; record which, and every seed
seeds_test = pd.read_csv(OURS["test"][CNN] / "seeds.csv", index_col=0)
runs = seeds_test[seeds_test["seed"].notna()]
med = runs["mean"].sort_values().index[(len(runs) - 1) // 2]         # the rule of the CNN's test_eval.py
ov = pd.read_csv(OURS["test"][CNN] / "overall.csv").set_index("kind")["mae"]
check(close(runs.loc[med, list(KINDS)], ov[list(KINDS)], 1e-9), "the CNN's test tables are its median seed")
NOTE[("test", CNN)] = ("one model: seed %d, the seed with the median test MAE of %d (trained on all 364 training days); "
                       "mean of the %d seeds: washers %.3f, dryers %.3f"
                       % (runs.loc[med, "seed"], len(runs), len(runs), runs["washers"].mean(), runs["dryers"].mean()))
chosen = json.loads((OURS["validation"][CNN] / "chosen.json").read_text(encoding="utf-8"))
seeds_val = pd.read_csv(OURS["validation"][CNN] / "seeds.csv").set_index("run")
vruns = seeds_val.loc[chosen["runs"]]
ov = pd.read_csv(OURS["validation"][CNN] / "overall.csv").set_index("kind")["mae"]
check(close(vruns.loc[chosen["shown_in_detail"], list(KINDS)], ov[list(KINDS)], 1e-9), "the CNN's validation tables are the run named in chosen.json")
NOTE[("validation", CNN)] = ("one model: %s, the run with the median validation MAE of the chosen configuration's %d seed reruns "
                             "(trained on the 309 fit days); mean of the %d: washers %.3f, dryers %.3f"
                             % (chosen["shown_in_detail"], len(vruns), len(vruns), vruns["washers"].mean(), vruns["dryers"].mean()))
cnn_seeds = pd.concat([
    runs.reset_index(names="run").assign(split="test", trained_on="all 364 training days")[["split", "run", "seed", "trained_on", "washers", "dryers", "mean"]],
    vruns.reset_index().assign(split="validation", trained_on="the 309 fit days")[["split", "run", "seed", "trained_on", "washers", "dryers", "mean"]]], ignore_index=True)
cnn_seeds["seed"] = cnn_seeds["seed"].astype(int)
cnn_seeds["row_in_the_tables"] = cnn_seeds["run"].isin([med, chosen["shown_in_detail"]])

# ---- Matt's final model and the baselines: scored here, checked against his CSVs ----------------------
FM = MATT / "final_model output"
HIS = {FINAL: "Stacked model", HOLD: "Hold last value", TYPICAL: "Typical day"}
for split in ("validation", "test"):
    O = make_origins(data, data.days(split))
    z = np.load(FM / ("forecasts_%s.npz" % split))
    check(len(O) == EXPECT[split][0], "%s: %d forecasts" % (split, EXPECT[split][0]))
    check(np.array_equal(z["hall"], O.hall) and np.array_equal(z["t0"], O.t0), "%s: Matt's saved forecasts start at Joseph's origins" % split)
    S = {FINAL: score(data, O, {k: z[k] for k in KINDS}), HOLD: score(data, O, hold_last(data, O)),
         TYPICAL: score(data, O, typical_day(data, O, TRAIN_SETS[split]))}
    his = {"overall": pd.read_csv(FM / ("%s_metrics.csv" % split)), "horizon": pd.read_csv(FM / ("%s_by_horizon.csv" % split)),
           "hall": pd.read_csv(FM / ("%s_by_hall.csv" % split)).rename(columns={"name": "level"}),
           "group": pd.read_csv(FM / ("%s_by_group.csv" % split)).rename(columns={"group": "level"})}
    his["overall"] = his["overall"][(his["overall"]["test"] == "forecast") & (his["overall"]["scope"] == "All halls")
                                    & (his["overall"]["horizon"] == "all")].assign(level="all")
    his["horizon"] = his["horizon"].rename(columns={"horizon": "level"})
    his["group"] = his["group"][his["group"]["level"] != "All halls"]       # his file repeats the overall rows
    if (FM / ("%s_by_band.csv" % split)).exists():
        his["band"] = pd.read_csv(FM / ("%s_by_band.csv" % split)).rename(columns={"band": "level"})
    for model, s in S.items():
        B = scored_here(s)
        for b, h in his.items():
            h = h[h["method"] == HIS[model]].assign(level=lambda d: d["level"].astype(str)).set_index(["kind", "level"])
            mine = B[b].assign(level=lambda d: d["level"].astype(str)).set_index(["kind", "level"])
            check(set(h.index) == set(mine.index), "%s, %s, by %s: the same rows as Matt's CSV" % (split, model, b))
            check(close(mine.loc[h.index, M], h[M], 1e-9), "%s, %s, by %s: scored here = Matt's CSV" % (split, model, b))
        own = model == FINAL
        add(split, model, B, "scored here with Joseph's protocol.score; equal to Matt's CSVs" if own else "scored here with Joseph's baselines.py; equal to Matt's CSVs",
            rel(FM / ("forecasts_%s.npz" % split)) if own else "josephs stuff/src/josephs_stuff/baselines.py")
    NOTE[(split, HOLD)] = "no training"
    NOTE[(split, TYPICAL)] = "from the %s days" % ("309 fit" if split == "validation" else "364 training")
    if split == "test":                                 # the baselines in Joseph's saved tables are the same numbers
        b = pd.read_csv(OURS["test"][CNN] / "mae_by_horizon.csv")
        for model, name in ((HOLD, R.FLAT), (TYPICAL, R.TYPICAL)):
            mine = scored_here(S[model])["horizon"].set_index(["kind", "level"])["mae"]
            theirs = b[b["method"] == name].set_index(["kind", "horizon"])["mae"]
            check(close(mine, theirs.reindex(mine.index), 1e-9), "%s here = %s in the CNN's test tables" % (model, name))
NOTE[("test", FINAL)] = "one stack per machine type: the chosen configuration trained again on all 364 training days"
NOTE[("validation", FINAL)] = "one stack per machine type: the selection models, trained on the 309 fit days"

# ---- Matt's other models: read from his output folders ------------------------------------------------
ME = MATT / "meta_eval output"
add("test", EARLIER, read_folder(ME), "read from Matt's tables", rel(ME))
NOTE[("test", EARLIER)] = "one stack per machine type, trained on all 364 training days; this is the model Joseph's per-model test reports show as Matt's stacked trees"

fr = pd.read_csv(MATT / "final_rescore output" / "results.csv")
fc = fr[fr["test"] == "forecast"]
FR_SRC = rel(MATT / "final_rescore output" / "results.csv")
for split in ("validation", "test"):
    for model in (XGB, RF):
        x = fc[(fc["split"] == split) & (fc["model"] == model)]
        put(split, model, "overall", x[x["scope"] == "All halls"].assign(level="all"), "read from Matt's table", FR_SRC)
        put(split, model, "group", x[x["scope"] != "All halls"].rename(columns={"scope": "level"}), "read from Matt's table", FR_SRC)
        NOTE[(split, model)] = ("the saved model, trained on all 364 training days" if split == "test" and model == XGB
                                else "trained in final_rescore.py on all 364 training days" if split == "test"
                                else "trained again in final_rescore.py on the 309 fit days")
    x = fc[(fc["split"] == split) & (fc["model"] == "Stacked XGBoost (final)") & (fc["scope"] == "All halls")].set_index("kind")
    mine = [r for r in ROWS if (r["split"] == split).all() and (r["model"] == FINAL).all() and (r["breakdown"] == "overall").all()][0].set_index("kind")
    check(close(mine.loc[list(KINDS), M], x.loc[list(KINDS), M], 1e-9), "%s: final model scored here = final_rescore output" % split)

RE = MATT / "recursive_eval output" / "mae_by_horizon.csv"
rc = pd.read_csv(RE)
curve = lambda name: rc[rc["method"] == name]
for model, name in [(BLEND, "Old recursive blend"), (GEN_TYP, "General + typical inputs")] + [(r, "Stacked, iteration %s" % r[-1]) for r in ROUNDS]:
    add("test", model, from_curve(curve(name)), "read from Matt's table (MAE and bias by horizon); overall and bands pooled here", rel(RE))
    NOTE[("test", model)] = "trained on all 364 training days"
xgb_curve = from_curve(curve("Old recursive general"))
x = fc[(fc["split"] == "test") & (fc["model"] == XGB) & (fc["scope"] == "All halls")].set_index("kind")["mae"]
check(close(xgb_curve["overall"].set_index("kind")["mae"][list(KINDS)], x[list(KINDS)], 1e-6),
      "XGBoost in final_rescore output = 'Old recursive general' in recursive_eval output")
for b in ("horizon", "band"):
    put("test", XGB, b, xgb_curve[b], "read from Matt's table ('Old recursive general': the same model, MAE and bias by horizon)", rel(RE))
six = curve([n for n in rc["method"].unique() if n.startswith("Stacked, chosen")][0]).set_index(["kind", "horizon"])["mae"]
check(close(six, curve("Stacked, iteration 6").set_index(["kind", "horizon"])["mae"], 0), "the earlier stacked trees chose round 6 for both machine types")
me_h = pd.read_csv(ME / "by_horizon.csv").set_index(["kind", "horizon"])["mae"]
check(close(six, me_h.reindex(six.index), 1e-5), "meta_eval output = the chosen round in recursive_eval output")

ALL = pd.concat(ROWS, ignore_index=True)
ALL["model"] = pd.Categorical(ALL["model"], ORDER, ordered=True)
ALL = ALL.sort_values(["split", "model", "breakdown", "kind"], kind="stable").reset_index(drop=True)
ALL["model"] = ALL["model"].astype(str)
ALL["n"] = ALL["n"].astype(int)

# ---- the same points for every model ------------------------------------------------------------------
for split in ("validation", "test"):
    A = ALL[ALL["split"] == split]
    check((A[A["breakdown"] == "overall"]["n"] == EXPECT[split][1]).all(), "%s: every model has %d scored points" % (split, EXPECT[split][1]))
    for b in ("horizon", "band", "group", "hall"):
        n = A[A["breakdown"] == b].groupby(["kind", "level"])["n"].nunique()
        check((n == 1).all(), "%s: every model has the same points per %s" % (split, b))
    for model in A["model"].unique():
        o = A[(A["model"] == model) & (A["breakdown"] == "overall")].set_index("kind")["mae"]
        for b in ("hall", "horizon"):
            x = A[(A["model"] == model) & (A["breakdown"] == b)]
            if len(x):
                p = pool(x, ["kind"]).set_index("kind")["mae"]
                check(close(p[list(KINDS)], o[list(KINDS)], 2e-5), "%s, %s: overall MAE = pooled by-%s MAE" % (split, model, b))
log("checks passed: %d (origins, Matt's CSVs reproduced, same points for every model, tables consistent)" % N_CHECKS)

# ---- tables -------------------------------------------------------------------------------------------
rep.csv(ALL, "all_results.csv", index=False)
have = ALL.groupby(["model", "split"])["breakdown"].agg(lambda s: ", ".join(b for b in BREAKDOWNS if b in set(s))).unstack("split")
src = ALL.groupby(["model", "split"])["source"].agg(lambda s: "; ".join(dict.fromkeys(s))).unstack("split")
models = pd.DataFrame([{"model": m, "owner": OWNER[m], "what": WHAT[m],
                        "test_row": NOTE.get(("test", m), ""), "validation_row": NOTE.get(("validation", m), ""),
                        "test_tables": have.loc[m].get("test"), "validation_tables": have.loc[m].get("validation"),
                        "test_source": src.loc[m].get("test"), "validation_source": src.loc[m].get("validation")} for m in ORDER]).fillna("")
rep.csv(models, "models.csv", index=False)
rep.csv(cnn_seeds, "cnn_seeds.csv", index=False)
spot = fr[fr["test"] == "next 10 min"].drop(columns="test")
rep.csv(spot, "matt_next_10_min.csv", index=False)

log("\n==== the models ====")
for m in ORDER:
    log("  %-36s [%s] %s" % (m, OWNER[m], WHAT[m]))
    for split in ("test", "validation"):
        if (split, m) in NOTE:
            log("  %-36s   %s row: %s" % ("", split, NOTE[(split, m)]))
        else:
            log("  %-36s   %s row: none (not scored on these days)" % ("", split))

fmt = lambda df: "\n".join("    " + line for line in df.to_string(float_format=lambda v: "%.3f" % v, na_rep="-").splitlines())
hz = lambda h: "%d min" % h if h < 60 else "%g h" % (h / 60)
WIDE = {}
for split in ("test", "validation"):
    A = ALL[ALL["split"] == split]
    present = [m for m in ORDER if m in set(A["model"])]
    log("\n\n==== %s days: %d forecasts, %d scored points per machine type ====" % ((split,) + EXPECT[split]))
    if split == "validation":
        log("    trained on the 309 fit days only; these are the numbers each model's selection looked at, so they are optimistic")
    o = A[A["breakdown"] == "overall"].set_index(["model", "kind"])
    overall = pd.DataFrame({"owner": [OWNER[m] for m in present]}, index=pd.Index(present, name="model"))
    for c in ("mae", "rmse", "bias", "exact", "within1"):
        for k in KINDS:
            overall["%s_%s" % (k, c)] = [o.loc[(m, k), c] for m in present]
        if c == "mae":
            overall["mean_mae"] = overall[["%s_mae" % k for k in KINDS]].mean(axis=1)
            for k in KINDS:
                overall["%s_mae_minus_matt_final" % k] = overall["%s_mae" % k] - overall.loc[FINAL, "%s_mae" % k]
    overall["row"] = [NOTE.get((split, m), "") for m in present]
    rep.csv(overall, "%s_overall.csv" % split)
    WIDE[split] = overall
    log("\n---- overall MAE in machines; minus = lower than Matt's final stacked trees ----")
    log(fmt(overall[["owner", "washers_mae", "dryers_mae", "mean_mae", "washers_mae_minus_matt_final", "dryers_mae_minus_matt_final"]]
            .rename(columns={"washers_mae": "washers", "dryers_mae": "dryers", "mean_mae": "mean",
                             "washers_mae_minus_matt_final": "washers - final", "dryers_mae_minus_matt_final": "dryers - final"})))
    log("\n---- overall, the other measures (bias = predicted - actual; exact / within1 = share of points) ----")
    log(fmt(overall[[c for c in overall.columns if c.split("_")[-1] in ("rmse", "bias", "exact", "within1")]]))

    wide = lambda b, cols: (A[A["breakdown"] == b].pivot(index=["model", "kind"], columns="level", values="mae")
                            .reindex(pd.MultiIndex.from_product([present, KINDS], names=["model", "kind"])).dropna(how="all")[cols]
                            .rename_axis(columns=b))
    h = wide("horizon", [str(x) for x in R.REPORT_H]).rename(columns={str(x): hz(x) for x in R.REPORT_H})
    h["all"] = [o.loc[i, "mae"] for i in h.index]
    band, group = wide("band", R.BAND_NAMES), wide("group", list(GROUPS))
    for name, t, title in (("mae_by_horizon", h, "MAE by horizon (time after the forecast origin)"), ("mae_by_band", band, "MAE by horizon band"),
                           ("mae_by_group", group, "MAE by group of halls (long history: Bousfield, FAR, Orchard Downs)")):
        rep.csv(t, "%s_%s.csv" % (split, name))
        for k in KINDS:
            log("\n---- %s: %s ----" % (k, title))
            log(fmt(t.xs(k, level="kind")))

    x = A[A["breakdown"] == "hall"]
    with_halls = [m for m in present if m in set(x["model"])]
    caps = pd.read_csv(OURS[split][CNN] / "by_hall.csv").set_index(["kind", "name"])["cap"]
    hall = x.pivot(index=["kind", "level"], columns="model", values="mae")[with_halls].rename_axis(index=["kind", "hall"])
    hall.insert(0, "cap", [int(caps[i]) for i in hall.index])
    hall.insert(1, "n", x[x["model"] == FINAL].set_index(["kind", "level"])["n"].reindex(hall.index).to_numpy())
    hall.insert(2, "group", ["long history" if i[1] in LONG else "short history" for i in hall.index])
    hall = hall.reindex(KINDS, level="kind")
    rep.csv(hall, "%s_mae_by_hall.csv" % split)
    WIDE[split + " hall"] = hall
    won = []
    for m in with_halls:
        if m == FINAL or OWNER[m] == "baseline":
            continue
        for k in KINDS:
            t = hall.xs(k, level="kind")
            lower = t[m] < t[FINAL]
            won.append({"model": m, "kind": k, "halls_with_lower_mae_than_matt_final": int(lower.sum()), "halls": len(t),
                        "halls_where_matt_final_is_lower_or_equal": ", ".join(t.index[~lower])})
    won = pd.DataFrame(won)
    rep.csv(won, "%s_halls_vs_matt_final.csv" % split, index=False)
    log("\n---- halls where a model's MAE is lower than Matt's final stacked trees (of 17) ----")
    log(fmt(won.set_index(["model", "kind"])))
    for k in KINDS:
        log("\n---- %s: MAE by hall ----" % k)
        log(fmt(hall.xs(k, level="kind").sort_values("n", ascending=False)))

log("\n\n==== temporal CNN: every seed (the rows above are one seed each) ====")
log(fmt(cnn_seeds.set_index(["split", "run"])))
for split, g in cnn_seeds.groupby("split", sort=False):
    log("    %s: mean of %d seeds: washers %.3f (sd %.3f), dryers %.3f (sd %.3f)"
        % (split, len(g), g["washers"].mean(), g["washers"].std(), g["dryers"].mean(), g["dryers"].std()))

log("\n\n==== not part of the comparison: Matt's next-10-minutes test ====")
log("    every minute of the days, predicting the count now from real data up to 10 minutes ago. None of Joseph's models")
log("    was scored on it, and it is not the 10-minute row of the tables above (those start only on the hour).")
log(fmt(spot[spot["scope"] == "All halls"].pivot(index=["split", "model"], columns="kind", values="mae")[list(KINDS)]))


# ---- charts -------------------------------------------------------------------------------------------
def chart_horizon(split: str):
    A = ALL[(ALL["split"] == split) & (ALL["breakdown"] == "horizon")].assign(h=lambda d: d["level"].astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, k in zip(axes, KINDS):
        for m, (color, dash, _) in LINES.items():
            x = A[(A["model"] == m) & (A["kind"] == k) & (A["h"] <= 720)].sort_values("h")
            ax.plot(x["h"] / 60, x["mae"], color=color, linestyle=dash, linewidth=2, zorder=4 if m == ZERO else 3, label="%s (%s)" % (m, OWNER[m]) if OWNER[m] != "baseline" else m)
        ax.set_ylim(bottom=0)
        ax.set_title(k.capitalize(), loc="left", fontsize=11)
        ax.set_xlabel("hours after the forecast origin")
        ax.set_ylabel("MAE (machines, lower is better)")
        ax.set_xticks(range(0, 13, 2))
        ax.grid(axis="y", color=R.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Rest-of-day forecasts: MAE by horizon, %s days" % split, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9)
    rep.save(fig, "%s_mae_by_horizon.png" % split)


def chart_overall(split: str):
    t = WIDE[split].drop(index=[r for r in ROUNDS if r in WIDE[split].index]).sort_values("mean_mae", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(t) + 1.6))
    y = np.arange(len(t))
    for i, k in enumerate(KINDS):
        bars = ax.barh(y + (0.5 - i) * 0.38, t["%s_mae" % k], 0.38, color=R.KIND_COLORS[k], label=k.capitalize(), edgecolor=R.SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.3f", padding=3, color=R.INK_2, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s\n%s" % (m, {"Joseph": "Joseph", "Matt": "Matt", "baseline": "baseline"}[OWNER[m]]) for m in t.index], fontsize=9)
    ax.set_xlabel("MAE over all horizons (machines, lower is better)")
    ax.set_xlim(0, t[["%s_mae" % k for k in KINDS]].to_numpy().max() * 1.1)
    ax.grid(axis="x", color=R.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Rest-of-day forecasts: overall MAE, %s days" % split, loc="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9)
    rep.save(fig, "%s_overall_mae.png" % split)


def chart_halls(split: str):
    hall = WIDE[split + " hall"]
    shown = [m for m in (TUNED, ZERO, CNN, FINAL) if m in hall.columns]
    order = hall.groupby("hall")[FINAL].mean().sort_values(ascending=False).index
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.52 * len(order) + 2.2), sharey=True)
    dy = np.linspace(0.27, -0.27, len(shown))
    y = np.arange(len(order))
    for ax, k in zip(axes, KINDS):
        t = hall.xs(k, level="kind").reindex(order)
        ax.hlines(y[:-1] + 0.5, 0, 1, transform=ax.get_yaxis_transform(), color=R.GRID, linewidth=0.8, zorder=1)
        for m, d in zip(shown, dy):
            color, _, marker = LINES[m]
            ax.scatter(t[m], y + d, s=34, color=color, marker=marker, edgecolor=R.SURFACE, linewidth=0.8, zorder=3, label="%s (%s)" % (m, OWNER[m]))
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_title(k.capitalize(), loc="left", fontsize=11)
        ax.set_xlabel("MAE over all horizons (machines, lower is better)")
        ax.set_xlim(left=0)
        ax.grid(axis="x", color=R.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    caps = hall["cap"].unstack("kind").reindex(order)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(["%s%s (W %d / D %d)" % (n, "*" if n in LONG else "", caps.loc[n, "washers"], caps.loc[n, "dryers"]) for n in order])
    fig.suptitle("Rest-of-day forecasts: MAE by hall, %s days   (* = the three halls with about 15 months of data)" % split, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9)
    rep.save(fig, "%s_mae_by_hall.png" % split)


log("")
for split in ("test", "validation"):
    chart_horizon(split)
    chart_overall(split)
    chart_halls(split)
rep.close()
