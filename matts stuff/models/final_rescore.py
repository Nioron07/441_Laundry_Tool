"""Final rescore: random forest, XGBoost and the final stacked model on both tests, scored identically.

Models (one per machine type)
  Random forest    XGBoost random forest with the settings tuned in grid_rf_depth10.py: 100 parallel
                   trees, depth 10, 50% of inputs per split, 10% (washers) / 30% (dryers) of rows per
                   tree, min_child_weight 1, squared error on the fraction free, hall as a number.
                   Retrained here on the same inputs as the XGBoost model (calendar, hall, both machine
                   types 10/30/60/90 minutes ago); the original forest only saw data 30+ minutes old,
                   which cannot do a fair next-10-minutes prediction.
  XGBoost          the MAE-tuned gradient boosting from grid_gb_mae.py (blend_gb.py's general
                   regressor): reg:absoluteerror, capacity weights, hall as a category. Test uses the
                   saved model (blend_gb output/models).
  Stacked (final)  final_model.py's saved models (final_model output/models).

Tests (91 held-out test days; same scoring for every model: predictions converted to machines,
clipped to [0, capacity], rounded; MAE pooled over every scored point)
  next 10 min   every minute of every test day (626,260 rows): the count now, from real data up
                to 10 minutes ago
  forecast      Joseph's rest-of-day protocol: origins every hour 00:00-22:00 with 80 minutes of real
                history, 10-minute steps to 23:50, each model feeding back its own predictions
                (9,997 origins, 769,319 scored points per machine type)

Validation (55 validation days): random forest and XGBoost are retrained on the 309 fit days only and
scored the same way. The stacked model's validation numbers are read from final_model output: they
come from its selection models, which were also trained on the fit days only.

Baselines on the same rows: "10 minutes ago" / hold last value, and typical day (Joseph's definition).

Run from matts stuff/models:  python final_rescore.py   (--smoke for a fast check on a sample)
Outputs: final_rescore output/ (rescore.log, results.csv, by_horizon.csv, final_rescore.md)
"""
import json
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBRegressor

from recursion import make_origins, recurse
from stack_features import KINDS, NEW_FEATURES, OLD_FEATURES, Data, Typical, ftypes, matrix, predict

warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix")
warnings.filterwarnings("ignore", message=r".*mismatched devices")

SMOKE = "--smoke" in sys.argv
DEVICE = "cuda"
SEED = 42
REPORT_H = (10, 30, 60, 120, 180, 360, 720)
LONG_HISTORY = ("Bousfield", "FAR", "Orchard Downs")
RF, GB, ST = "Random forest", "XGBoost", "Stacked XGBoost (final)"
HOLD, TYP = "Hold last value / 10 minutes ago", "Typical day"
MODELS = (RF, GB, ST)
OUT_DIR = "final_rescore smoke output" if SMOKE else "final_rescore output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "rescore.log"), "w", encoding="utf-8", buffering=1)
T0 = time.perf_counter()


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


def elapsed():
    return "%.1f min" % ((time.perf_counter() - T0) / 60)


# ---- settings of the three models ------------------------------------------------------------
RF_PARAMS = {k: dict(n_estimators=1, learning_rate=1.0, reg_lambda=1e-5, max_depth=10, num_parallel_tree=100,
                     colsample_bynode=0.5, min_child_weight=1, subsample=s)
             for k, s in (("washers", 0.1), ("dryers", 0.3))}          # grid_rf_depth10 output
with open(os.path.join("grid_gb_mae output", "best_params.json"), encoding="utf-8") as f:
    GB_PARAMS = json.load(f)
FINAL_DIR = os.path.join("final_model output", "models")
with open(os.path.join(FINAL_DIR, "final_config.json"), encoding="utf-8") as f:
    FINAL_CFG = json.load(f)
META = FINAL_CFG["meta_features"]


def to_machines(pred, cap):
    return np.round(np.clip(pred, 0, cap))


def load_booster(path):
    b = xgb.Booster()
    b.load_model(path)
    b.set_param({"device": DEVICE})
    return b


def train_forest(kind, idx):
    m = XGBRegressor(tree_method="hist", device=DEVICE, n_jobs=-1, random_state=SEED, **RF_PARAMS[kind])
    m.fit(data.X(idx, OLD_FEATURES), data.frac[kind][idx])
    return m.get_booster()


def train_xgboost(kind, idx):
    p = dict(GB_PARAMS[kind])
    m = XGBRegressor(n_estimators=p.pop("n_estimators"), tree_method="hist", device=DEVICE, n_jobs=-1,
                     random_state=SEED, objective="reg:absoluteerror", eval_metric="mae", enable_categorical=True,
                     feature_types=ftypes(OLD_FEATURES), **p)
    m.fit(data.X(idx, OLD_FEATURES), data.frac[kind][idx], sample_weight=data.capk[kind][idx])
    return m.get_booster()


def frac_fn(booster, categorical):
    """Fraction-free predictor on an OLD_FEATURES matrix (hall as a category or as a number)."""
    if categorical:
        return lambda X: predict(booster, X, OLD_FEATURES)
    return lambda X: booster.predict(xgb.DMatrix(X))


# ---- the stacked model (same code path as final_model.py) --------------------------------------
def meta_X(src, kind):
    return matrix({n: src["%s_%s" % (kind, n)] if "%s_%s" % (kind, n) in src else src[n] for n in META}, META)


def base_preds(models, X, src, cap_of, typical_frac):
    for k in KINDS:
        cap = cap_of[k]
        src["%s_gen" % k] = np.clip(predict(models[k]["general"], X, NEW_FEATURES), 0, 1) * cap
        src["%s_busy" % k] = np.clip(predict(models[k]["busy"], X, NEW_FEATURES), 0, 1) * cap
        src["%s_typ" % k] = typical_frac[k] * cap
    return src


def stacked_step(models, metas):
    def step(feats, ctx):
        X = matrix(feats, NEW_FEATURES)
        extra = base_preds(models, X, {}, {k: ctx["%s_cap" % k] for k in KINDS},
                           {k: feats["%s_typical" % k] for k in KINDS})
        src = {**ctx, **extra}
        return {k: predict(metas[k], meta_X(src, k), META, base_margin=extra["%s_gen" % k]) for k in KINDS}, {}
    return step


def stacked_spot(models, metas, idx, typical):
    X = data.X(idx, NEW_FEATURES, typical)
    col = {c: X[:, i] for i, c in enumerate(NEW_FEATURES)}
    hall, tmin = data.hall[idx], data.abs_min[idx]
    cap_of = {k: data.capk[k][idx] for k in KINDS}
    src = {"horizon": np.full(len(idx), 10, np.float32), "hour": col["hour"], "day_of_week": col["day_of_week"],
           "hall": col["hall"]}
    base_preds(models, X, src, cap_of, {k: col["%s_typical" % k] for k in KINDS})
    for k in KINDS:
        lag10, lag30 = col["%s_available_fraction_10m_ago" % k], col["%s_available_fraction_30m_ago" % k]
        src["%s_cap" % k] = cap_of[k]
        src["%s_origin_count" % k] = np.round(lag10 * cap_of[k])
        src["%s_origin_dev" % k] = lag10 - typical.at(k, hall, tmin - 10)
        src["%s_origin_trend" % k] = lag10 - lag30
    return {k: to_machines(predict(metas[k], meta_X(src, k), META, base_margin=src["%s_gen" % k]), cap_of[k])
            for k in KINDS}


def frac_step(fns):
    def step(feats, ctx):
        X = matrix(feats, OLD_FEATURES)
        return {k: np.clip(fns[k](X), 0, 1) * ctx["%s_cap" % k] for k in KINDS}, {}
    return step


class MedianTypical:
    """Joseph's typical-day baseline: rounded median count per hall, weekday and hour over the given
    rows; cells without rows fall back to the hall's rounded median."""

    def __init__(self, rows):
        h, m = data.hall[rows], data.abs_min[rows]
        self.table = {}
        for k in KINDS:
            df = pd.DataFrame({"h": h, "w": (m // 1440 + 3) % 7, "hr": (m // 60) % 24, "c": data.counts[k][rows]})
            t = np.full((data.n_halls, 7, 24), np.nan)
            med = df.groupby(["h", "w", "hr"])["c"].median()
            t[tuple(np.array(med.index.tolist()).T)] = np.round(med.to_numpy())
            for hh, v in np.round(df.groupby("h")["c"].median()).items():
                t[hh][np.isnan(t[hh])] = v
            self.table[k] = t

    def at(self, kind, hall, weekday, hour):
        return self.table[kind][np.asarray(hall, int), np.asarray(weekday, int), np.asarray(hour, int)]


# ---- metrics -----------------------------------------------------------------------------------
def summary(err):
    err = np.asarray(err, dtype=np.float64)
    a = np.abs(err)
    return {"n": len(err), "mae": a.mean(), "rmse": np.sqrt((err ** 2).mean()), "bias": err.mean(),
            "exact": (a == 0).mean(), "within1": (a <= 1).mean()}


def groups(hall):
    long = np.isin(hall, LONG_CODES)
    return {"All halls": np.ones(len(hall), bool), "3 long-history halls": long, "14 short-history halls": ~long}


rows, horizon_rows = [], []


def record(split, test, model, kind, hall, err, horizon=None):
    for scope, m in groups(hall).items():
        rows.append({"split": split, "test": test, "model": model, "kind": kind, "scope": scope,
                     "source": "final_rescore.py", **summary(err[m])})
    if horizon is not None:
        for h in np.unique(horizon):
            horizon_rows.append({"split": split, "model": model, "kind": kind, "horizon": int(h),
                                 **summary(err[horizon == h])})


def score_forecast(split, model, r, median_typ=None):
    for k in KINDS:
        act, cap = r["%s_actual" % k], r["%s_cap" % k]
        record(split, "forecast", model, k, r["hall"], r["%s_feed" % k] - act, r["horizon"])
        if median_typ is not None:            # baselines on the same points (once per split)
            record(split, "forecast", HOLD, k, r["hall"], to_machines(r["%s_origin_count" % k], cap) - act, r["horizon"])
            p = to_machines(median_typ.at(k, r["hall"], r["day_of_week"], r["hour"]), cap)
            record(split, "forecast", TYP, k, r["hall"], p - act, r["horizon"])


def score_spot(split, model, idx, preds, median_typ=None):
    hall = data.hall[idx]
    for k in KINDS:
        act = data.counts[k][idx].astype(np.float64)
        record(split, "next 10 min", model, k, hall, preds[k] - act)
        if median_typ is not None:
            cap = data.capk[k][idx]
            lag10 = data.df["%s_available_fraction_10m_ago" % k].to_numpy()[idx]
            record(split, "next 10 min", HOLD, k, hall, to_machines(np.round(lag10 * cap), cap) - act)
            m = data.abs_min[idx]
            p = to_machines(median_typ.at(k, hall, (m // 1440 + 3) % 7, (m // 60) % 24), cap)
            record(split, "next 10 min", TYP, k, hall, p - act)


def spot_frac(fns, idx):
    X = data.X(idx, OLD_FEATURES)
    return {k: to_machines(np.clip(fns[k](X), 0, 1) * data.capk[k][idx], data.capk[k][idx]) for k in KINDS}


def run_forecast(step, days, typical, label):
    O = make_origins(data, days, typical=typical)
    t = time.perf_counter()
    r = recurse(data, O, step)
    log("    %-26s forecast: %d origins, %d points per machine type (%.0fs)"
        % (label, len(O["hall"]), len(r["horizon"]), time.perf_counter() - t))
    return r, len(O["hall"])


# ---- data ------------------------------------------------------------------------------------
log("==== final rescore started %s%s (device %s) ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                         ", SMOKE TEST" if SMOKE else "", DEVICE))
data = Data(smoke=SMOKE)
LONG_CODES = [int(data.cap.index[data.cap["hall_name"] == n][0]) for n in LONG_HISTORY]
fit_days, val_days = np.unique(data.day_no[data.sub_idx]), np.unique(data.day_no[data.val_idx])
test_days = data.test_days
fit_full = data.train_full[np.isin(data.day_no[data.train_full], fit_days)]
log("split: fit %d / validation %d / test %d days (%s)" % (len(fit_days), len(val_days), len(test_days), elapsed()))
if not SMOKE:
    assert (len(fit_days), len(val_days), len(test_days)) == (309, 55, 91)
counts = {}

# ---- validation: random forest and XGBoost trained on fit days --------------------------------
log("\n==== validation days (models trained on the 309 fit days) ====")
typ_fit, med_fit = Typical(data, fit_full), MedianTypical(fit_full)
vdays = val_days[::10] if SMOKE else val_days
first = True
for name, trainer, cat in ((RF, train_forest, False), (GB, train_xgboost, True)):
    t = time.perf_counter()
    fns = {k: frac_fn(trainer(k, data.sub_idx), cat) for k in KINDS}
    log("  %s trained (%.0fs)" % (name, time.perf_counter() - t))
    r, counts["validation origins"] = run_forecast(frac_step(fns), vdays, typ_fit, name)
    score_forecast("validation", name, r, med_fit if first else None)
    score_spot("validation", name, data.val_idx, spot_frac(fns, data.val_idx), med_fit if first else None)
    counts["validation points"] = len(r["horizon"])
    first = False

# stacked model, validation: from final_model output (selection models, fit days only)
vm = pd.read_csv(os.path.join("final_model output", "validation_metrics.csv"))
vm = vm[vm["method"] == "Stacked model"]
vg = pd.read_csv(os.path.join("final_model output", "validation_by_group.csv"))
vg = vg[vg["method"] == "Stacked model"]
vh = pd.read_csv(os.path.join("final_model output", "validation_by_horizon.csv"))
vh = vh[vh["method"] == "Stacked model"]
src = "final_model output (selection models, trained on fit days)"
for _, x in vg.iterrows():
    rows.append({"split": "validation", "test": "forecast", "model": ST, "kind": x["kind"], "scope": x["group"],
                 "source": src, **{c: x[c] for c in ("n", "mae", "rmse", "bias", "exact", "within1")}})
for _, x in vm[vm["test"] == "spot"].iterrows():
    rows.append({"split": "validation", "test": "next 10 min", "model": ST, "kind": x["kind"], "scope": "All halls",
                 "source": src, **{c: x[c] for c in ("n", "mae", "rmse", "bias", "exact", "within1")}})
for _, x in vh.iterrows():
    horizon_rows.append({"split": "validation", "model": ST, "kind": x["kind"], "horizon": int(x["horizon"]),
                         **{c: x[c] for c in ("n", "mae", "rmse", "bias", "exact", "within1")}})
log("  %s: validation numbers read from final_model output" % ST)

# ---- test: final models -------------------------------------------------------------------------
log("\n==== test days (final models, trained on all 364 training days) ====")
med_all = MedianTypical(data.train_full)
tdays = test_days[::15] if SMOKE else test_days
t = time.perf_counter()
rf_fns = {k: frac_fn(train_forest(k, data.train_idx), False) for k in KINDS}
log("  %s trained on all training days (%.0fs)" % (RF, time.perf_counter() - t))
gb_fns = {k: frac_fn(load_booster(os.path.join("blend_gb output", "models", "%s_general.json" % k)), True)
          for k in KINDS}
st_base = {k: {w: load_booster(os.path.join(FINAL_DIR, "%s_%s.json" % (k, w))) for w in ("general", "busy")}
           for k in KINDS}
st_meta = {k: load_booster(os.path.join(FINAL_DIR, "%s_meta.json" % k)) for k in KINDS}
log("  %s loaded from blend_gb output/models, %s from %s" % (GB, ST, FINAL_DIR))

first = True
for name, step, spot in ((RF, frac_step(rf_fns), lambda: spot_frac(rf_fns, data.test_idx)),
                         (GB, frac_step(gb_fns), lambda: spot_frac(gb_fns, data.test_idx)),
                         (ST, stacked_step(st_base, st_meta),
                          lambda: stacked_spot(st_base, st_meta, data.test_idx, data.typical))):
    r, counts["test origins"] = run_forecast(step, tdays, data.typical, name)
    counts["test points"] = len(r["horizon"])
    score_forecast("test", name, r, med_all if first else None)
    score_spot("test", name, data.test_idx, spot(), med_all if first else None)
    first = False
log("  test scoring done (%s)" % elapsed())

R = pd.DataFrame(rows)
H = pd.DataFrame(horizon_rows)
R.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False)
H.to_csv(os.path.join(OUT_DIR, "by_horizon.csv"), index=False)


def mae(split, test, model, kind, scope="All halls"):
    x = R[(R["split"] == split) & (R["test"] == test) & (R["model"] == model) & (R["kind"] == kind)
          & (R["scope"] == scope)]
    return float(x["mae"].iloc[0]) if len(x) else np.nan


def hmae(split, model, kind, h):
    x = H[(H["split"] == split) & (H["model"] == model) & (H["kind"] == kind) & (H["horizon"] == h)]
    return float(x["mae"].iloc[0]) if len(x) else np.nan


# ---- checks -----------------------------------------------------------------------------------
checks = []


def check(name, got, want, tol):
    checks.append((name, got, want, abs(got - want) <= tol))


if not SMOKE:
    fm = pd.read_csv(os.path.join("final_model output", "test_metrics.csv"))
    fm = fm[(fm["method"] == "Stacked model") & (fm["scope"] == "All halls")]
    check("test origins", counts["test origins"], 9997, 0)
    check("test points per machine type", counts["test points"], 769319, 0)
    check("validation origins", counts["validation origins"], 6164, 0)
    check("validation points per machine type", counts["validation points"], 474628, 0)
    ref = {"washers": dict(hl=3.048, td=2.952, sp=0.767, vhl=3.183, vtd=2.984, gbs=0.7376, gbf=2.669),
           "dryers": dict(hl=3.332, td=3.234, sp=0.694, vhl=3.460, vtd=3.240, gbs=0.5916, gbf=2.857)}
    for k, v in ref.items():
        check("test hold last value, %s" % k, mae("test", "forecast", HOLD, k), v["hl"], 0.0005)
        check("test typical day, %s" % k, mae("test", "forecast", TYP, k), v["td"], 0.0005)
        check("test 10 minutes ago, %s" % k, mae("test", "next 10 min", HOLD, k), v["sp"], 0.0005)
        check("validation hold last value, %s" % k, mae("validation", "forecast", HOLD, k), v["vhl"], 0.0005)
        check("validation typical day, %s" % k, mae("validation", "forecast", TYP, k), v["vtd"], 0.0005)
        check("XGBoost next 10 min = blend_gb.log, %s" % k, mae("test", "next 10 min", GB, k), v["gbs"], 0.0005)
        check("XGBoost forecast = recursive_eval.log, %s" % k, mae("test", "forecast", GB, k), v["gbf"], 0.0005)
        f = fm[fm["kind"] == k]
        check("stacked forecast = final_model, %s" % k, mae("test", "forecast", ST, k),
              float(f[(f["test"] == "forecast") & (f["horizon"] == "all")]["mae"].iloc[0]), 1e-9)
        check("stacked next 10 min = final_model, %s" % k, mae("test", "next 10 min", ST, k),
              float(f[f["test"] == "spot"]["mae"].iloc[0]), 1e-9)
log("\nchecks:")
for n, g, w, ok in checks:
    log("  %-46s %10.4f  expected %10.4f  %s" % (n, g, w, "PASS" if ok else "FAIL"))
log("checks: %d PASS, %d FAIL" % (sum(c[3] for c in checks), sum(not c[3] for c in checks)))


# ---- report -----------------------------------------------------------------------------------
def wd(split, test, model, scope="All halls"):
    w, d = mae(split, test, model, "washers", scope), mae(split, test, model, "dryers", scope)
    return "n/a" if np.isnan(w) else "%.3f / %.3f" % (w, d)


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in body]


bp = FINAL_CFG["base_params"]
HYPER = {
    RF: "100 trees, depth 10, 50%% of inputs per split, %d%% / %d%% of rows per tree, min_child_weight 1" % (
        100 * RF_PARAMS["washers"]["subsample"], 100 * RF_PARAMS["dryers"]["subsample"]),
    GB: "depth %d, lr %g, min_child_weight %d, subsample %g / %g, colsample %g, %d / %d rounds" % (
        GB_PARAMS["washers"]["max_depth"], GB_PARAMS["washers"]["learning_rate"],
        GB_PARAMS["washers"]["min_child_weight"], GB_PARAMS["washers"]["subsample"],
        GB_PARAMS["dryers"]["subsample"], GB_PARAMS["washers"]["colsample_bynode"],
        GB_PARAMS["washers"]["n_estimators"], GB_PARAMS["dryers"]["n_estimators"]),
    ST: "base: depth %d, lr %g, min_child_weight %d; rounds %d / %d (general), %d / %d (busy); "
        "meta iteration %d / %d" % (
            bp["washers"]["max_depth"], bp["washers"]["learning_rate"], bp["washers"]["min_child_weight"],
            FINAL_CFG["base_rounds"]["washers"]["general"], FINAL_CFG["base_rounds"]["dryers"]["general"],
            FINAL_CFG["base_rounds"]["washers"]["busy"], FINAL_CFG["base_rounds"]["dryers"]["busy"],
            FINAL_CFG["meta_iteration"]["washers"], FINAL_CFG["meta_iteration"]["dryers"]),
    HOLD: "none", TYP: "none"}

md = ["# Final rescore: random forest, XGBoost, stacked XGBoost", "",
      "%s. MAE in machines, washers / dryers. Every model is scored on the same rows with the same rule: "
      "predictions converted to machines, clipped to [0, capacity] and rounded; MAE pooled over every scored "
      "point." % datetime.now().strftime("%Y-%m-%d"), "",
      "- **Next 10 min:** every minute of the held-out days, the count now from real data up to 10 minutes ago "
      "(626,260 test rows, 385,920 validation rows).",
      "- **Forecast:** rest of the day from every hourly origin 00:00-22:00, 10-minute steps to 23:50, each model "
      "feeding back its own predictions (Joseph's protocol: 9,997 test origins / 769,319 points; 6,164 validation "
      "origins / 474,628 points).",
      "- **Validation:** random forest and XGBoost retrained on the 309 fit days; the stacked model's validation "
      "figures come from its selection models in final_model.py, also trained on the fit days only. "
      "**Test:** final models trained on all 364 training days.", "",
      "## Summary", ""]
md += table(["Model", "Validation, next 10 min", "Validation, forecast", "Selected hyperparameters",
             "Test, next 10 min", "Test, forecast"],
            [[m, wd("validation", "next 10 min", m), wd("validation", "forecast", m), HYPER[m],
              wd("test", "next 10 min", m), wd("test", "forecast", m)] for m in MODELS + (HOLD, TYP)])
md += ["", "## Test forecast by horizon (minutes ahead)", ""]
md += table(["Model"] + [str(h) for h in REPORT_H],
            [[m] + ["%.3f / %.3f" % (hmae("test", m, "washers", h), hmae("test", m, "dryers", h)) for h in REPORT_H]
             for m in MODELS + (HOLD, TYP)])
md += ["", "## Test, by group of halls (forecast | next 10 min)", ""]
md += table(["Model", "3 long-history halls", "14 short-history halls"],
            [[m] + ["%s \\| %s" % (wd("test", "forecast", m, g), wd("test", "next 10 min", m, g))
                    for g in ("3 long-history halls", "14 short-history halls")] for m in MODELS + (HOLD, TYP)])
md += ["", "## Notes", "",
       "- The random forest uses its tuned settings from grid_rf_depth10.py but is retrained on the same inputs as "
       "the XGBoost model (both machine types 10/30/60/90 minutes ago); the original forest saw only data 30+ "
       "minutes old.",
       "- Random forest and XGBoost settings were chosen by cross-validation over all 364 training days, so their "
       "validation-day scores are slightly optimistic; the stacked model chose its settings on the validation days, "
       "so its validation score is slightly optimistic too. The test scores are the unbiased ones.",
       "- Only the stacked model was built for forecasting; random forest and XGBoost are one-step models fed their "
       "own predictions.", ""]
if checks:
    md += ["## Checks", ""]
    md += table(["Check", "Got", "Expected", "Result"],
                [[n, "%.4f" % g, "%.4f" % w, "PASS" if ok else "FAIL"] for n, g, w, ok in checks])
    md += [""]
with open(os.path.join(OUT_DIR, "final_rescore.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md))
log("")
for line in md:
    log(line)
log("\n==== finished %s (%s) ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), elapsed()))
