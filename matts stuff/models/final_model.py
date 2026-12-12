"""Final model: the stacked recursive forecaster, trained, validated, refit and tested in one script.

Model (per machine type; same recipe as stack_gb.py)
  base models   general + busy XGBoost regressors (reg:absoluteerror on the fraction free,
                every row weighted by its hall's capacity, hall as a category), inputs =
                stack_features.NEW_FEATURES (calendar, hall, 10/30/60/90-minute history of both
                machine types, typical-day value, deviation from it, short-term trend)
  meta-model    XGBoost reg:absoluteerror on the base predictions + horizon, hour, weekday, hall,
                capacity and the real state at the forecast origin; it starts from the general
                model's prediction (base_margin) and learns corrections
  forecasting   recursive, 10-minute steps from an origin to 23:50, feeding back its own
                (clipped, rounded) predictions; the meta-model is trained on rows produced that
                way (DAgger-style iterations, out-of-fold over whole days)

One fixed day split (Joseph's comparison split; drawn by stack_features.Data):
  fit 309 days / validation 55 days / test 91 days (GroupShuffleSplit by date, seed 42)
  * selection uses fit days only for training (including every typical-day table) and the 55
    validation days for every choice: base-model rounds (early stopping), meta iterations
  * the chosen configuration is refit on all 364 training days
  * the test days are scored once, at the end

Tests (protocol of josephs stuff/src/josephs_stuff/protocol.py):
  forecast  rest-of-day: origins every hour 00:00-22:00 with 80 minutes of real history,
            10-minute steps to 23:50; predictions clipped to [0, capacity] and rounded;
            MAE pooled over every scored (origin, step) point
  spot      one-step: every minute of the held-out days, the count 10 minutes ahead of real
            history (meta-model at horizon 10 min)
  baselines hold last value; typical day = rounded median count per hall, weekday and hour over
            the training rows (fit rows during selection), falling back to the hall median

Outputs: final_model output/  (training.log, training_*.csv, validation_*.csv, test_*.csv,
bousfield_table.csv, by_kind_hall_horizon.csv, final_metrics.md, charts, models/, day_split.csv,
forecasts_{validation,test}.npz in the array layout of Joseph's runs/ files)
Groups of halls are Joseph's and overlap: "3 long-history halls" includes Bousfield.
joseph_protocol_check.py rescores the saved forecasts with Joseph's own loader and scoring code.
Usage:  python final_model.py              train + validate + refit + test  (~30 min on the GPU)
        python final_model.py --eval-only  test the saved final models again (report goes to
                                           final_model output/eval_only/)
        python final_model.py --smoke      fast end-to-end check on a sample (numbers meaningless)
        add --cpu to run XGBoost on the CPU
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
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

from recursion import make_origins, recurse
from stack_features import KINDS, NEW_FEATURES, Data, Typical, ftypes, matrix, predict

warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix")
warnings.filterwarnings("ignore", message=r".*mismatched devices")

# ---- settings ------------------------------------------------------------------------------
SMOKE = "--smoke" in sys.argv
EVAL_ONLY = "--eval-only" in sys.argv
DEVICE = "cpu" if "--cpu" in sys.argv else "cuda"
SEED, FOLDS = 42, 5
MAX_ITER, MIN_GAIN = 20, 0.01        # stop once no machine type gains >= 1% validation MAE
MAX_ROUNDS, PATIENCE = 5000, 50
META_ES_SHARE = 0.15                 # share of fit days whose meta rows early-stop the meta-model
META = ["gen", "busy", "typ", "horizon", "hour", "day_of_week", "hall", "cap",
        "origin_count", "origin_dev", "origin_trend"]
META_PARAMS = dict(max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bynode=0.8,
                   min_child_weight=50)
REPORT_H = (10, 30, 60, 120, 180, 360, 720)          # Joseph's reporting horizons (minutes)
BANDS = [(10, 60, "0-1 h"), (70, 180, "1-3 h"), (190, 360, "3-6 h"), (370, 720, "6-12 h"),
         (730, 1440, "12-24 h")]
LONG_HISTORY = ("Bousfield", "FAR", "Orchard Downs")
METHODS = ("Stacked model", "Hold last value", "Typical day")
SPOT_METHODS = ("Stacked model", "General base model", "10 minutes ago", "Typical day")
EXPECTED_SPLIT = (309, 55, 91)
if SMOKE:
    MAX_ROUNDS, MAX_ITER = 60, 2

BASE_DIR = "final_model smoke output" if SMOKE else "final_model output"
MDIR = os.path.join(BASE_DIR, "models")
# --eval-only re-tests the saved models and reports into its own subfolder, so the full
# training-run report (which also has the validation results) is never overwritten
OUT_DIR = os.path.join(BASE_DIR, "eval_only") if EVAL_ONLY else BASE_DIR
os.makedirs(MDIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "eval_only.log" if EVAL_ONLY else "training.log"), "w",
            encoding="utf-8", buffering=1)
T0 = time.perf_counter()


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


def elapsed():
    return "%.1f min" % ((time.perf_counter() - T0) / 60)


with open(os.path.join("grid_gb_mae output", "best_params.json"), encoding="utf-8") as f:
    BASE_PARAMS = {k: {p: v for p, v in d.items() if p != "n_estimators"} for k, d in json.load(f).items()}


# ---- models --------------------------------------------------------------------------------
def base_model(kind, rounds, early_stop=False):
    return XGBRegressor(n_estimators=rounds, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED, objective="reg:absoluteerror", eval_metric="mae",
                        enable_categorical=True, feature_types=ftypes(NEW_FEATURES),
                        early_stopping_rounds=PATIENCE if early_stop else None, **BASE_PARAMS[kind])


def meta_model(rounds, early_stop=False):
    return XGBRegressor(n_estimators=rounds, tree_method="hist", device=DEVICE, n_jobs=-1,
                        random_state=SEED, objective="reg:absoluteerror", eval_metric="mae",
                        enable_categorical=True, feature_types=ftypes(META),
                        early_stopping_rounds=PATIENCE if early_stop else None, **META_PARAMS)


def meta_X(src, kind):
    return matrix({n: src["%s_%s" % (kind, n)] if "%s_%s" % (kind, n) in src else src[n] for n in META}, META)


def to_machines(pred, cap):
    """Shared post-processing (Joseph's protocol): clip to [0, capacity], round."""
    return np.round(np.clip(pred, 0, cap))


def base_preds(models, X, src, cap_of, typical_frac):
    """Fill src with <kind>_gen / _busy / _typ (machines) from the base models."""
    for k in KINDS:
        cap = cap_of[k]
        src["%s_gen" % k] = np.clip(predict(models[k]["general"], X, NEW_FEATURES), 0, 1) * cap
        src["%s_busy" % k] = np.clip(predict(models[k]["busy"], X, NEW_FEATURES), 0, 1) * cap
        src["%s_typ" % k] = typical_frac[k] * cap
    return src


def general_step(models):
    """Recursion step that feeds back the general base model (iteration-1 meta rows)."""
    def step(feats, ctx):
        X = matrix(feats, NEW_FEATURES)
        extra = base_preds(models, X, {}, {k: ctx["%s_cap" % k] for k in KINDS},
                           {k: feats["%s_typical" % k] for k in KINDS})
        return {k: extra["%s_gen" % k].copy() for k in KINDS}, extra
    return step


def stacked_step(models, metas):
    """Recursion step that feeds back the meta-model (metas: kind -> booster)."""
    def step(feats, ctx):
        X = matrix(feats, NEW_FEATURES)
        extra = base_preds(models, X, {}, {k: ctx["%s_cap" % k] for k in KINDS},
                           {k: feats["%s_typical" % k] for k in KINDS})
        src = {**ctx, **extra}
        return {k: predict(metas[k], meta_X(src, k), META, base_margin=extra["%s_gen" % k])
                for k in KINDS}, extra
    return step


# ---- data and split ------------------------------------------------------------------------
log("==== started %s%s%s (device %s) ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                             ", SMOKE TEST" if SMOKE else "", ", EVAL ONLY" if EVAL_ONLY else "",
                                             DEVICE))
data = Data(smoke=SMOKE)
Y = {k: data.frac[k] for k in KINDS}
BUSY = {k: data.df["%s_busy" % k].to_numpy() == 1 for k in KINDS}
fit_days = np.unique(data.day_no[data.sub_idx])
val_days = np.unique(data.day_no[data.val_idx])
train_days, test_days = data.train_days, data.test_days
full_day = data.day_no[data.train_full]
fit_full = data.train_full[np.isin(full_day, fit_days)]          # every fit row (never subsampled)
log("split: fit %d days / validation %d days / test %d days; rows fit %d, validation %d, test %d (%s)"
    % (len(fit_days), len(val_days), len(test_days), len(data.sub_idx), len(data.val_idx), len(data.test_idx),
       elapsed()))
assert not set(fit_days) & set(val_days) and not set(train_days) & set(test_days)
if not SMOKE:
    assert (len(fit_days), len(val_days), len(test_days)) == EXPECTED_SPLIT, "split differs from Joseph's"
HALL_NAME = data.cap["hall_name"].to_dict()
BOUSFIELD = int(data.cap.index[data.cap["hall_name"] == "Bousfield"][0])
LONG_CODES = [int(data.cap.index[data.cap["hall_name"] == n][0]) for n in LONG_HISTORY]
DAY0 = int(data.abs_min.min() // 1440)          # first day of the dataset (Joseph's minute 0 is its midnight)
os.makedirs(OUT_DIR, exist_ok=True)
pd.DataFrame({"date": (np.concatenate([fit_days, val_days, test_days])).astype("datetime64[D]").astype(str),
              "split": ["fit"] * len(fit_days) + ["validation"] * len(val_days) + ["test"] * len(test_days)}
             ).sort_values("date").to_csv(os.path.join(OUT_DIR, "day_split.csv"), index=False)


class MedianTypical:
    """Typical-day baseline as Joseph defines it: rounded median count per hall, weekday, hour
    over the given rows; cells without rows fall back to the hall's rounded median."""

    def __init__(self, rows):
        h, m = data.hall[rows], data.abs_min[rows]
        self.table = {}
        for k in KINDS:
            df = pd.DataFrame({"h": h, "w": (m // 1440 + 3) % 7, "hr": (m // 60) % 24, "c": data.counts[k][rows]})
            t = np.full((data.n_halls, 7, 24), np.nan)
            med = df.groupby(["h", "w", "hr"])["c"].median()
            t[tuple(np.array(med.index.tolist()).T)] = np.round(med.to_numpy())
            hall_med = np.round(df.groupby("h")["c"].median())
            for hh, v in hall_med.items():
                t[hh][np.isnan(t[hh])] = v
            self.table[k] = t

    def at(self, kind, hall, weekday, hour):
        return self.table[kind][np.asarray(hall, int), np.asarray(weekday, int), np.asarray(hour, int)]


# ---- metrics -------------------------------------------------------------------------------
def summary(err):
    err = np.asarray(err, dtype=np.float64)
    a = np.abs(err)
    return {"n": len(err), "mae": a.mean(), "rmse": np.sqrt((err ** 2).mean()), "bias": err.mean(),
            "exact": (a == 0).mean(), "within1": (a <= 1).mean()}


def forecast_eval(models, metas, days, typical, median_typ, label):
    """Rest-of-day forecasts from every hourly origin of `days`. Returns (points frame, origins info)."""
    O = make_origins(data, days, typical=typical)
    t = time.perf_counter()
    r = recurse(data, O, stacked_step(models, metas))
    log("  %s forecast: %d days -> %d origins (%d dropped), %d scored points per machine type (%.0fs)"
        % (label, len(days), len(O["hall"]), O["n_dropped"], len(r["horizon"]), time.perf_counter() - t))
    frames = []
    for k in KINDS:
        cap, act = r["%s_cap" % k], r["%s_actual" % k]
        preds = {"Stacked model": r["%s_feed" % k],
                 "Hold last value": to_machines(r["%s_origin_count" % k], cap),
                 "Typical day": to_machines(median_typ.at(k, r["hall"], r["day_of_week"], r["hour"]), cap)}
        for meth, p in preds.items():
            frames.append(pd.DataFrame({"kind": k, "method": meth, "hall": r["hall"].astype(int),
                                        "horizon": r["horizon"].astype(int), "origin": r["uid"],
                                        "day": r["origin_day"], "actual": act, "pred": p, "err": p - act}))
    P = pd.concat(frames, ignore_index=True)
    P["band"] = pd.cut(P["horizon"], [lo - 1 for lo, _, _ in BANDS] + [BANDS[-1][1]],
                       labels=[b[2] for b in BANDS])
    return P, {"origins": len(O["hall"]), "dropped": O["n_dropped"], "O": O}


def spot_eval(models, metas, idx, typical, median_typ, label):
    """One-step: every row of idx, predicted 10 minutes ahead of real history."""
    t = time.perf_counter()
    X = data.X(idx, NEW_FEATURES, typical)
    col = {c: X[:, i] for i, c in enumerate(NEW_FEATURES)}
    hall, tmin = data.hall[idx], data.abs_min[idx]
    cap_of = {k: data.capk[k][idx] for k in KINDS}
    src = {"horizon": np.full(len(idx), 10, np.float32), "hour": col["hour"], "day_of_week": col["day_of_week"],
           "hall": col["hall"]}
    base_preds(models, X, src, cap_of, {k: col["%s_typical" % k] for k in KINDS})
    frames = []
    for k in KINDS:
        cap = cap_of[k]
        lag10, lag30 = col["%s_available_fraction_10m_ago" % k], col["%s_available_fraction_30m_ago" % k]
        src["%s_cap" % k] = cap
        src["%s_origin_count" % k] = np.round(lag10 * cap)
        src["%s_origin_dev" % k] = lag10 - typical.at(k, hall, tmin - 10)
        src["%s_origin_trend" % k] = lag10 - lag30
    for k in KINDS:
        cap, act = cap_of[k], data.counts[k][idx].astype(np.float32)
        preds = {"Stacked model": to_machines(predict(metas[k], meta_X(src, k), META,
                                                      base_margin=src["%s_gen" % k]), cap),
                 "General base model": to_machines(src["%s_gen" % k], cap),
                 "10 minutes ago": to_machines(src["%s_origin_count" % k], cap),
                 "Typical day": to_machines(median_typ.at(k, hall, col["day_of_week"], col["hour"]), cap)}
        for meth, p in preds.items():
            frames.append(pd.DataFrame({"kind": k, "method": meth, "hall": hall, "err": p - act}))
    log("  %s spot: %d rows (%.0fs)" % (label, len(idx), time.perf_counter() - t))
    return pd.concat(frames, ignore_index=True)


def group_masks(hall):
    """Joseph's groups (protocol.Score.by_group). They overlap: Bousfield is one of the 3 long-history halls."""
    long = np.isin(hall, LONG_CODES)
    return {"Bousfield": hall == BOUSFIELD, "3 long-history halls": long, "14 short-history halls": ~long,
            "All halls": np.ones(len(hall), dtype=bool)}


def by_group(P, split):
    return pd.concat([by_cols(P[m].assign(group=name), ["method", "kind", "group"], split)
                      for name, m in group_masks(P["hall"].to_numpy()).items()], ignore_index=True)


def by_hall(P, split):
    tab = by_cols(P, ["method", "kind", "hall"], split)
    tab.insert(4, "name", tab["hall"].map(HALL_NAME))
    tab["cap"] = [data.cap.loc[h, k] for k, h in zip(tab["kind"], tab["hall"])]
    tab["mae_pct_capacity"] = 100 * tab["mae"] / tab["cap"]
    return tab


def save_forecasts(P, O, path):
    """Stacked-model forecasts in the layout of Joseph's runs/*.npz: hall, t0 (minutes from midnight of the
    first day in the dataset, as josephs_stuff.data), and per kind [n_origins, 143] in machines, NaN where a
    step is not scored. Score them with josephs_stuff.protocol.score (see joseph_protocol_check.py)."""
    out = {"hall": O["hall"].astype(np.int64), "t0": (O["origin"] - DAY0 * 1440).astype(np.int64)}
    for k in KINDS:
        a = np.full((len(O["hall"]), 143), np.nan, dtype=np.float32)
        x = P[(P["method"] == METHODS[0]) & (P["kind"] == k)]
        a[x["origin"].to_numpy(), x["horizon"].to_numpy() // 10 - 1] = x["pred"].to_numpy()
        out[k] = a
    np.savez_compressed(path, **out)


def metric_rows(P, S, split):
    """Long metrics table: split, test, method, kind, scope, horizon, n, mae, rmse, bias, exact, within1."""
    rows = []
    for (meth, k), g in P.groupby(["method", "kind"], sort=False):
        for scope, gg in (("All halls", g), ("Bousfield", g[g["hall"] == BOUSFIELD])):
            rows.append({"split": split, "test": "forecast", "method": meth, "kind": k, "scope": scope,
                         "horizon": "all", **summary(gg["err"])})
            for h in REPORT_H:
                rows.append({"split": split, "test": "forecast", "method": meth, "kind": k, "scope": scope,
                             "horizon": h, **summary(gg.loc[gg["horizon"] == h, "err"])})
    for (meth, k), g in S.groupby(["method", "kind"], sort=False):
        for scope, gg in (("All halls", g), ("Bousfield", g[g["hall"] == BOUSFIELD])):
            rows.append({"split": split, "test": "spot", "method": meth, "kind": k, "scope": scope,
                         "horizon": 10, **summary(gg["err"])})
    return pd.DataFrame(rows)


def by_cols(P, cols, split):
    out = P.groupby(cols, sort=False, observed=True)["err"].apply(lambda e: pd.Series(summary(e))).unstack()
    out = out.reset_index()
    out.insert(0, "split", split)
    return out


# ---- stage 1 + 2: train ----------------------------------------------------------------------
def fit_base(idx, rounds, typical):
    X = data.X(idx, NEW_FEATURES, typical)
    out = {}
    for k in KINDS:
        out[k] = {}
        for which in ("general", "busy"):
            sel = BUSY[k][idx] if which == "busy" else np.ones(len(idx), bool)
            r = idx[sel]
            out[k][which] = base_model(k, rounds[k][which]).fit(
                X[sel], Y[k][r], sample_weight=data.capk[k][r]).get_booster()
    return out


def make_folds(days, rows, full_rows, rounds, uid0):
    """Whole-day folds over `days`: per fold, a typical table and base models without the fold's
    days, and the fold's forecast origins."""
    rng = np.random.default_rng(SEED)
    fold_days = np.array_split(rng.permutation(days), FOLDS)
    if SMOKE:
        fold_days = [d[::12] for d in fold_days]
    folds = []
    for f, fd in enumerate(fold_days):
        typ = Typical(data, full_rows[~np.isin(data.day_no[full_rows], fd)])
        models = fit_base(rows[~np.isin(data.day_no[rows], fd)], rounds, typ)
        O = make_origins(data, fd, typical=typ, uid_offset=uid0 + f * 10 ** 6)
        folds.append({"models": models, "O": O})
        log("    fold %d: %d held-out days, %d origins (%s)" % (f + 1, len(fd), len(O["hall"]), elapsed()))
    return folds


def run_folds(folds, step_factory):
    recs = [recurse(data, fd["O"], step_factory(fd["models"])) for fd in folds if len(fd["O"]["hall"])]
    return {n: np.concatenate([r[n] for r in recs]) for n in recs[0]}


def val_curve(models, metas, O, it_label, step=None):
    r = recurse(data, O, step or stacked_step(models, metas))
    rows = []
    for k in KINDS:
        df = pd.DataFrame({"horizon": r["horizon"].astype(int), "err": r["%s_feed" % k] - r["%s_actual" % k]})
        c = df.groupby("horizon")["err"].agg(mae=lambda e: e.abs().mean(), bias="mean", n="size").reset_index()
        rows.append(c.assign(kind=k, method=it_label))
    return pd.concat(rows, ignore_index=True), r


def overall(c, k):
    x = c[c["kind"] == k]
    return float(np.average(x["mae"], weights=x["n"]))


if not EVAL_ONLY:
    # ---- stage 1a: base-model rounds (fit days -> early stopping on validation days) ----
    log("\n==== stage 1: selection (training on fit days, choices on validation days) ====")
    typ_fit = Typical(data, fit_full)
    Xf, Xv = data.X(data.sub_idx, NEW_FEATURES, typ_fit), data.X(data.val_idx, NEW_FEATURES, typ_fit)
    rounds, sel_base, curves = {}, {}, []
    for k in KINDS:
        rounds[k], sel_base[k] = {}, {}
        for which in ("general", "busy"):
            fs = BUSY[k][data.sub_idx] if which == "busy" else np.ones(len(data.sub_idx), bool)
            vs = BUSY[k][data.val_idx] if which == "busy" else np.ones(len(data.val_idx), bool)
            rf, rv = data.sub_idx[fs], data.val_idx[vs]
            m = base_model(k, MAX_ROUNDS, True).fit(
                Xf[fs], Y[k][rf], sample_weight=data.capk[k][rf],
                eval_set=[(Xf[fs], Y[k][rf]), (Xv[vs], Y[k][rv])],
                sample_weight_eval_set=[data.capk[k][rf], data.capk[k][rv]], verbose=False)
            r = m.best_iteration + 1
            rounds[k][which] = r
            sel_base[k][which] = m.get_booster()[0:r]
            ev = m.evals_result()
            # weighted fraction MAE x mean capacity = MAE in machines
            wf, wv = data.capk[k][rf].mean(), data.capk[k][rv].mean()
            curves.append(pd.DataFrame({"kind": k, "model": which, "round": np.arange(1, len(ev["validation_0"]["mae"]) + 1),
                                        "fit_mae": np.array(ev["validation_0"]["mae"]) * wf,
                                        "validation_mae": np.array(ev["validation_1"]["mae"]) * wv}))
            log("  %s %-7s %4d rounds (%d fit rows, %d validation rows): fit MAE %.3f, validation MAE %.3f "
                "machines per row (one-step, unrounded)"
                % (k, which, r, len(rf), len(rv), curves[-1]["fit_mae"].iloc[r - 1],
                   curves[-1]["validation_mae"].iloc[r - 1]))
    del Xf, Xv
    base_curves = pd.concat(curves, ignore_index=True)
    base_curves.to_csv(os.path.join(OUT_DIR, "training_base_curves.csv"), index=False)
    log("  base rounds chosen (%s)" % elapsed())

    # ---- stage 1b: out-of-fold meta rows over the fit days; meta iterations ----
    log("  out-of-fold folds over the %d fit days:" % len(fit_days))
    folds = make_folds(fit_days, data.sub_idx, fit_full, rounds, 0)
    O_val = make_origins(data, val_days, typical=typ_fit)
    log("  validation origins: %d (%d dropped)" % (len(O_val["hall"]), O_val["n_dropped"]))
    med_fit = MedianTypical(fit_full)

    vc, vr = val_curve(sel_base, None, O_val, "General base model (recursive)", step=general_step(sel_base))
    val_curves = [vc]
    for k in KINDS:              # model-free baselines on the same validation points
        cap, act = vr["%s_cap" % k], vr["%s_actual" % k]
        for name, p in (("Hold last value", to_machines(vr["%s_origin_count" % k], cap)),
                        ("Typical day", to_machines(med_fit.at(k, vr["hall"], vr["day_of_week"], vr["hour"]), cap))):
            df = pd.DataFrame({"horizon": vr["horizon"].astype(int), "err": p - act})
            val_curves.append(df.groupby("horizon")["err"].agg(mae=lambda e: e.abs().mean(), bias="mean", n="size")
                              .reset_index().assign(kind=k, method=name))

    recs, all_recs, sel_metas, meta_rounds, iter_rows = run_folds(folds, general_step), [], [], [], []
    it = 0
    while True:
        it += 1
        all_recs.append(recs)
        agg = {n: np.concatenate([r[n] for r in all_recs]) for n in recs}
        idx = np.arange(len(agg["horizon"]))
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=META_ES_SHARE, random_state=SEED)
                    .split(idx, groups=agg["origin_day"]))
        metas, r_it = {}, {}
        for k in KINDS:
            X, y, g = meta_X(agg, k), agg["%s_actual" % k], agg["%s_gen" % k]
            m = meta_model(MAX_ROUNDS, True).fit(X[a], y[a], base_margin=g[a], eval_set=[(X[b], y[b])],
                                                 base_margin_eval_set=[g[b]], verbose=False)
            r_it[k] = m.best_iteration + 1
            metas[k] = m.get_booster()[0:r_it[k]]
        del agg
        sel_metas.append(metas)
        meta_rounds.append(r_it)
        c, _ = val_curve(sel_base, metas, O_val, "Stacked, iteration %d" % it)
        val_curves.append(c)
        score = {k: overall(c, k) for k in KINDS}
        gains = ({k: (prev_score[k] - score[k]) / prev_score[k] for k in KINDS} if it > 1
                 else {k: np.nan for k in KINDS})
        prev_score = score
        for k in KINDS:
            iter_rows.append({"iteration": it, "kind": k, "meta_rounds": r_it[k], "meta_rows": len(idx),
                              "validation_mae": score[k], "gain_vs_previous": gains[k]})
        log("  iteration %d: %d meta rows, meta rounds %s; validation forecast MAE %s%s (%s)"
            % (it, len(idx), r_it, ", ".join("%s %.4f" % kv for kv in score.items()),
               "" if it == 1 else "; gain " + ", ".join("%s %+.1f%%" % (k, 100 * g) for k, g in gains.items()),
               elapsed()))
        if it > 1 and all(g < MIN_GAIN for g in gains.values()):
            log("  stopping: no machine type improved validation MAE by >= %.0f%%" % (100 * MIN_GAIN))
            break
        if it == MAX_ITER:
            log("  stopping: reached %d iterations" % MAX_ITER)
            break
        recs = run_folds(folds, lambda models: stacked_step(models, metas))
    del all_recs, recs
    iters = pd.DataFrame(iter_rows)
    best = {k: int(iters[iters["kind"] == k].sort_values("validation_mae").iloc[0]["iteration"]) for k in KINDS}
    iters["chosen"] = [best[k] == i for k, i in zip(iters["kind"], iters["iteration"])]
    iters.to_csv(os.path.join(OUT_DIR, "training_meta_rounds.csv"), index=False)
    val_cur = pd.concat(val_curves, ignore_index=True)
    val_cur.to_csv(os.path.join(OUT_DIR, "training_meta_iterations.csv"), index=False)
    log("  chosen meta iteration: %s (%s)" % (best, elapsed()))

    # validation metrics of the chosen configuration (selection models)
    log("\n  validation metrics, chosen configuration:")
    sel_chosen = {k: sel_metas[best[k] - 1][k] for k in KINDS}
    VP, vinfo = forecast_eval(sel_base, sel_chosen, val_days, typ_fit, med_fit, "validation")
    VS = spot_eval(sel_base, sel_chosen, data.val_idx, typ_fit, med_fit, "validation")
    val_metrics = metric_rows(VP, VS, "validation")
    val_metrics.to_csv(os.path.join(OUT_DIR, "validation_metrics.csv"), index=False)
    val_hhh = by_cols(VP, ["method", "kind", "hall", "horizon"], "validation")
    by_cols(VP, ["method", "kind", "horizon"], "validation").to_csv(
        os.path.join(OUT_DIR, "validation_by_horizon.csv"), index=False)
    by_hall(VP, "validation").to_csv(os.path.join(OUT_DIR, "validation_by_hall.csv"), index=False)
    by_group(VP, "validation").to_csv(os.path.join(OUT_DIR, "validation_by_group.csv"), index=False)
    save_forecasts(VP, vinfo["O"], os.path.join(OUT_DIR, "forecasts_validation.npz"))
    val_points = {k: int(((VP["method"] == METHODS[0]) & (VP["kind"] == k)).sum()) for k in KINDS}

    # ---- stage 2: refit on all 364 training days ----
    log("\n==== stage 2: refit on all %d training days ====" % len(train_days))
    final_base = fit_base(data.train_idx, rounds, data.typical)
    log("  final base models fitted (%s)" % elapsed())
    n_final = max(best.values())
    folds = make_folds(train_days, data.train_idx, data.train_full, rounds, 10 ** 8)
    recs, all_recs, final_iter = run_folds(folds, general_step), [], []
    for i in range(1, n_final + 1):
        all_recs.append(recs)
        agg = {n: np.concatenate([r[n] for r in all_recs]) for n in recs}
        metas = {k: meta_model(meta_rounds[i - 1][k]).fit(meta_X(agg, k), agg["%s_actual" % k],
                                                          base_margin=agg["%s_gen" % k]).get_booster()
                 for k in KINDS}
        final_iter.append(metas)
        log("  refit iteration %d: %d meta rows, rounds %s (%s)" % (i, len(agg["horizon"]), meta_rounds[i - 1], elapsed()))
        del agg
        if i < n_final:
            recs = run_folds(folds, lambda models: stacked_step(models, metas))
    del all_recs, recs, folds
    final_meta = {k: final_iter[best[k] - 1][k] for k in KINDS}

    for name in os.listdir(MDIR):
        os.remove(os.path.join(MDIR, name))
    for k in KINDS:
        final_base[k]["general"].save_model(os.path.join(MDIR, "%s_general.json" % k))
        final_base[k]["busy"].save_model(os.path.join(MDIR, "%s_busy.json" % k))
        final_meta[k].save_model(os.path.join(MDIR, "%s_meta.json" % k))
    with open(os.path.join(MDIR, "final_config.json"), "w", encoding="utf-8") as f:
        json.dump({"split_days": {"fit": len(fit_days), "validation": len(val_days), "test": len(test_days)},
                   "base_features": NEW_FEATURES, "meta_features": META, "meta_base_margin": "gen",
                   "base_params": BASE_PARAMS, "base_rounds": rounds, "meta_params": META_PARAMS,
                   "meta_iteration": best, "meta_rounds_per_iteration": meta_rounds,
                   "trained": datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    log("  models saved to %s (%s)" % (MDIR, elapsed()))
else:
    def load(name):
        path = os.path.join(MDIR, name)
        if not os.path.exists(path):
            sys.exit("missing %s: run final_model.py without --eval-only first" % path)
        b = xgb.Booster()
        b.load_model(path)
        b.set_param({"device": DEVICE})
        return b
    final_base = {k: {"general": load("%s_general.json" % k), "busy": load("%s_busy.json" % k)} for k in KINDS}
    final_meta = {k: load("%s_meta.json" % k) for k in KINDS}
    with open(os.path.join(MDIR, "final_config.json"), encoding="utf-8") as f:
        best = json.load(f)["meta_iteration"]

# ---- stage 3: test (once) ---------------------------------------------------------------------
log("\n==== stage 3: test on the %d held-out days (final models, typical tables from all training days) ===="
    % len(test_days))
med_all = MedianTypical(data.train_full)
tdays = test_days[::15] if SMOKE else test_days
TP, tinfo = forecast_eval(final_base, final_meta, tdays, data.typical, med_all, "test")
TS = spot_eval(final_base, final_meta, data.test_idx, data.typical, med_all, "test")
test_metrics = metric_rows(TP, TS, "test")
test_metrics.to_csv(os.path.join(OUT_DIR, "test_metrics.csv"), index=False)
by_cols(TP, ["method", "kind", "horizon"], "test").to_csv(os.path.join(OUT_DIR, "test_by_horizon.csv"), index=False)
by_hall(TP, "test").to_csv(os.path.join(OUT_DIR, "test_by_hall.csv"), index=False)
grp = by_group(TP, "test")
grp.to_csv(os.path.join(OUT_DIR, "test_by_group.csv"), index=False)
by_cols(TP, ["method", "kind", "band"], "test").to_csv(os.path.join(OUT_DIR, "test_by_band.csv"), index=False)
by_group(TS, "test").to_csv(os.path.join(OUT_DIR, "test_spot.csv"), index=False)
save_forecasts(TP, tinfo["O"], os.path.join(OUT_DIR, "forecasts_test.npz"))

hhh = by_cols(TP, ["method", "kind", "hall", "horizon"], "test")
if not EVAL_ONLY:
    hhh = pd.concat([val_hhh, hhh], ignore_index=True)
hhh.insert(4, "name", hhh["hall"].map(HALL_NAME))
hhh.to_csv(os.path.join(OUT_DIR, "by_kind_hall_horizon.csv"), index=False)

# Bousfield table (both splits when available)
allm = test_metrics if EVAL_ONLY else pd.concat([val_metrics, test_metrics], ignore_index=True)
bf = allm[(allm["scope"] == "Bousfield") & (allm["test"] == "forecast")]
btab = bf.pivot_table(index=["split", "method", "kind"], columns="horizon", values="mae", sort=False)
btab = btab[["all"] + list(REPORT_H)]
btab.columns = ["MAE all"] + ["%d min" % h for h in REPORT_H]
btab.insert(0, "points", bf[bf["horizon"] == "all"].set_index(["split", "method", "kind"])["n"].astype(int))
btab.to_csv(os.path.join(OUT_DIR, "bousfield_table.csv"))


# ---- checks against Joseph's reproduced numbers ------------------------------------------------
def val_of(df, split, test, method, kind, scope="All halls", horizon="all", col="mae"):
    x = df[(df["split"] == split) & (df["test"] == test) & (df["method"] == method) & (df["kind"] == kind)
           & (df["scope"] == scope) & (df["horizon"].astype(str) == str(horizon))]
    return float(x[col].iloc[0])


checks = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    checks.append((name, got, want, ok))


if not SMOKE:
    check("test origins", tinfo["origins"], 9997, 0)
    for k, hl, td, bh, sp in (("washers", 3.048, 2.952, 2.36, 0.767), ("dryers", 3.332, 3.234, 2.28, 0.694)):
        check("test scored points, %s" % k, val_of(test_metrics, "test", "forecast", METHODS[0], k, col="n"), 769319, 0)
        check("test Bousfield points, %s" % k,
              val_of(test_metrics, "test", "forecast", METHODS[0], k, "Bousfield", col="n"), 160506, 0)
        check("test hold last value, %s" % k, val_of(test_metrics, "test", "forecast", "Hold last value", k), hl, 0.0005)
        check("test typical day, %s" % k, val_of(test_metrics, "test", "forecast", "Typical day", k), td, 0.0005)
        check("test Bousfield hold last value, %s" % k,
              val_of(test_metrics, "test", "forecast", "Hold last value", k, "Bousfield"), bh, 0.005)
        check("test spot 10 minutes ago, %s" % k,
              val_of(test_metrics, "test", "spot", "10 minutes ago", k, horizon=10), sp, 0.0005)
    # Joseph's groups (test-results.md): hold last value and point counts per group
    G = grp[(grp["method"] == "Hold last value")].set_index(["group", "kind"])
    for g, n, w, d in (("3 long-history halls", 480646, 3.566, 3.847), ("14 short-history halls", 288673, 2.186, 2.474)):
        check("test %s points" % g, G.loc[(g, "washers"), "n"], n, 0)
        for k, want in (("washers", w), ("dryers", d)):
            check("test %s hold last value, %s" % (g, k), G.loc[(g, k), "mae"], want, 0.0005)
    if not EVAL_ONLY:
        check("validation origins", vinfo["origins"], 6164, 0)
        for k, hl, td in (("washers", 3.183, 2.984), ("dryers", 3.460, 3.240)):
            check("validation scored points, %s" % k, val_points[k], 474628, 0)
            check("validation hold last value, %s" % k,
                  val_of(val_metrics, "validation", "forecast", "Hold last value", k), hl, 0.0005)
            check("validation typical day, %s" % k,
                  val_of(val_metrics, "validation", "forecast", "Typical day", k), td, 0.0005)


# ---- report -----------------------------------------------------------------------------------
def md_table(df, floatfmt="%.3f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(floatfmt % v if isinstance(v, (float, np.floating)) else str(v)
                                       for v in row) + " |")
    return "\n".join(lines)


def main_table(m, split, scope="All halls"):
    rows = []
    for meth in METHODS:
        row = {"Method": meth}
        for k in KINDS:
            row["%s all" % k] = val_of(m, split, "forecast", meth, k, scope)
        for h in REPORT_H:
            row["%d min W / D" % h] = "%.3f / %.3f" % tuple(val_of(m, split, "forecast", meth, k, scope, h) for k in KINDS)
        rows.append(row)
    return pd.DataFrame(rows)


def spot_table(m, split):
    rows = []
    for meth in SPOT_METHODS:
        row = {"Method": meth}
        for k in KINDS:
            for c in ("mae", "rmse", "bias"):
                row["%s %s" % (k, c.upper())] = val_of(m, split, "spot", meth, k, horizon=10, col=c)
        rows.append(row)
    return pd.DataFrame(rows)


md = ["# Final model metrics", "",
      "Stacked recursive forecaster (`final_model.py`), %s. Meta iteration: %s." % (
          datetime.now().strftime("%Y-%m-%d"), ", ".join("%s %d" % kv for kv in best.items())),
      "Split: fit %d / validation %d / test %d days (Joseph's comparison split). MAE in machines; predictions "
      "clipped to [0, capacity] and rounded; forecast MAE pooled over every scored (origin, step) point." % (
          len(fit_days), len(val_days), len(test_days)), ""]
splits = ["test"] if EVAL_ONLY else ["validation", "test"]
for sp in splits:
    md += ["## Rest-of-day forecast, %s days, all halls" % sp, "", md_table(main_table(allm, sp)), ""]
md += ["## Rest-of-day forecast, test days, by group of halls (washers / dryers MAE)", ""]
g = grp.pivot_table(index=["group"], columns=["method", "kind"], values="mae", sort=False)
gt = pd.DataFrame({"Group": g.index, **{m: ["%.3f / %.3f" % (g.loc[i, (m, "washers")], g.loc[i, (m, "dryers")])
                                             for i in g.index] for m in METHODS},
                   "Points": [int(grp[(grp["group"] == i) & (grp["method"] == METHODS[0]) & (grp["kind"] == "washers")]["n"].iloc[0]) for i in g.index]})
md += [md_table(gt), "", "Groups as in Joseph's tables; they overlap (Bousfield is one of the 3 long-history halls).", ""]
for sp in splits:
    md += ["## Bousfield (SARIMA comparison), %s days" % sp, "", md_table(main_table(allm, sp, "Bousfield")), ""]
for sp in splits:
    md += ["## Spot prediction (one step, 10 minutes ahead of real history), %s days" % sp, "",
           md_table(spot_table(allm, sp)), ""]
md += ["Reference: blend_gb.py, the best earlier one-step model, scored 0.738 washers / 0.592 dryers on the "
       "same test rows.", ""]
if checks:
    md += ["## Checks against Joseph's reproduced numbers", "",
           md_table(pd.DataFrame([{"Check": n, "Got": "%g" % round(gv, 4), "Expected": "%g" % w,
                                   "Result": "PASS" if ok else "FAIL"} for n, gv, w, ok in checks])), ""]
md += ["## Caveats", "",
       "- Random days, not a forecast of the future: models train on days after some test days.",
       "- Bousfield's washer data has a five-week gap (about Aug 24 - Sep 27, 2026; every washer shows as free). "
       "It covers 24 fit, 4 validation and 7 test days and affects every model's Bousfield washer results.",
       "- The stacked model sees 80 minutes of history plus a typical-day profile built from training days.", ""]
with open(os.path.join(OUT_DIR, "final_metrics.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md))

log("")
for line in md[4:]:
    log(line)

# ---- charts ------------------------------------------------------------------------------------
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COL = {"Stacked model": "#2a78d6", "Hold last value": "#eb6834", "Typical day": "#1baf7a"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
                     "ytick.labelcolor": INK_2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("saved %s" % path)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def horizon_chart(P, name, title):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for row, k in enumerate(KINDS):
        for col, (metric, label) in enumerate((("mae", "MAE (machines, lower is better)"),
                                               ("bias", "bias (machines, + = too optimistic)"))):
            ax = axes[row, col]
            for meth in METHODS:
                g = P[(P["kind"] == k) & (P["method"] == meth) & (P["horizon"] <= 720)]
                s = g.groupby("horizon")["err"].agg(mae=lambda e: e.abs().mean(), bias="mean")
                ax.plot(s.index / 60, s[metric], color=COL[meth], linewidth=2, label=meth)
            if metric == "bias":
                ax.axhline(0, color=AXIS, linewidth=1)
            else:
                ax.set_ylim(bottom=0)
            style(ax, "%s · %s" % (k.capitalize(), label))
    for ax in axes[1]:
        ax.set_xlabel("hours after the forecast origin")
        ax.set_xticks(range(0, 13, 2))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9)
    save(fig, name)


log("")
horizon_chart(TP, "test_by_horizon.png", "Rest-of-day forecasts on the held-out test days, all halls")
horizon_chart(TP[TP["hall"] == BOUSFIELD], "bousfield_by_horizon.png",
              "Rest-of-day forecasts on the held-out test days, Bousfield (SARIMA comparison hall)")

if not EVAL_ONLY:
    # training curves of the base models (per-round MAE on fit vs validation days)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for i, k in enumerate(KINDS):
        for j, which in enumerate(("general", "busy")):
            ax = axes[i, j]
            c = base_curves[(base_curves["kind"] == k) & (base_curves["model"] == which)]
            ax.plot(c["round"], c["fit_mae"], color="#2a78d6", linewidth=1.8, label="fit days")
            ax.plot(c["round"], c["validation_mae"], color="#eb6834", linewidth=1.8, label="validation days")
            ax.axvline(rounds[k][which], color=AXIS, linestyle=(0, (4, 3)), linewidth=1.2)
            ax.annotate("chosen: %d rounds" % rounds[k][which], (rounds[k][which], ax.get_ylim()[1]),
                        textcoords="offset points", xytext=(4, -12), fontsize=8, color=INK_2)
            style(ax, "%s · %s base model" % (k.capitalize(), which))
            ax.set_ylabel("MAE (machines per row)")
    for ax in axes[1]:
        ax.set_xlabel("boosting round")
    fig.suptitle("Training: base-model error by boosting round (one-step, unrounded)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9)
    save(fig, "training_base_curves.png")

    # validation MAE by horizon per meta iteration (at most 5 series)
    stacked = sorted({m for m in val_cur["method"] if m.startswith("Stacked")}, key=lambda s: int(s.split()[-1]))
    shown = ["General base model (recursive)"] + stacked[-2:] + ["Hold last value", "Typical day"]
    pal = ["#898781", "#e87ba4", "#2a78d6", "#eb6834", "#1baf7a"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, k in zip(axes, KINDS):
        for m, cl in zip(shown, pal):
            c = val_cur[(val_cur["kind"] == k) & (val_cur["method"] == m) & (val_cur["horizon"] <= 720)]
            ax.plot(c["horizon"] / 60, c["mae"], color=cl, linewidth=2, label=m)
        style(ax, "%s · validation MAE (machines); chosen iteration %d" % (k.capitalize(), best[k]))
        ax.set_xlabel("hours after the forecast origin")
        ax.set_xticks(range(0, 13, 2))
        ax.set_ylim(bottom=0)
    fig.suptitle("Training: rest-of-day forecasts on the validation days, by meta iteration", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9)
    save(fig, "validation_by_iteration.png")

# example: a Bousfield test-day forecast from 08:00 (the most variable washer day)
ex = TP[(TP["hall"] == BOUSFIELD) & (TP["method"] == METHODS[0]) & (TP["kind"] == "washers")]
O = tinfo["O"]
start = (O["origin"] // 60 % 24)
morning = set(O["uid"][(start == 8) & (O["hall"] == BOUSFIELD)])
ex = ex[ex["origin"].isin(morning)]
if len(ex):
    u = ex.groupby("origin")["actual"].std().idxmax()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, k in zip(axes, KINDS):
        g = TP[(TP["origin"] == u) & (TP["kind"] == k)]
        a = g[g["method"] == METHODS[0]]
        ax.plot(a["horizon"] / 60, a["actual"], color=INK, linewidth=2, label="Actual")
        for meth in METHODS:
            s = g[g["method"] == meth]
            ax.plot(s["horizon"] / 60, s["pred"], color=COL[meth], linewidth=1.8, label=meth)
        style(ax, "%s free (capacity %d)" % (k.capitalize(), data.cap.loc[BOUSFIELD, k]))
        ax.set_ylim(bottom=0)
        ax.set_ylabel("machines free")
    axes[1].set_xlabel("hours after 08:00")
    day = np.datetime64(int(TP.loc[TP["origin"] == u, "day"].iloc[0]), "D")
    fig.suptitle("Bousfield, test day %s: rest-of-day forecast from 08:00" % day, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9)
    save(fig, "example_forecast_bousfield.png")

log("\nchecks: %d PASS, %d FAIL" % (sum(c[3] for c in checks), sum(not c[3] for c in checks)))
log("==== finished %s (%s) ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), elapsed()))
_log.close()
