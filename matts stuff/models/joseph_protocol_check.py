"""Make Matt's final-model numbers and Joseph's numbers directly comparable.

1. Rescore: load the data with Joseph's own loader (josephs stuff/src/josephs_stuff/data.py), draw the
   origins with his make_origins, and score final_model.py's saved stacked forecasts
   (final_model output/forecasts_{validation,test}.npz) with his protocol.score. Both baselines are
   scored with his baselines.py on the same origins. Every number is then compared with the CSVs
   final_model.py wrote; they must agree exactly (same origins, same points, same MAE).
2. Compare: put the final model, the earlier stacked model that Joseph's documents currently cite,
   Chronos-2 zero-shot (Joseph's results, transcribed below and checked against his markdown files)
   and the two baselines in one set of tables, on the same days, points and scoring.

Joseph's data folder and matt_day_split.csv are not in the repo, so his loader is pointed at the
v2 CSV in this folder and at final_model output/day_split.csv (written by final_model.py).

Run from matts stuff/models after final_model.py:  python joseph_protocol_check.py
Outputs: final_model output/comparison_with_joseph.md and comparison_with_joseph.csv
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JOE = HERE.parent.parent / "josephs stuff"
OUT = HERE / "final_model output"
sys.path.insert(0, str(JOE / "src"))

from josephs_stuff import data as D                                  # noqa: E402
from josephs_stuff.baselines import hold_last, typical_day           # noqa: E402
from josephs_stuff.protocol import REPORT_HORIZONS, make_origins, score  # noqa: E402

KINDS = D.KINDS
TRAIN_SETS = {"validation": ("fit",), "test": ("fit", "validation")}
EXPECT = {"validation": (6164, 474628), "test": (9997, 769319)}
FINAL = "Stacked trees, final (final_model.py)"
EARLIER = "Stacked trees, earlier (meta_eval.py)"
CHRONOS = "Chronos-2 zero-shot"
MODELS = (FINAL, EARLIER, CHRONOS, "Hold last value", "Typical day")

# ---- Joseph's and the earlier model's numbers, as reported in their files -----------------------
# (washers, dryers). Every pair is checked below to appear verbatim in the cited file.
REPORTED = {
    # josephs stuff/test-results.md (Chronos-2 at 8,192 steps of history; earlier stacked model as cited there)
    ("test", CHRONOS, "All halls", "all"): (1.703, 1.695),
    ("test", EARLIER, "All halls", "all"): (1.953, 1.918),
    **{("test", CHRONOS, "All halls", h): v for h, v in zip(REPORT_HORIZONS, [
        (0.792, 0.655), (1.353, 0.944), (1.502, 1.224), (1.492, 1.530), (1.465, 1.557), (1.457, 1.514), (1.954, 1.908)])},
    **{("test", EARLIER, "All halls", h): v for h, v in zip(REPORT_HORIZONS, [
        (0.792, 0.632), (1.365, 0.960), (1.564, 1.330), (1.586, 1.603), (1.599, 1.663), (1.744, 1.791), (2.406, 2.324)])},
    ("test", CHRONOS, "Bousfield", "all"): (1.467, 1.329),
    ("test", CHRONOS, "3 long-history halls", "all"): (2.015, 1.977),
    ("test", CHRONOS, "14 short-history halls", "all"): (1.183, 1.226),
    ("test", EARLIER, "Bousfield", "all"): (1.747, 1.608),
    ("test", EARLIER, "3 long-history halls", "all"): (2.316, 2.251),
    ("test", EARLIER, "14 short-history halls", "all"): (1.348, 1.362),
    # josephs stuff/step4-zero-shot-results.md (validation days, the chosen maximum history)
    ("validation", CHRONOS, "All halls", "all"): (1.872, 1.845),
    ("validation", CHRONOS, "Bousfield", "all"): (1.500, 1.177),
    ("validation", CHRONOS, "3 long-history halls", "all"): (2.076, 1.973),
    ("validation", CHRONOS, "14 short-history halls", "all"): (1.550, 1.643),
}
SOURCE = {"test": JOE / "test-results.md", "validation": JOE / "step4-zero-shot-results.md"}
# step4-zero-shot-results.md gives validation MAE by horizon to 2 decimals only (row "Maximum")
CHRONOS_VAL_HORIZON_ROW = ("| Maximum | 0.84 / 0.70 | 1.44 / 1.01 | 1.64 / 1.36 | 1.63 / 1.68 | 1.63 / 1.70 "
                           "| 1.66 / 1.72 | 2.16 / 2.07 |")


def chronos_by_hall_test():
    """Chronos-2 zero-shot test MAE per hall, read from Joseph's by-hall table in test-results.md."""
    rows = {}
    for line in SOURCE["test"].read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([\d,]+)\s*\|\s*([\d.]+) / ([\d.]+)\s*\|", line)
        if m:
            rows[int(m.group(1))] = (int(m.group(3).replace(",", "")), float(m.group(4)), float(m.group(5)))
    return rows


def check_reported():
    text = {s: p.read_text(encoding="utf-8") for s, p in SOURCE.items()}
    for (split, model, scope, h), (w, d) in REPORTED.items():
        pair = "%.3f / %.3f" % (w, d)
        found = pair in text[split] or ("%.3f** | **%.3f" % (w, d)) in text[split] or (
            "%.3f | %.3f" % (w, d)) in text[split]
        assert found, "transcription check: %s %s %s %s %s not found in %s" % (split, model, scope, h, pair, SOURCE[split].name)
    assert CHRONOS_VAL_HORIZON_ROW in text["validation"], "Chronos-2 validation by-horizon row not found"


# ---- 1. rescore with Joseph's code ---------------------------------------------------------------
D.V2_CSV = HERE / "machine_counts_per_minute_v2.csv"
D.SPLIT_CSV = OUT / "day_split.csv"
for p in (D.V2_CSV, D.SPLIT_CSV, OUT / "forecasts_test.npz", OUT / "forecasts_validation.npz"):
    if not p.exists():
        sys.exit("missing %s: run final_model.py (full training) first" % p)
data = D.load(use_cache=False)
print("Joseph's loader: %d halls, %d days; fit %d / validation %d / test %d" % (
    len(data.halls), data.n_days, len(data.days("fit")), len(data.days("validation")), len(data.days("test"))))

check_reported()
print("transcribed Joseph numbers: all %d pairs found verbatim in his result files" % len(REPORTED))

mine = {"validation": {"metrics": pd.read_csv(OUT / "validation_metrics.csv"),
                       "group": pd.read_csv(OUT / "validation_by_group.csv"),
                       "hall": pd.read_csv(OUT / "validation_by_hall.csv")},
        "test": {"metrics": pd.read_csv(OUT / "test_metrics.csv"),
                 "group": pd.read_csv(OUT / "test_by_group.csv"),
                 "hall": pd.read_csv(OUT / "test_by_hall.csv")}}
MY_NAME = {FINAL: "Stacked model", "Hold last value": "Hold last value", "Typical day": "Typical day"}

rows, diffs, scores = [], [], {}
for split in ("validation", "test"):
    O = make_origins(data, data.days(split))
    z = np.load(OUT / ("forecasts_%s.npz" % split))
    assert len(O) == EXPECT[split][0], (split, len(O))
    assert np.array_equal(z["hall"], O.hall) and np.array_equal(z["t0"], O.t0), \
        "%s: saved forecast origins differ from Joseph's make_origins" % split
    S = {FINAL: score(data, O, {k: z[k] for k in KINDS}),
         "Hold last value": score(data, O, hold_last(data, O)),
         "Typical day": score(data, O, typical_day(data, O, TRAIN_SETS[split]))}
    scores[split] = (O, S)
    m, g, hl = mine[split]["metrics"], mine[split]["group"], mine[split]["hall"]
    for model, s in S.items():
        meth = MY_NAME[model]
        for k in KINDS:
            assert s.n_points(k) == EXPECT[split][1], (split, model, k, s.n_points(k))
            f = m[(m["test"] == "forecast") & (m["method"] == meth) & (m["kind"] == k)]
            bh, bg, bha = s.by_horizon(), s.by_group(), s.by_hall(data)
            pairs = [("all halls, all horizons", s.mae(k),
                      f[(f["scope"] == "All halls") & (f["horizon"] == "all")]["mae"].iloc[0])]
            pairs += [("all halls, %d min" % h, bh.loc[h, k],
                       f[(f["scope"] == "All halls") & (f["horizon"] == str(h))]["mae"].iloc[0]) for h in REPORT_HORIZONS]
            bous = O.hall == D.BOUSFIELD
            for h in REPORT_HORIZONS:
                e = s.err[k][bous][:, h // D.STEP - 1]
                pairs.append(("Bousfield, %d min" % h, float(np.nanmean(e)),
                              f[(f["scope"] == "Bousfield") & (f["horizon"] == str(h))]["mae"].iloc[0]))
            for grp in bg.index:
                x = g[(g["method"] == meth) & (g["kind"] == k) & (g["group"] == grp)]
                pairs.append(("group %s" % grp, bg.loc[grp, "%s_mae" % k], x["mae"].iloc[0]))
                assert int(x["n"].iloc[0]) == bg.loc[grp, "%s_points" % k], (split, model, k, grp)
            for h in bha.index:
                x = hl[(hl["method"] == meth) & (hl["kind"] == k) & (hl["hall"] == h)]
                pairs.append(("hall %d" % h, bha.loc[h, "%s_mae" % k], x["mae"].iloc[0]))
                assert int(x["n"].iloc[0]) == bha.loc[h, "%s_points" % k], (split, model, k, h)
            for what, joe, me in pairs:
                diffs.append({"split": split, "model": model, "kind": k, "what": what, "joseph_score": joe,
                              "final_model_csv": me, "diff": abs(joe - me)})

            # long comparison rows from Joseph's scoring
            for grp in bg.index:
                rows.append({"split": split, "model": model, "scope": grp, "horizon": "all", "kind": k,
                             "mae": bg.loc[grp, "%s_mae" % k], "points": int(bg.loc[grp, "%s_points" % k]),
                             "source": "rescored here with josephs_stuff.protocol.score"})
            for scope, mask in (("All halls", np.ones(len(O), bool)), ("Bousfield", O.hall == D.BOUSFIELD)):
                for h in REPORT_HORIZONS:
                    e = s.err[k][mask][:, h // D.STEP - 1]
                    rows.append({"split": split, "model": model, "scope": scope, "horizon": h, "kind": k,
                                 "mae": float(np.nanmean(e)), "points": int(np.isfinite(e).sum()),
                                 "source": "rescored here with josephs_stuff.protocol.score"})
            for h in bha.index:
                rows.append({"split": split, "model": model, "scope": "hall %d %s" % (h, data.hall_names[int(h)]),
                             "horizon": "all", "kind": k, "mae": bha.loc[h, "%s_mae" % k],
                             "points": int(bha.loc[h, "%s_points" % k]),
                             "source": "rescored here with josephs_stuff.protocol.score"})

diffs = pd.DataFrame(diffs)
worst = diffs["diff"].max()
print("rescored with Joseph's protocol.score: %d numbers compared with final_model.py's CSVs, largest difference %.2g"
      % (len(diffs), worst))
assert worst < 1e-9, diffs.sort_values("diff").tail(10)

for (split, model, scope, h), (w, d) in REPORTED.items():
    for k, v in zip(KINDS, (w, d)):
        rows.append({"split": split, "model": model, "scope": scope, "horizon": h, "kind": k, "mae": v,
                     "points": np.nan, "source": "reported in josephs stuff/%s" % SOURCE[split].name})
for h, cell in zip(REPORT_HORIZONS, CHRONOS_VAL_HORIZON_ROW.strip("| ").split(" | ")[1:]):
    for k, v in zip(KINDS, cell.split(" / ")):
        rows.append({"split": "validation", "model": CHRONOS, "scope": "All halls", "horizon": h, "kind": k,
                     "mae": float(v), "points": np.nan,
                     "source": "reported in josephs stuff/step4-zero-shot-results.md (2 decimals)"})
for h, (n, w, d) in chronos_by_hall_test().items():
    for k, v in zip(KINDS, (w, d)):
        rows.append({"split": "test", "model": CHRONOS, "scope": "hall %d %s" % (h, data.hall_names[h]), "horizon": "all",
                     "kind": k, "mae": v, "points": n, "source": "reported in josephs stuff/test-results.md"})
C = pd.DataFrame(rows)
C["horizon"] = C["horizon"].astype(str)
C.to_csv(OUT / "comparison_with_joseph.csv", index=False)


# ---- 2. comparison tables -------------------------------------------------------------------------
def get(split, model, scope, h="all"):
    x = C[(C["split"] == split) & (C["model"] == model) & (C["scope"] == scope) & (C["horizon"] == str(h))]
    if x.empty:
        return "n/a"
    v = x.set_index("kind")["mae"]
    fmt = "%.2f / %.2f" if x["source"].str.contains("2 decimals").any() else "%.3f / %.3f"
    return fmt % (v["washers"], v["dryers"])


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return out


GROUPS = ("All halls", "Bousfield", "3 long-history halls", "14 short-history halls")
md = ["# Final stacked model vs Joseph's models: comparable metrics", "",
      "Every number is MAE in machines, washers / dryers, on Joseph's split (fit 309 / validation 55 / test 91 days) "
      "and his rest-of-day protocol: hourly origins 00:00-22:00 with 80 minutes of history, 10-minute steps to 23:50, "
      "predictions clipped to [0, capacity] and rounded, MAE pooled over every scored point. Groups overlap "
      "(Bousfield is one of the 3 long-history halls), as in Joseph's tables.", "",
      "**How this was checked.** The final model's saved forecasts were rescored with Joseph's own loader, origins and "
      "`protocol.score`, and the baselines with his `baselines.py`. All %d numbers (overall, 7 horizons, Bousfield by "
      "horizon, 4 groups, 17 halls; validation and test; final model and both baselines) agree with final_model.py's "
      "CSVs to within %.0e, with identical origin and point counts (6,164 / 474,628 validation; 9,997 / 769,319 test). "
      "Joseph's numbers are taken from his result files; each one was checked to appear there verbatim." % (len(diffs), max(worst, 1e-16)),
      ""]

for split in ("test", "validation"):
    models = [mm for mm in MODELS if not (split == "validation" and mm == EARLIER)]
    md += ["## %s days, by group of halls" % split.capitalize(), ""]
    md += table(["Model"] + list(GROUPS), [[mm] + [get(split, mm, g) for g in GROUPS] for mm in models])
    md += [""]
    md += ["## %s days, all halls, by horizon (minutes ahead)" % split.capitalize(), ""]
    md += table(["Model"] + [str(h) for h in REPORT_HORIZONS],
                [[mm] + [get(split, mm, "All halls", h) for h in REPORT_HORIZONS] for mm in models])
    if split == "validation":
        md += ["", "Chronos-2's validation by-horizon figures are reported to 2 decimals in Joseph's file."]
    md += [""]

md += ["## Bousfield by horizon (the SARIMA comparison)", ""]
for split in ("test", "validation"):
    md += ["%s days. Chronos-2's Bousfield by-horizon numbers are not in Joseph's files yet." % split.capitalize(), ""]
    md += table(["Model", "All"] + [str(h) for h in REPORT_HORIZONS],
                [[mm, get(split, mm, "Bousfield")] + [get(split, mm, "Bousfield", h) for h in REPORT_HORIZONS]
                 for mm in (FINAL, "Hold last value", "Typical day")])
    md += [""]

hall_scopes = [s for s in C[(C["split"] == "test") & (C["model"] == FINAL)]["scope"].unique() if s.startswith("hall ")]
md += ["## Test days, by hall", ""]
body = []
wins = {k: 0 for k in KINDS}
for sc in hall_scopes:
    f = C[(C["split"] == "test") & (C["model"] == FINAL) & (C["scope"] == sc)].set_index("kind")
    c = C[(C["split"] == "test") & (C["model"] == CHRONOS) & (C["scope"] == sc)].set_index("kind")
    for k in KINDS:
        wins[k] += bool(len(c)) and c.loc[k, "mae"] < f.loc[k, "mae"]
    body.append([sc.split(" ", 2)[1], sc.split(" ", 2)[2], "{:,}".format(int(f.loc["washers", "points"])),
                 get("test", FINAL, sc), get("test", CHRONOS, sc), get("test", "Hold last value", sc)])
md += table(["Code", "Hall", "Points", FINAL, CHRONOS, "Hold last value"], body)
md += ["", "Chronos-2 zero-shot is ahead of the final stacked model in %d of %d halls for washers and %d of %d for "
       "dryers." % (wins["washers"], len(hall_scopes), wins["dryers"], len(hall_scopes)), ""]

md += ["## What is and is not comparable", "",
       "- **Comparable:** every row above uses the same days, origins, scored points, clipping, rounding and pooling. "
       "The final model's numbers come out identical under Joseph's scoring code.",
       "- **Which stacked-tree numbers to cite:** the final model (final_model.py) chooses everything on Joseph's 55 "
       "validation days and is refit on all 364 training days, as Joseph's rules require for every model. The earlier "
       "numbers (1.953 / 1.918, from meta_eval.py) came from a model that chose its meta iteration on a different set "
       "of 72 training days. Both are honest test scores, but only the final model follows the shared selection rule, "
       "and only it has validation-day numbers to set beside Joseph's validation results.",
       "- **Validation numbers are comparable too:** the final model's validation row comes from the models trained on "
       "the 309 fit days only, with the typical-day profile from fit days, which matches how Joseph's models are chosen.",
       "- **History seen differs by model, by design:** the stacked trees see 80 minutes plus a typical-day profile "
       "from training days; Chronos-2 zero-shot sees up to 8,192 steps (about 57 days) of real history, which can "
       "include earlier held-out days.",
       "- **One-step (spot) prediction:** only the stacked trees were scored on it (final_model output/test_spot.csv); "
       "Joseph's plan skips it. The closest shared number is the 10-minute column of the forecast tables, which uses "
       "hourly origins only.",
       "- **Bousfield washers** have a five-week data gap (about Aug 24 - Sep 27, 2026) that affects every model's "
       "Bousfield washer results.", ""]

(OUT / "comparison_with_joseph.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
print("\nwrote %s and comparison_with_joseph.csv" % (OUT / "comparison_with_joseph.md"))
