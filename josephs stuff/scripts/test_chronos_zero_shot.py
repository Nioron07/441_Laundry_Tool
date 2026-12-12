"""Test-day score for Chronos-2 zero-shot, at the history length chosen on validation days.

This is the one test scoring for this model. Its only setting, the history length (8,192 steps,
about 57 days), was chosen in step 4 on validation days and committed before this was run. The
model is never trained on our data, so there is nothing to refit.

An origin's history is real past data and may include earlier held-out days, as the plan's
shared rules allow. Forecasts are saved under runs/test/.
Run with:  uv run python scripts/test_chronos_zero_shot.py
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

from josephs_stuff import chronos_io as C
from josephs_stuff import data as D
from josephs_stuff.baselines import hold_last, typical_day
from josephs_stuff.protocol import make_origins, score

warnings.filterwarnings("ignore")
CONTEXT = 8192        # chosen in step 4 (step4-zero-shot-results.md)
CHUNK = 1024
EXPECT = {"origins": 9997, "dropped": 25584, "points": 769319, "hold_last": (3.048, 3.332), "typical_day": (2.952, 3.234)}
# Matt's stacked trees on the same test days (recursive_eval.log, meta_eval.log)
MATT_ALL = {"washers": 1.953, "dryers": 1.918}
MATT_HORIZON = {"washers": (0.792, 1.365, 1.564, 1.586, 1.599, 1.744, 2.406),
                "dryers": (0.632, 0.960, 1.330, 1.603, 1.663, 1.791, 2.324)}
MATT_BY_HALL = D.PROJECT.parent / "matts stuff" / "models" / "meta_eval output" / "by_hall.csv"
OUT = D.PROJECT / "runs" / "test"
OUT.mkdir(parents=True, exist_ok=True)

data = D.load()
test = make_origins(data, data.days("test"))

print("CHECKS")
assert len(test) == EXPECT["origins"] and test.n_dropped == EXPECT["dropped"], (len(test), test.n_dropped)
baseline = {"Hold last value": score(data, test, hold_last(data, test)),
            "Typical day": score(data, test, typical_day(data, test, ("fit", "validation")))}
for (name, s), key in zip(baseline.items(), ("hold_last", "typical_day")):
    for i, k in enumerate(D.KINDS):
        assert s.n_points(k) == EXPECT["points"], (name, k, s.n_points(k))
        assert abs(s.mae(k) - EXPECT[key][i]) <= 0.0005, (name, k, s.mae(k))
matt = pd.read_csv(MATT_BY_HALL).set_index(["kind", "hall"])
ours = baseline["Hold last value"].by_hall(data)
for k in D.KINDS:
    for h in ours.index:
        assert int(matt.loc[(k, h), "n"]) == ours.loc[h, "%s_points" % k], (k, h)
print("  origins %d (%d dropped), scored points %d per machine type, both baselines reproduce, "
      "and the scored points per hall equal Matt's: ok" % (len(test), test.n_dropped, EXPECT["points"]), flush=True)

# Fail with an out-of-memory error instead of spilling into slow shared memory (WSL does that silently).
torch.cuda.set_per_process_memory_fraction(0.9)
pipeline = Chronos2Pipeline.from_pretrained(C.MODEL_ID, device_map="cuda")
t = time.perf_counter()
parts = {k: [] for k in D.KINDS}
for a in range(0, len(test), CHUNK):
    mask = np.zeros(len(test), dtype=bool)
    mask[a:a + CHUNK] = True
    p = C.predict(pipeline, data, test.subset(mask), CONTEXT, batch_size=256)
    for k in D.KINDS:
        parts[k].append(p[k])
pred = {k: np.concatenate(v) for k, v in parts.items()}
took = time.perf_counter() - t
np.savez_compressed(OUT / ("chronos_zero_shot_ctx%d.npz" % CONTEXT), hall=test.hall, t0=test.t0,
                    **{k: pred[k].astype(np.float32) for k in D.KINDS})
s = score(data, test, pred)
o = s.overall()

print("\nTEST DAYS, overall MAE in machines (washers / dryers), %d points each; forecasting took %.1f min" % (EXPECT["points"], took / 60))
print("  %-28s %.3f / %.3f" % ("Chronos-2 zero-shot", o["washers"], o["dryers"]))
print("  %-28s %.3f / %.3f" % ("Matt's stacked trees", MATT_ALL["washers"], MATT_ALL["dryers"]))
for name, b in baseline.items():
    print("  %-28s %.3f / %.3f" % (name, b.mae("washers"), b.mae("dryers")))

print("\nBY HORIZON (minutes ahead), washers / dryers")
bh = s.by_horizon()
print("  %-28s" % "" + "".join("%16d" % h for h in bh.index))
print("  %-28s" % "Chronos-2 zero-shot" + "".join("   %5.3f / %5.3f" % wd for wd in zip(bh["washers"], bh["dryers"])))
print("  %-28s" % "Matt's stacked trees" + "".join("   %5.3f / %5.3f" % wd for wd in zip(MATT_HORIZON["washers"], MATT_HORIZON["dryers"])))
for name, b in baseline.items():
    x = b.by_horizon()
    print("  %-28s" % name + "".join("   %5.3f / %5.3f" % wd for wd in zip(x["washers"], x["dryers"])))

print("\nBY HALL, washers / dryers (points per machine type in brackets)")
by = s.by_hall(data)
hl = baseline["Hold last value"].by_hall(data)
wins = {k: 0 for k in D.KINDS}
for h in by.index:
    mw, md = matt.loc[("washers", h), "mae"], matt.loc[("dryers", h), "mae"]
    wins["washers"] += by.loc[h, "washers_mae"] < mw
    wins["dryers"] += by.loc[h, "dryers_mae"] < md
    print("  %2d %-14s (%6d)  chronos %.3f / %.3f   matt %.3f / %.3f   hold last %.3f / %.3f" % (
        h, by.loc[h, "name"], by.loc[h, "washers_points"], by.loc[h, "washers_mae"], by.loc[h, "dryers_mae"], mw, md,
        hl.loc[h, "washers_mae"], hl.loc[h, "dryers_mae"]))
print("  halls where Chronos-2 is ahead of Matt's stacked trees: washers %d of %d, dryers %d of %d" % (
    wins["washers"], len(by), wins["dryers"], len(by)))

print("\nBY GROUP OF HALLS, washers / dryers")
g, gh = s.by_group(), baseline["Hold last value"].by_group()
long = np.isin(matt.index.get_level_values("hall"), D.LONG_HISTORY_HALLS)
masks = {"Bousfield": matt.index.get_level_values("hall") == D.BOUSFIELD, "3 long-history halls": long,
         "14 short-history halls": ~long, "All halls": np.ones(len(matt), dtype=bool)}
for name in g.index:
    m = matt[masks[name]]
    mm = {k: np.average(m.xs(k, level="kind")["mae"], weights=m.xs(k, level="kind")["n"]) for k in D.KINDS}
    print("  %-24s (%6d points)  chronos %.3f / %.3f   matt %.3f / %.3f   hold last %.3f / %.3f" % (
        name, g.loc[name, "washers_points"], g.loc[name, "washers_mae"], g.loc[name, "dryers_mae"], mm["washers"], mm["dryers"],
        gh.loc[name, "washers_mae"], gh.loc[name, "dryers_mae"]))

json.dump({"context_steps": CONTEXT, "washers": o["washers"], "dryers": o["dryers"], "minutes": took / 60},
          open(OUT / "chronos_zero_shot_summary.json", "w"), indent=1)
print("\nsaved forecasts and summary to %s" % OUT)
