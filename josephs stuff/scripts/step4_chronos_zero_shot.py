"""Plan step 4: Chronos-2 zero-shot on every validation origin, at each candidate history length.

The model is not trained. For each history length (1 day, 1 week, 4 weeks, the model's maximum)
it forecasts all validation origins, and the shared scoring function gives the error. The length
with the lowest error (washers and dryers averaged) is the one zero-shot Chronos-2 uses.

No test day is scored. An origin's history is real past data and may include earlier held-out
days, as the plan's shared rules allow.

Forecasts are saved under runs/step4/ so later steps need not recompute them.
Run with:  uv run python scripts/step4_chronos_zero_shot.py
"""
import dataclasses
import json
import time
import warnings

import numpy as np
import torch
from chronos import Chronos2Pipeline

from josephs_stuff import chronos_io as C
from josephs_stuff import data as D
from josephs_stuff.baselines import hold_last, typical_day
from josephs_stuff.protocol import make_origins, score

warnings.filterwarnings("ignore")
CONTEXTS = {144: "1 day", 1008: "1 week", 4032: "4 weeks", 8192: "maximum (about 57 days)"}
EXPECT = {"origins": 6164, "points": 474628, "hold_last": (3.183, 3.460), "typical_day": (2.984, 3.240)}
CHUNK = 1024          # origins per call, to keep the inputs held in memory small
OUT = D.PROJECT / "runs" / "step4"
OUT.mkdir(parents=True, exist_ok=True)


def predict_all(pipeline, data, origins, ctx):
    parts = {k: [] for k in D.KINDS}
    for a in range(0, len(origins), CHUNK):
        mask = np.zeros(len(origins), dtype=bool)
        mask[a:a + CHUNK] = True
        p = C.predict(pipeline, data, origins.subset(mask), ctx, batch_size=256)
        for k in D.KINDS:
            parts[k].append(p[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


data = D.load()
val = make_origins(data, data.days("validation"))

# ---- 1. The origins and the two baselines must match the reference numbers ----
print("CHECKS")
assert len(val) == EXPECT["origins"], len(val)
baseline = {"hold_last": score(data, val, hold_last(data, val)),
            "typical_day": score(data, val, typical_day(data, val, ("fit",)))}
for name, s in baseline.items():
    for i, k in enumerate(D.KINDS):
        assert s.n_points(k) == EXPECT["points"], (name, k, s.n_points(k))
        assert abs(s.mae(k) - EXPECT[name][i]) <= 0.0005, (name, k, s.mae(k))
print("  origins %d, scored points %d per machine type, both baselines reproduce: ok" % (len(val), EXPECT["points"]), flush=True)

# Fail with an out-of-memory error instead of spilling into slow shared memory (WSL does that silently).
torch.cuda.set_per_process_memory_fraction(0.9)
pipeline = Chronos2Pipeline.from_pretrained(C.MODEL_ID, device_map="cuda")

# ---- 2. Leak test: a forecast must not change when the data after its origin changes ----
t0 = np.sort(np.unique(val.t0))[len(np.unique(val.t0)) // 2]
same = val.subset(val.t0 == t0)
scrambled = {}
for k in D.KINDS:
    c = data.counts[k].copy()
    c[:, t0 + 1:] = data.cap[k][:, None] - c[:, t0 + 1:]          # every later value replaced
    scrambled[k] = c
changed = dataclasses.replace(data, counts=scrambled)
a, b = C.predict(pipeline, data, same, 1008), C.predict(pipeline, changed, same, 1008)
leak = max(float(np.abs(a[k] - b[k]).max()) for k in D.KINDS)
moved = max(float(np.abs(score(data, same, a).err[k] - score(changed, same, a).err[k])[np.isfinite(score(data, same, a).err[k])].max())
            for k in D.KINDS)
print("  leak test (%d origins at one time, all later data replaced): largest change in a forecast %.2g machines; "
      "the replaced data does differ (largest change in an error %.0f machines)" % (len(same), leak, moved), flush=True)
assert leak < 1e-4 and moved > 0

# ---- 3. Forecast every validation origin at each history length ----
print("\nRESULTS on validation days (MAE in machines; mean = washers and dryers averaged)")
rows, scores = [], {}
for ctx, label in CONTEXTS.items():
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    pred = predict_all(pipeline, data, val, ctx)
    took = time.perf_counter() - t
    np.savez_compressed(OUT / ("zero_shot_ctx%d.npz" % ctx), hall=val.hall, t0=val.t0,
                        **{k: pred[k].astype(np.float32) for k in D.KINDS})
    s = scores[ctx] = score(data, val, pred)
    o = s.overall()
    rows.append({"context_steps": ctx, "label": label, "washers": o["washers"], "dryers": o["dryers"],
                 "mean": (o["washers"] + o["dryers"]) / 2, "minutes": took / 60,
                 "gpu_gb": torch.cuda.max_memory_allocated() / 2**30})
    print("  %-24s washers %.3f  dryers %.3f  mean %.4f   (%.1f min, peak GPU %.1f GB)" % (
        label, o["washers"], o["dryers"], rows[-1]["mean"], took / 60, rows[-1]["gpu_gb"]), flush=True)
for name, s in baseline.items():
    o = s.overall()
    print("  %-24s washers %.3f  dryers %.3f  mean %.4f" % (name, o["washers"], o["dryers"], (o["washers"] + o["dryers"]) / 2))

best = min(rows, key=lambda r: r["mean"])
print("\nCHOSEN: %s (%d steps), mean %.4f" % (best["label"], best["context_steps"], best["mean"]))

# ---- 4. Breakdowns ----
print("\nBY HORIZON (minutes ahead), washers / dryers")
table = {CONTEXTS[c]: scores[c].by_horizon() for c in CONTEXTS}
table["hold_last"] = baseline["hold_last"].by_horizon()
table["typical_day"] = baseline["typical_day"].by_horizon()
print("  %-24s" % "" + "".join("%14d" % h for h in table["hold_last"].index))
for name, bh in table.items():
    print("  %-24s" % name + "".join("  %5.2f / %5.2f" % (w, d) for w, d in zip(bh["washers"], bh["dryers"])))

print("\nBY GROUP OF HALLS, washers / dryers")
groups = {CONTEXTS[c]: scores[c].by_group() for c in CONTEXTS}
groups["hold_last"] = baseline["hold_last"].by_group()
groups["typical_day"] = baseline["typical_day"].by_group()
names = list(groups["hold_last"].index)
print("  %-24s" % "" + "".join("%26s" % n for n in names))
print("  %-24s" % "origins" + "".join("%26d" % groups["hold_last"].loc[n, "origins"] for n in names))
for name, g in groups.items():
    print("  %-24s" % name + "".join("%26s" % ("%.3f / %.3f" % (g.loc[n, "washers_mae"], g.loc[n, "dryers_mae"])) for n in names))

print("\nBY HALL at the chosen length (%s), next to hold last value" % best["label"])
bh, hl = scores[best["context_steps"]].by_hall(data), baseline["hold_last"].by_hall(data)
for h in bh.index:
    print("  %2d %-16s origins %4d   chronos %.3f / %.3f   hold last %.3f / %.3f" % (
        h, bh.loc[h, "name"], bh.loc[h, "origins"], bh.loc[h, "washers_mae"], bh.loc[h, "dryers_mae"],
        hl.loc[h, "washers_mae"], hl.loc[h, "dryers_mae"]))

json.dump({"rows": rows, "chosen_context_steps": best["context_steps"]}, open(OUT / "zero_shot_summary.json", "w"), indent=1)
print("\nsaved forecasts and summary to %s" % OUT)
