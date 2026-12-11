"""Plan step 3: Chronos-2 checks that need the model to run.

1. The installed model's limits and size.
2. Zero-shot inference time at each candidate context length, on a sample of validation origins.
3. Whether the fine-tuning recipe runs (LoRA, long context, held-out days missing), how much GPU
   memory it needs at each batch size, and how long a step takes.

No test day is touched: origins are validation days, and fine-tuning hides validation and test days.
Run with:  uv run python scripts/step3_chronos_timing.py [zero|tune|all]
"""
import sys
import time
import warnings

import numpy as np
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2 import preprocess

from josephs_stuff import chronos_io as C
from josephs_stuff import data as D
from josephs_stuff.baselines import hold_last
from josephs_stuff.protocol import MAX_STEPS, make_origins, score

warnings.filterwarnings("ignore")
what = sys.argv[1] if len(sys.argv) > 1 else "all"
data = D.load()
# Fail with an out-of-memory error instead of spilling into slow shared memory (WSL does that silently).
torch.cuda.set_per_process_memory_fraction(0.9)
pipeline = Chronos2Pipeline.from_pretrained(C.MODEL_ID, device_map="cuda")
cfg = pipeline.model.chronos_config
print("model: %s, %.1fM parameters" % (C.MODEL_ID, sum(p.numel() for p in pipeline.model.parameters()) / 1e6))
print("limits: context %d steps, input patch %d, output patch %d x up to %d = %d steps, %d quantiles" % (
    cfg.context_length, cfg.input_patch_size, cfg.output_patch_size, cfg.max_output_patches,
    cfg.output_patch_size * cfg.max_output_patches, len(cfg.quantiles)), flush=True)

val = make_origins(data, data.days("validation"))
rng = np.random.default_rng(0)
pick = np.zeros(len(val), dtype=bool)
pick[rng.choice(len(val), 512, replace=False)] = True
sample = val.subset(pick)
N_VAL, N_TEST = len(val), 9997


def gpu_gb():
    return torch.cuda.max_memory_allocated() / 2**30


if what in ("zero", "all"):
    print("\nZero-shot inference on %d sampled validation origins (of %d)" % (len(sample), N_VAL))
    base = score(data, sample, hold_last(data, sample)).overall()
    print("  hold last value on the same sample: washers %.3f, dryers %.3f" % (base["washers"], base["dryers"]))
    for ctx in (144, 1008, 4032, 8192):
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        pred = C.predict(pipeline, data, sample, ctx, batch_size=256)
        took = time.perf_counter() - t
        s = score(data, sample, pred).overall()
        print("  context %4d steps (%5.1f days): %5.1f s, %5.1f origins/s -> validation %4.1f min, test %4.1f min; peak GPU %.1f GB; "
              "sample MAE washers %.3f, dryers %.3f" % (ctx, ctx / 144, took, len(sample) / took, N_VAL / len(sample) * took / 60,
                                                         N_TEST / len(sample) * took / 60, gpu_gb(), s["washers"], s["dryers"]), flush=True)

if what in ("tune", "all"):
    print("\nFine-tuning trial (LoRA, validation and test days hidden)")
    train = preprocess.from_list_of_dicts(C.training_inputs(data, ("validation", "test")), prediction_length=MAX_STEPS,
                                          known_covariates_names=list(C.CALENDAR))
    print("  %d training series; lengths %d to %d steps" % (len(train), min(x["context"].shape[1] for x in train),
                                                           max(x["context"].shape[1] for x in train)))
    steps = 20
    for ctx in (1008, 4032):
        for bs in (64, 128, 256):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            np.random.seed(0)
            t = time.perf_counter()
            try:
                pipeline.fit(inputs=train, prediction_length=MAX_STEPS, finetune_mode="lora", context_length=ctx,
                             learning_rate=1e-5, num_steps=steps, batch_size=bs, output_dir=str(D.PROJECT / "runs" / "chronos_trial"),
                             logging_steps=10, disable_tqdm=True)
                per = (time.perf_counter() - t) / steps
                print("  context %4d, batch %3d series (%2d halls-windows): %.2f s/step -> %4d steps/hour; peak GPU %.1f GB" % (
                    ctx, bs, bs // 4, per, 3600 / per, gpu_gb()), flush=True)
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                print("  context %4d, batch %3d: out of GPU memory" % (ctx, bs), flush=True)

    print("\nEnd-to-end recipe: 300 LoRA steps at context 1008, then forecast the validation sample")
    torch.cuda.empty_cache()
    np.random.seed(0)
    t = time.perf_counter()
    tuned = pipeline.fit(inputs=train, prediction_length=MAX_STEPS, finetune_mode="lora", context_length=1008,
                         learning_rate=1e-5, num_steps=300, batch_size=128, output_dir=str(D.PROJECT / "runs" / "chronos_trial"),
                         logging_steps=50, disable_tqdm=True)
    print("  fine-tuning took %.0f s" % (time.perf_counter() - t))
    for name, p in (("zero-shot", pipeline), ("after 300 steps", tuned)):
        s = score(data, sample, C.predict(p, data, sample, 1008)).overall()
        print("  %-16s sample MAE washers %.3f, dryers %.3f" % (name, s["washers"], s["dryers"]), flush=True)
