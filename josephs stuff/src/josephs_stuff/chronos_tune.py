"""Blocks for fine-tuning Chronos-2 with a hand-written training loop.

The library's own `Chronos2Pipeline.fit` hides its loop inside a HuggingFace Trainer. These are the
pieces `fit` is made of, taken apart so that the loop can be written by hand:

    new_model()             the pretrained model with LoRA adapters attached, ready to train
    trainable(model)        the parameters an optimiser should update (the adapters only)
    training_batches(...)   an endless stream of training batches
    loss(model, batch)      the model's own quantile loss on one batch (a tensor to call .backward() on)
    Validator(...)          check(model) -> rest-of-day MAE on validation days, the shared scoring
    Run(...)                the run's folder: its log, history.csv and the kept checkpoint
    load(path)              a kept checkpoint as a pipeline, for forecasting

Nothing moves between the CPU and the GPU inside the loop. Every hall's series is copied to the
GPU once (about 40 MB). Training windows are drawn and cut there, and validation forecasts are
made, clipped, rounded and scored there. What comes back to the CPU: two numbers per validation
check, one number per recorded loss, and the adapters when a checkpoint is kept.

What `fit` does around these, for reference (chronos-forecasting 2.3.2, transformers 5.27.0):
AdamW (weight decay 0), learning rate falling linearly to 0 over the run with no warm-up,
gradients clipped to norm 1.0, one batch per step. None of that is built in here.
"""
from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import chronos_io as C
from .data import KINDS, PROJECT, STEP, LaundryData
from .protocol import MAX_STEPS, make_origins

RUNS = PROJECT / "runs" / "chronos2_fine_tuned"
# The library's default LoRA settings (Chronos2Pipeline.fit with finetune_mode="lora").
LORA = dict(r=8, lora_alpha=16, target_modules=["self_attention.q", "self_attention.v", "self_attention.k",
                                                "self_attention.o", "output_patch_embedding.output_layer"])
ROWS = len(KINDS) + len(C.CALENDAR)      # series per hall in a batch: washers, dryers, time of day, weekday
DEVICE = "cuda"


# ---- the data, on the GPU ---------------------------------------------------------------------
def _series(data: LaundryData, hide_sets: tuple[str, ...] = ()):
    """[n_codes, 4, n + 144] on the GPU: washers and dryers (fraction free), time of day, weekday,
    on the 10-minute grid, in the row order the library uses. Days in `hide_sets` are missing in
    the two machine rows. The grid runs one forecast length past the data (machine rows missing
    there), so that a forecast from the last evening still has its calendar."""
    import torch
    n = data.grid10(KINDS[0]).shape[1]
    frac = np.full((len(data.cap[KINDS[0]]), ROWS, n + MAX_STEPS + 1), np.nan, dtype=np.float32)
    for i, k in enumerate(KINDS):
        frac[:, i, :n] = data.fraction10(k)
    if hide_sets:
        frac[:, :len(KINDS), :n][:, :, np.isin(data.minute_set(), hide_sets)[::STEP]] = np.nan
    cal = C.calendar(data, np.arange(n + MAX_STEPS + 1) * STEP)
    for i, name in enumerate(C.CALENDAR):
        frac[:, len(KINDS) + i, :] = cal[name]
    return torch.as_tensor(frac, device=DEVICE)


def _windows(series, first, hall, start, context_steps: int) -> dict:
    """One training batch, cut on the GPU, in the form the model's forward call takes.

    hall, start: [W] tensors. Window w uses the hall's series up to grid step start[w] - 1 as the
    context (at most `context_steps` values, missing before the hall's first row) and steps
    start[w] ... start[w] + 142 as the target. Same content as the library's Chronos2Dataset batch.
    """
    import torch
    w = len(hall)
    rows = torch.arange(ROWS, device=DEVICE)[None, :, None]
    past = start[:, None] - context_steps + torch.arange(context_steps, device=DEVICE)[None, :]          # [W, ctx]
    context = series[hall[:, None, None], rows, past.clamp(min=0)[:, None, :]]                           # [W, 4, ctx]
    context = context.masked_fill((past < first[hall][:, None])[:, None, :], float("nan"))
    ahead = start[:, None] + torch.arange(MAX_STEPS, device=DEVICE)[None, :]                             # [W, 143]
    future = series[hall[:, None, None], rows, ahead[:, None, :]]                                        # [W, 4, 143]
    future_target, future_covariates = future.clone(), future.clone()
    future_target[:, len(KINDS):] = float("nan")          # the calendar rows are not targets
    future_covariates[:, :len(KINDS)] = float("nan")      # the machine rows are not known in advance
    return {"context": context.reshape(w * ROWS, context_steps),
            "future_target": future_target.reshape(w * ROWS, MAX_STEPS),
            "future_covariates": future_covariates.reshape(w * ROWS, MAX_STEPS),
            "group_ids": torch.arange(w, device=DEVICE).repeat_interleave(ROWS),
            "num_output_patches": math.ceil(MAX_STEPS / C.pipeline().model_output_patch_size)}


# ---- the blocks ----------------------------------------------------------------------------------
def new_model():
    """A fresh copy of pretrained Chronos-2 with LoRA adapters attached, on the GPU, in training mode.

    Every call starts again from the pretrained weights. Only the adapters are trainable; the
    pretrained weights are frozen.
    """
    from chronos.chronos2 import Chronos2Model
    from peft import LoraConfig, get_peft_model
    base = C.pipeline().model
    model = Chronos2Model(deepcopy(base.config)).to(base.device)
    model.load_state_dict(base.state_dict())
    model = get_peft_model(model, LoraConfig(**LORA))
    model.train()
    return model


def trainable(model) -> list:
    """The parameters to hand to an optimiser: the LoRA adapters."""
    return [p for p in model.parameters() if p.requires_grad]


def training_batches(data: LaundryData, context_steps: int, batch_size: int, hide_sets: tuple[str, ...], seed: int = 0):
    """An endless stream of training batches, made on the GPU; take one with next(batches).

    Drawn as `fit` draws them: halls picked at random, and for each a random position in its
    series, with up to `context_steps` values before it as the context and the 143 steps after it
    as the target. Days in `hide_sets` are missing, so no target falls on them. `batch_size` counts
    every series (2 machine types + 2 calendar inputs per hall), so a batch holds batch_size / 4
    windows. A batch is a dict to pass straight to loss(model, batch).
    """
    import torch
    C.pipeline()                                                   # sets the GPU memory cap before anything is allocated
    series = _series(data, tuple(hide_sets))
    n = data.grid10(KINDS[0]).shape[1]
    first_np = C.first_step(data)
    # as the library: a hall needs at least 143 steps of past and 143 of target
    halls = torch.as_tensor(np.array([h for h in data.halls if n - first_np[h] >= 2 * MAX_STEPS]), device=DEVICE)
    first = torch.as_tensor(first_np, device=DEVICE)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    w = math.ceil(batch_size / ROWS)
    while True:
        hall = halls[torch.randint(len(halls), (w,), generator=rng, device=DEVICE)]
        lowest = first[hall] + MAX_STEPS                           # the earliest allowed target start
        span = n - MAX_STEPS - lowest + 1                          # how many allowed target starts the hall has
        start = lowest + torch.minimum((torch.rand(w, generator=rng, device=DEVICE) * span).long(), span - 1)
        yield _windows(series, first, hall, start, context_steps)


def loss(model, batch):
    """The model's quantile loss on one batch: a scalar tensor on the GPU. Call .backward() on it.

    Runs the forward pass in 16-bit floats (bfloat16), as `fit` does on this GPU; that is what the
    memory and speed measurements in setup-test-results.md were taken with.
    """
    import torch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**batch).loss


class Validator:
    """check = Validator(data, context_steps); check(model) -> {"washers": MAE, "dryers": MAE, "mean": their average}.

    The shared rest-of-day scoring on validation days: every hourly origin, forecasts to 23:50,
    clipped, rounded, MAE in machines. The model is given real history up to each origin. Forecasts
    are made and scored on the GPU; only the two MAEs come back. The model is left in the mode
    (training or not) it was in.

    n_origins: score a fixed random sample of that many origins instead of all of them (faster,
    noisier; the same sample every time for the same seed). None scores all.
    """

    def __init__(self, data: LaundryData, context_steps: int, n_origins: int | None = None, days=None, seed: int = 0, rows_per_pass: int = 256):
        import torch
        origins = make_origins(data, data.days("validation") if days is None else days)
        if n_origins is not None and n_origins < len(origins):
            pick = np.zeros(len(origins), dtype=bool)
            pick[np.random.default_rng(seed).choice(len(origins), n_origins, replace=False)] = True
            origins = origins.subset(pick)
        self.origins, self.context_steps, self.per_pass = origins, context_steps, max(1, rows_per_pass // ROWS)
        pipe = C.pipeline()
        self.median = [round(float(q), 4) for q in pipe.quantiles].index(0.5)
        self.patches = math.ceil(MAX_STEPS / pipe.model_output_patch_size)
        self.padded = self.patches * pipe.model_output_patch_size                 # 144: the model forecasts whole patches
        n = data.grid10(KINDS[0]).shape[1]
        counts = np.full((len(data.cap[KINDS[0]]), len(KINDS), n + MAX_STEPS + 1), np.nan, dtype=np.float32)
        for i, k in enumerate(KINDS):
            counts[:, i, :n] = data.grid10(k)
        self.series = _series(data)
        self.counts = torch.as_tensor(counts, device=DEVICE)
        self.cap = torch.as_tensor(np.stack([data.cap[k] for k in KINDS], axis=1), device=DEVICE)       # [n_codes, 2]
        self.first = torch.as_tensor(C.first_step(data), device=DEVICE)
        self.hall = torch.as_tensor(origins.hall, device=DEVICE)
        self.at = torch.as_tensor(origins.t0 // STEP, device=DEVICE)             # grid step of each origin
        self.n_steps = torch.as_tensor(origins.n_steps, device=DEVICE)

    def _forecast(self, model, hall, at):
        """Median forecast as a fraction, [m, 2, 143], for origins (hall, at). Same inputs as the library's predict."""
        import torch
        m, ctx = len(hall), self.context_steps
        rows = torch.arange(ROWS, device=DEVICE)[None, :, None]
        past = at[:, None] - ctx + 1 + torch.arange(ctx, device=DEVICE)[None, :]                         # ends at the origin
        context = self.series[hall[:, None, None], rows, past.clamp(min=0)[:, None, :]]
        context = context.masked_fill((past < self.first[hall][:, None])[:, None, :], float("nan"))
        ahead = at[:, None] + 1 + torch.arange(MAX_STEPS, device=DEVICE)[None, :]
        future = torch.full((m, ROWS, self.padded), float("nan"), device=DEVICE)
        future[:, len(KINDS):, :MAX_STEPS] = self.series[hall[:, None, None], rows[:, len(KINDS):], ahead[:, None, :]]
        out = model(context=context.reshape(m * ROWS, ctx), group_ids=torch.arange(m, device=DEVICE).repeat_interleave(ROWS),
                    future_covariates=future.reshape(m * ROWS, self.padded), num_output_patches=self.patches).quantile_preds
        return out.reshape(m, ROWS, out.shape[1], out.shape[2])[:, :len(KINDS), self.median, :MAX_STEPS].float()

    def __call__(self, model) -> dict[str, float]:
        import torch
        was_training = model.training
        model.eval()
        total = torch.zeros(len(KINDS), device=DEVICE, dtype=torch.float64)
        points = torch.zeros(len(KINDS), device=DEVICE, dtype=torch.float64)
        missing = torch.zeros((), device=DEVICE, dtype=torch.float64)
        kinds = torch.arange(len(KINDS), device=DEVICE)[None, :, None]
        steps = torch.arange(MAX_STEPS, device=DEVICE)
        try:
            with torch.no_grad():
                for a in range(0, len(self.hall), self.per_pass):
                    hall, at = self.hall[a:a + self.per_pass], self.at[a:a + self.per_pass]
                    cap = self.cap[hall][:, :, None]
                    machines = self._forecast(model, hall, at) * cap
                    actual = self.counts[hall[:, None, None], kinds, (at[:, None] + 1 + steps[None, :])[:, None, :]]
                    scored = (steps[None, :] < self.n_steps[a:a + self.per_pass, None])[:, None, :] & torch.isfinite(actual)
                    missing += (scored & ~torch.isfinite(machines)).sum()
                    err = (torch.round(torch.minimum(machines.clamp(min=0), cap)) - actual).abs()         # clip, round, compare
                    total += torch.where(scored, err, 0.0).sum(dim=(0, 2))
                    points += scored.sum(dim=(0, 2))
        finally:
            model.train(was_training)
        *mae, n_missing = torch.cat([total / points, missing[None]]).tolist()                           # the one transfer
        assert n_missing == 0, "missing prediction at a scored step"
        out = dict(zip(KINDS, mae))
        out["mean"] = float(np.mean(mae))
        return out


class Run:
    """One fine-tuning run's folder, runs/chronos2_fine_tuned/<name>/ (not in git).

        run.log(text)                       a line in the run's log
        run.record(step, train_loss, val)   a row in history.csv; val is what check(model) returned, or None
        run.keep(model, step)               save the adapters as the run's checkpoint (replaces the last one kept)
        run.finish()                        close the run

    train_loss may be a GPU tensor; it is brought to the CPU here, so once per recorded row.
    select_config.py reads these folders: it scores each run's kept checkpoint on every validation
    origin and compares the runs.
    """

    def __init__(self, name: str, settings: dict, smoke: bool = False):
        self.dir = RUNS / (("smoke_" if smoke else "") + name)
        if (self.dir / "history.csv").exists() and not smoke:
            raise FileExistsError("%s already holds a run. Delete the folder, or pass another --name." % self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in ("history.csv", "kept.json"):
            (self.dir / old).unlink(missing_ok=True)
        (self.dir / "settings.json").write_text(json.dumps(settings, indent=2))
        self._log = open(self.dir / "run.log", "w", encoding="utf-8", buffering=1)
        self.rows, self.kept, self.t0 = [], None, time.perf_counter()
        self.log("==== started %s%s ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ", SMOKE TEST" if smoke else ""))
        self.log("settings: " + ", ".join("%s=%s" % kv for kv in settings.items()))

    def minutes(self) -> float:
        return (time.perf_counter() - self.t0) / 60

    def log(self, msg: str = ""):
        print(msg, flush=True)
        self._log.write(msg + "\n")

    def record(self, step: int, train_loss, val: dict | None = None):
        row = {"step": int(step), "minutes": round(self.minutes(), 3), "train_loss": float(train_loss)}
        if val is not None:
            row.update({"val_" + k: float(v) for k, v in val.items()})
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.dir / "history.csv", index=False)
        self.log("step %6d  %6.1f min  training loss %.4f%s" % (step, row["minutes"], row["train_loss"], "" if val is None else
                 "  validation MAE washers %.3f dryers %.3f mean %.3f" % (val["washers"], val["dryers"], val["mean"])))

    def keep(self, model, step: int):
        model.save_pretrained(self.dir / "checkpoint")
        self.kept = int(step)
        (self.dir / "kept.json").write_text(json.dumps({"step": self.kept, "minutes": round(self.minutes(), 3)}))
        self.log("kept the model at step %d" % step)

    def finish(self):
        if self.kept is None:
            self.log("WARNING: no checkpoint was kept (run.keep was never called); select_config.py will skip this run")
        self.log("==== finished %s, %.1f min ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self.minutes()))
        self._log.close()


def load(path: Path):
    """A checkpoint kept by Run.keep, as a pipeline on the GPU (adapters merged into the pretrained weights)."""
    import torch
    from chronos import Chronos2Pipeline
    torch.cuda.set_per_process_memory_fraction(0.9)
    return Chronos2Pipeline.from_pretrained(str(path), device_map="cuda")
