"""Everything for the temporal CNN except the network itself.

The network is the class TemporalCNN in models/temporal_cnn/model.py, written by hand. This file
holds what goes around it:

    Tensors(data)           every hall's series and the calendar, on the GPU
    training_origins(...)   the training samples: every 10-minute mark of the training days
    loss(...)               absolute error on the fraction, weighted by hall capacity, as Matt's trees
    Validator(...)          check(model) -> loss and rest-of-day MAE on validation days (shared scoring)
    build(...)              a TemporalCNN made from one configuration
    train(...)              the training loop: AdamW, constant learning rate, early stopping
    Run(...)                a run's folder: log, history.csv, the saved model
    run_one(...)            one configuration from start to saved model

What the network is given for a batch of B forecasts (all on the GPU, float32 unless noted):

    history  [B, 2, 9]      fraction of washers (row 0) and dryers (row 1) free at the 9 marks ending
                            at the origin: 80 minutes ago ... the origin, oldest first
    hall     [B] (int64)    hall code, 0 ... n_halls - 1
    future   [B, 23, 143]   what is known in advance about each of the 143 forecast steps
                            (10 minutes ... 23 h 50 min after the origin); rows as in FUTURE_FEATURES

and what it must return:

    [B, 2, 143]             the forecast fraction of washers (row 0) and dryers (row 1) free at each
                            step, with no activation on the output

Steps past 23:50 of the origin's day are in the tensors but never count: the loss and the scoring
mask them.

Nothing moves between the CPU and the GPU inside training: batches are cut on the GPU from tensors
copied there once, and each epoch brings back one training loss and one set of validation numbers.
"""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import DAY, KINDS, PROJECT, STEP, STEPS_PER_DAY, LaundryData
from .protocol import HISTORY_STEPS, MAX_STEPS, Origins, make_origins

DEVICE = os.environ.get("TCNN_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
RUNS = PROJECT / "runs" / "temporal_cnn"
FUTURE_FEATURES = (["time_of_day_sin", "time_of_day_cos"] + ["weekday_%d" % i for i in range(7)]
                   + ["month_%d" % i for i in range(1, 13)] + ["day_of_month", "horizon"])
N_FUTURE = len(FUTURE_FEATURES)          # 23
CONFIG_KEYS = ("learning_rate", "channels", "kernel_size", "dropout", "batch_size", "hall_embedding", "seed")


def levels_to_cover(length: int, kernel_size: int) -> int:
    """How many residual blocks a stack needs for its last output to see `length` steps back.

    As in Bai et al. (2018): each block has two convolutions of this kernel size, and block i
    (0, 1, 2, ...) uses dilation 2**i. Such a stack of L blocks sees 1 + 2 (k - 1) (2**L - 1) steps.
    """
    levels = 1
    while 1 + 2 * (kernel_size - 1) * (2 ** levels - 1) < length:
        levels += 1
    return levels


# ---- the data, on the GPU ---------------------------------------------------------------------
class Tensors:
    """Every hall's series and the calendar on the 10-minute grid, copied to the GPU once."""

    def __init__(self, data: LaundryData):
        n = data.grid10(KINDS[0]).shape[1]
        self.n_halls = len(data.cap[KINDS[0]])
        counts = np.full((self.n_halls, len(KINDS), n + MAX_STEPS + 1), np.nan, dtype=np.float32)     # one horizon past the data
        for i, k in enumerate(KINDS):
            counts[:, i, :n] = data.grid10(k)
        cap = np.stack([data.cap[k] for k in KINDS], axis=1).astype(np.float32)                       # [n_halls, 2]
        t = np.arange(n + MAX_STEPS + 1) * STEP                                                       # absolute minute of every grid step
        stamp = data.timestamp(t)
        month = stamp.astype("datetime64[M]")
        angle = 2 * np.pi * data.minute_of_day(t) / DAY
        cal = np.zeros((len(t), N_FUTURE - 1), dtype=np.float32)
        cal[:, 0], cal[:, 1] = np.sin(angle), np.cos(angle)
        cal[np.arange(len(t)), 2 + data.weekday(t)] = 1.0                                             # 0 = Monday
        cal[np.arange(len(t)), 9 + month.astype(int) % 12] = 1.0                                      # January first
        cal[:, 21] = ((stamp.astype("datetime64[D]") - month).astype(int) + 1) / 31.0
        self.counts = torch.as_tensor(counts, device=DEVICE)
        self.cap = torch.as_tensor(cap, device=DEVICE)
        self.frac = self.counts / self.cap[:, :, None]
        self.calendar = torch.as_tensor(cal, device=DEVICE)                                           # [n + 144, 22]
        self.horizon = (torch.arange(1, MAX_STEPS + 1, device=DEVICE, dtype=torch.float32) / MAX_STEPS)[None, None, :]
        self._kinds = torch.arange(len(KINDS), device=DEVICE)[None, :, None]
        self._back = torch.arange(-(HISTORY_STEPS - 1), 1, device=DEVICE)[None, :]
        self._ahead = torch.arange(1, MAX_STEPS + 1, device=DEVICE)[None, :]
        self._step = torch.arange(MAX_STEPS, device=DEVICE)[None, :]

    def inputs(self, hall, at):
        """(history [B, 2, 9], future [B, 23, 143]) for origins at grid step `at` of `hall`."""
        history = self.frac[hall[:, None, None], self._kinds, (at[:, None] + self._back)[:, None, :]]
        cal = self.calendar[at[:, None] + self._ahead].permute(0, 2, 1)                               # [B, 22, 143]
        return history, torch.cat([cal, self.horizon.expand(len(hall), 1, MAX_STEPS)], dim=1)

    def targets(self, hall, at):
        """(fraction [B, 2, 143], counts [B, 2, 143], scored [B, 2, 143], capacity [B, 2, 1]).

        scored: the step is at or before 23:50 of the origin's day and the dataset has a row there."""
        steps = (at[:, None] + self._ahead)[:, None, :]
        counts = self.counts[hall[:, None, None], self._kinds, steps]
        cap = self.cap[hall][:, :, None]
        inside = self._step < (STEPS_PER_DAY - 1 - at % STEPS_PER_DAY)[:, None]
        return counts / cap, counts, inside[:, None, :] & torch.isfinite(counts), cap


def training_origins(data: LaundryData, sets: tuple[str, ...], days=None):
    """(hall, at) on the GPU: every 10-minute mark 00:00-23:40 of every day in `sets`, for every hall
    that has the 9 history values there and at least one real value later that day."""
    finite = np.isfinite(data.grid10(KINDS[0]))                            # [n_halls, n]; v2 rows are complete, one kind decides
    n_halls, n = finite.shape
    run = np.cumsum(finite, axis=1)
    history = np.zeros_like(finite)                                        # the mark and the 8 before it all exist
    history[:, HISTORY_STEPS - 1:] = (run[:, HISTORY_STEPS - 1:] - np.concatenate(
        [np.zeros((n_halls, 1), dtype=run.dtype), run[:, :-HISTORY_STEPS]], axis=1)) == HISTORY_STEPS
    per_day = finite.reshape(n_halls, -1, STEPS_PER_DAY)
    later = (per_day[:, :, ::-1].cumsum(axis=2)[:, :, ::-1] - per_day).reshape(n_halls, n) > 0          # a real value later that day
    on_day = np.zeros(n // STEPS_PER_DAY, dtype=bool)
    on_day[data.days(*sets) if days is None else days] = True
    ok = history & later & np.repeat(on_day, STEPS_PER_DAY)[None, :]
    hall, at = np.nonzero(ok)
    return torch.as_tensor(hall, device=DEVICE), torch.as_tensor(at, device=DEVICE)


def loss(pred, fraction, scored, cap):
    """Absolute error on the fraction, weighted by hall capacity (so it equals error in machines per
    machine), over the scored steps. As Matt's trees: reg:absoluteerror with sample_weight = capacity."""
    weight = cap * scored
    return (weight * torch.where(scored, (pred - fraction).abs(), 0.0)).sum() / weight.sum()


def _forward(model, tensors: Tensors, hall, at):
    history, future = tensors.inputs(hall, at)
    pred = model(history, hall, future)
    assert pred.shape == (len(hall), len(KINDS), MAX_STEPS), \
        "the network must return [batch, 2, 143]; it returned %s" % (tuple(pred.shape),)
    return pred


class Validator:
    """check = Validator(data, tensors); check(model) -> {"loss", "washers", "dryers", "mean"}.

    loss: the training loss on the validation origins (what early stopping watches).
    washers, dryers, mean: the shared rest-of-day scoring on validation days: every hourly origin,
    forecasts to 23:50, clipped, rounded, MAE in machines. Made and scored on the GPU.
    """

    def __init__(self, data: LaundryData, tensors: Tensors, days=None, per_pass: int = 4096):
        self.tensors, self.per_pass = tensors, per_pass
        self.origins = make_origins(data, data.days("validation") if days is None else days)
        self.hall = torch.as_tensor(self.origins.hall, device=DEVICE)
        self.at = torch.as_tensor(self.origins.t0 // STEP, device=DEVICE)

    def fractions(self, model):
        """Forecast fractions [n, 2, 143] on the GPU for every origin."""
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                return torch.cat([_forward(model, self.tensors, self.hall[a:a + self.per_pass], self.at[a:a + self.per_pass])
                                  for a in range(0, len(self.hall), self.per_pass)])
        finally:
            model.train(was_training)

    def __call__(self, model) -> dict[str, float]:
        pred = self.fractions(model)
        with torch.no_grad():
            fraction, counts, scored, cap = self.tensors.targets(self.hall, self.at)
            machines = torch.round(torch.minimum((pred * cap).clamp(min=0), cap))                     # clip, round
            err = torch.where(scored, (machines - counts).abs(), 0.0).double().sum(dim=(0, 2)) / scored.sum(dim=(0, 2))
            values = torch.cat([loss(pred, fraction, scored, cap).double()[None], err]).tolist()      # the one transfer
        out = dict(zip(("loss",) + KINDS, values))
        out["mean"] = float(np.mean(values[1:]))
        return out

    def machines(self, model) -> dict[str, np.ndarray]:
        """Forecasts in machines (not clipped or rounded) as numpy, kind -> [n, 143], for the reports."""
        m = (self.fractions(model) * self.tensors.cap[self.hall][:, :, None]).cpu().numpy()
        return {k: m[:, i, :] for i, k in enumerate(KINDS)}


# ---- model, training loop, runs ------------------------------------------------------------------
def build(model_cls, config: dict, tensors: Tensors):
    """A TemporalCNN for one configuration, on the GPU. The numbers of residual blocks are set so
    that the history stack sees all 9 history steps and the timeline stack all 143 forecast steps."""
    torch.manual_seed(config["seed"])
    k = config["kernel_size"]
    return model_cls(n_halls=tensors.n_halls, n_future=N_FUTURE, channels=config["channels"], kernel_size=k,
                     dropout=config["dropout"], hall_embedding=config["hall_embedding"],
                     history_levels=levels_to_cover(HISTORY_STEPS, k), timeline_levels=levels_to_cover(MAX_STEPS, k)).to(DEVICE)


def train(model, tensors: Tensors, origins, config: dict, epochs: int, run: "Run", check: Validator | None = None, patience: int | None = None) -> int:
    """The training loop. Returns the epoch whose weights the model ends with.

    AdamW, constant learning rate, torch's default weight decay. One epoch = every training origin
    once, in random order. With `check`: after each epoch the validation loss is computed, the best
    weights so far are remembered, and training stops when `patience` epochs pass without a better
    loss; the model ends with the best weights. Without `check` (the refit): exactly `epochs`
    epochs, and the model ends with the last weights.
    """
    hall, at = origins
    rng = torch.Generator(device=DEVICE).manual_seed(config["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    best, best_epoch, best_state = math.inf, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(hall), device=DEVICE, generator=rng)
        total, batches = torch.zeros((), device=DEVICE), 0
        for a in range(0, len(order), config["batch_size"]):
            idx = order[a:a + config["batch_size"]]
            fraction, _, scored, cap = tensors.targets(hall[idx], at[idx])
            batch_loss = loss(_forward(model, tensors, hall[idx], at[idx]), fraction, scored, cap)
            opt.zero_grad(set_to_none=True)
            batch_loss.backward()
            opt.step()
            total += batch_loss.detach()
            batches += 1
        val = check(model) if check is not None else None
        run.record(epoch, total / batches, val)
        if check is not None:
            if val["loss"] < best:
                best, best_epoch = val["loss"], epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}           # stays on the GPU
            elif epoch - best_epoch >= patience:
                run.log("stopped: no better validation loss for %d epochs" % patience)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        return best_epoch
    return epochs


class Run:
    """One training run's folder, runs/temporal_cnn/<name>/ (not in git): run.log, settings.json,
    history.csv (one row per epoch), and model.pt once the run has finished."""

    def __init__(self, name: str, settings: dict, smoke: bool = False):
        self.dir = RUNS / (("smoke_" if smoke else "") + name)
        if (self.dir / "model.pt").exists() and not smoke:
            raise FileExistsError("%s already holds a finished run. Delete the folder, or use another name." % self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in ("history.csv", "result.json", "model.pt"):
            (self.dir / old).unlink(missing_ok=True)
        (self.dir / "settings.json").write_text(json.dumps(settings, indent=2))
        self._log = open(self.dir / "run.log", "w", encoding="utf-8", buffering=1)
        self.rows, self.t0 = [], time.perf_counter()
        self.log("==== started %s%s ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ", SMOKE TEST" if smoke else ""))
        self.log("settings: " + ", ".join("%s=%s" % kv for kv in settings.items()))

    def minutes(self) -> float:
        return (time.perf_counter() - self.t0) / 60

    def log(self, msg: str = ""):
        print(msg, flush=True)
        self._log.write(msg + "\n")

    def record(self, epoch: int, train_loss, val: dict | None = None):
        row = {"epoch": int(epoch), "minutes": round(self.minutes(), 3), "train_loss": float(train_loss)}
        if val is not None:
            row.update({"val_" + k: float(v) for k, v in val.items()})
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.dir / "history.csv", index=False)
        self.log("epoch %3d  %5.1f min  training loss %.4f%s" % (epoch, row["minutes"], row["train_loss"], "" if val is None else
                 "  validation loss %.4f  MAE washers %.3f dryers %.3f mean %.3f" % (val["loss"], val["washers"], val["dryers"], val["mean"])))

    def finish(self, model, result: dict):
        torch.save(model.state_dict(), self.dir / "model.pt")
        (self.dir / "result.json").write_text(json.dumps({**result, "minutes": round(self.minutes(), 3)}, indent=2))
        self.log("result: " + ", ".join("%s=%s" % (k, "%.4f" % v if isinstance(v, float) else v) for k, v in result.items()))
        self.log("==== finished %s, %.1f min ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self.minutes()))
        self._log.close()


def run_one(model_cls, config: dict, name: str, data: LaundryData, tensors: Tensors, epochs: int, patience: int | None,
            train_sets: tuple[str, ...] = ("fit",), smoke: bool = False) -> dict:
    """Train one configuration and save it. With train_sets = ("fit",): early stopping on the
    validation days. With ("fit", "validation") (the refit): exactly `epochs` epochs, no validation."""
    refit = "validation" in train_sets
    settings = {**{k: config[k] for k in CONFIG_KEYS}, "epochs": epochs, "patience": patience, "train_sets": list(train_sets), "device": DEVICE}
    run = Run(name, settings, smoke)
    days = data.days(*train_sets)
    origins = training_origins(data, train_sets, days[::20] if smoke else None)
    check = None if refit else Validator(data, tensors, data.days("validation")[::10] if smoke else None)
    model = build(model_cls, config, tensors)
    run.log("%d weights; %d training origins on %d days%s; history stack %d blocks, timeline stack %d blocks" % (
        sum(p.numel() for p in model.parameters()), len(origins[0]), len(days[::20] if smoke else days),
        "" if refit else "; a validation check scores %d origins" % len(check.origins),
        levels_to_cover(HISTORY_STEPS, config["kernel_size"]), levels_to_cover(MAX_STEPS, config["kernel_size"])))
    kept = train(model, tensors, origins, config, epochs, run, check, patience)
    result = {"kept_epoch": kept, "epochs_run": len(run.rows)}
    if check is not None:
        result.update({"val_" + k: v for k, v in check(model).items()})
    run.finish(model, result)
    return result


def finished_runs(smoke: bool = False) -> list[dict]:
    """Every finished run in runs/temporal_cnn/: its folder, name (without the smoke prefix),
    settings, result and history. Smoke runs only with smoke=True, real runs only without."""
    out = []
    for d in sorted(RUNS.glob("*")) if RUNS.exists() else []:
        if d.is_dir() and d.name.startswith("smoke_") == smoke and (d / "result.json").exists() and (d / "model.pt").exists():
            out.append({"dir": d, "name": d.name.removeprefix("smoke_"), "settings": json.loads((d / "settings.json").read_text()),
                        "result": json.loads((d / "result.json").read_text()), "history": pd.read_csv(d / "history.csv")})
    return out


def load(model_cls, folder: Path, tensors: Tensors):
    """The model a finished run saved, in evaluation mode."""
    config = json.loads((folder / "settings.json").read_text())
    model = build(model_cls, config, tensors)
    model.load_state_dict(torch.load(folder / "model.pt", map_location=DEVICE))
    model.eval()
    return model
