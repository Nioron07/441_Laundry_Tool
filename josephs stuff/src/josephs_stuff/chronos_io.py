"""Inputs and outputs for Chronos-2 in the rest-of-day protocol.

One Chronos-2 task = one hall: washers and dryers as two joint targets (fraction free), with
calendar fields as covariates known into the future. No hall input is passed, because the model
normalises a constant covariate to zeros (see the plan).

Forecasting: one task per origin, with real history up to and including the origin.
Fine-tuning: one task per hall holding its whole series, with held-out days set to missing.
"""
from __future__ import annotations

import numpy as np

from .data import KINDS, STEP, LaundryData
from .protocol import MAX_STEPS, Origins

MODEL_ID = "amazon/chronos-2"
CALENDAR = ("time_of_day", "weekday")


def calendar(data: LaundryData, t: np.ndarray) -> dict[str, np.ndarray]:
    """Calendar covariates for absolute minutes t. Both are known in advance."""
    return {"time_of_day": (data.minute_of_day(t) / 60.0).astype(np.float32),
            "weekday": data.weekday(t).astype(np.float32)}


def first_step(data: LaundryData) -> np.ndarray:
    """[n_codes] index on the 10-minute grid of each hall's first row (0 for halls without data)."""
    has = ~np.isnan(data.grid10(KINDS[0]))
    return np.where(has.any(axis=1), has.argmax(axis=1), 0)


def origin_inputs(data: LaundryData, origins: Origins, context_steps: int) -> list[dict]:
    """One input per origin: up to `context_steps` values ending at the origin, plus the calendar
    for the 143 steps after it. Halls with less history pass what exists."""
    frac = np.stack([data.fraction10(k) for k in KINDS])       # [2, n_codes, n_steps]
    first = first_step(data)
    inputs = []
    for hall, t0 in zip(origins.hall, origins.t0):
        j0 = t0 // STEP
        a = max(j0 - context_steps + 1, first[hall])
        past_t = np.arange(a, j0 + 1) * STEP
        future_t = t0 + STEP * np.arange(1, MAX_STEPS + 1)
        inputs.append({"target": frac[:, hall, a:j0 + 1].astype(np.float32),
                       "past_covariates": calendar(data, past_t),
                       "future_covariates": calendar(data, future_t)})
    return inputs


def predict(pipeline, data: LaundryData, origins: Origins, context_steps: int, batch_size: int = 256) -> dict[str, np.ndarray]:
    """Median forecast in machines for every origin: kind -> [n_origins, 143] (not yet rounded)."""
    q = [round(float(x), 4) for x in pipeline.quantiles]
    median = q.index(0.5)
    out = pipeline.predict(origin_inputs(data, origins, context_steps), prediction_length=MAX_STEPS,
                           context_length=context_steps, batch_size=batch_size)
    frac = np.stack([o[:, median, :].float().cpu().numpy() for o in out])      # [n, 2, 143]
    return {k: frac[:, i, :] * data.cap[k][origins.hall][:, None] for i, k in enumerate(KINDS)}


def training_inputs(data: LaundryData, hide_sets: tuple[str, ...]) -> list[dict]:
    """One input per hall for fine-tuning: its whole series, with every day in `hide_sets` set to
    missing so that no training target falls on a held-out day."""
    hidden = np.isin(data.minute_set(), hide_sets)[::STEP]
    first = first_step(data)
    n = data.grid10(KINDS[0]).shape[1]
    inputs = []
    for hall in data.halls:
        a = first[hall]
        target = np.stack([data.fraction10(k)[hall, a:] for k in KINDS]).astype(np.float32)
        target[:, hidden[a:]] = np.nan
        inputs.append({"target": target, "past_covariates": calendar(data, np.arange(a, n) * STEP)})
    return inputs


_PIPELINE = None


def pipeline():
    """The pretrained model on the GPU, loaded once per run."""
    global _PIPELINE
    if _PIPELINE is None:
        import torch
        from chronos import Chronos2Pipeline
        # Fail with an out-of-memory error instead of spilling into slow shared memory (WSL does that silently).
        torch.cuda.set_per_process_memory_fraction(0.9)
        _PIPELINE = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map="cuda")
    return _PIPELINE


def forecast(data: LaundryData, origins: Origins, context_steps: int, cache=None, chunk: int = 1024, pipe=None):
    """Forecasts in machines for every origin: ({kind: [n, 143]}, note for the log).

    pipe: a function returning the pipeline to forecast with; by default the pretrained (zero-shot)
    model. It is called only if forecasts have to be made.

    With `cache` (a path), forecasts made by an earlier run for exactly these origins are loaded
    instead of being made again; otherwise they are made and saved there.
    """
    import time
    from datetime import datetime
    if cache is not None and cache.exists():
        z = np.load(cache)
        if np.array_equal(z["hall"], origins.hall) and np.array_equal(z["t0"], origins.t0):
            made = datetime.fromtimestamp(cache.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            took = " in %.1f min" % float(z["minutes"]) if "minutes" in z else ""
            return {k: z[k].astype(np.float64) for k in KINDS}, "loaded from %s (forecast %s%s)" % (cache.name, made, took)
    model = (pipe or pipeline)()
    t = time.perf_counter()
    parts = {k: [] for k in KINDS}
    for a in range(0, len(origins), chunk):
        mask = np.zeros(len(origins), dtype=bool)
        mask[a:a + chunk] = True
        p = predict(model, data, origins.subset(mask), context_steps)
        for k in KINDS:
            parts[k].append(p[k])
    pred = {k: np.concatenate(v) for k, v in parts.items()}
    minutes = (time.perf_counter() - t) / 60
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, hall=origins.hall, t0=origins.t0, minutes=minutes, **{k: pred[k].astype(np.float32) for k in KINDS})
    return pred, "forecast now in %.1f min" % minutes
