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
