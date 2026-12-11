"""Plan step 3: how long does SARIMA take to train with statsmodels at s = 144 on Bousfield?

Times, for SARIMA(1,0,1)x(0,1,1,144) on Bousfield washers with held-out days set to missing:
  - choosing starting values, and one likelihood evaluation, on the most recent 8 weeks
  - one likelihood evaluation on the whole series
  - one full training run on the 8 weeks, then one on the whole series

Only fit days are used: validation and test days are missing values here. Nothing is scored.
The whole-series run takes a while. Run with:  uv run python scripts/step3_sarima_timing.py

An earlier version of this script reported 28 seconds for the 8-week likelihood evaluation.
That number did not reproduce (1.6 seconds on every later run) and should not be used.
"""
import time
import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from josephs_stuff import data as D

warnings.filterwarnings("ignore")
S = D.STEPS_PER_DAY
data = D.load()
fit_minute = (data.minute_set() == "fit")[::D.STEP]
y_all = data.fraction10("washers")[D.BOUSFIELD].astype(float).copy()
y_all[~fit_minute] = np.nan


def model(y, order=(1, 0, 1), seasonal=(0, 1, 1)):
    # The series is differenced before it reaches the model, which keeps the model's internal
    # state at 146 values for every order with a seasonal term.
    return SARIMAX(y, order=order, seasonal_order=seasonal + (S,), simple_differencing=True,
                   enforce_stationarity=False, enforce_invertibility=False, concentrate_scale=True)


y8 = y_all[-8 * 7 * S:]
m = model(y8)
t = time.perf_counter()
start = m.start_params
t_start = time.perf_counter() - t
times = []
for _ in range(3):
    t = time.perf_counter()
    m.loglike(start)
    times.append(time.perf_counter() - t)
print("8 weeks (%d points, %d missing), state size %d:" % (len(y8), np.isnan(y8).sum(), m.k_states))
print("  choosing starting values %.1f s; one likelihood evaluation %.2f s (three runs: %s)" % (
    t_start, min(times), ", ".join("%.2f" % x for x in times)), flush=True)

m = model(y_all)
t = time.perf_counter()
m.loglike(np.array([0.77, 0.14, -0.65]))
print("whole series (%d points, %d missing): one likelihood evaluation %.1f s" % (
    len(y_all), np.isnan(y_all).sum(), time.perf_counter() - t), flush=True)

print("state size by order (differenced beforehand):")
for order, seasonal in (((1, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)), ((1, 0, 1), (1, 1, 0)), ((1, 0, 1), (0, 1, 0))):
    print("  %s x %s: %d" % (order, seasonal + (S,), model(y8, order, seasonal).k_states))

for label, series in (("8 weeks", y8), ("whole series", y_all)):
    m = model(series)
    t = time.perf_counter()
    # return_params=True is essential. By default statsmodels ends a fit by building a results
    # object that stores a 146 x 146 table for every time step: about 12 GB for 8 weeks and far
    # more for the whole series. On this 15 GB machine the system kills the process for that.
    params = m.fit(start_params=np.zeros(3), disp=False, maxiter=200, return_params=True)
    print("full training run, %s: %.1f min, estimates %s" % (label, (time.perf_counter() - t) / 60, np.round(params, 4)), flush=True)
