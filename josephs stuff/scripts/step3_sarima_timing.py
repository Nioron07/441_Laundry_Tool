"""Plan step 3: how long does SARIMA take at s = 144 on Bousfield?

Times (a) one likelihood evaluation and one full fit on the most recent 8 weeks of the series,
with held-out days set to missing, and (b) applying fixed parameters to a 7-day window and
forecasting 143 steps, which is what happens at every origin.

Only fit days are used: validation and test days are missing values here.
Run with:  uv run python scripts/step3_sarima_timing.py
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


def series(kind):
    y = data.fraction10(kind)[D.BOUSFIELD].astype(float).copy()
    y[~fit_minute] = np.nan
    return y


def model(y, order, seasonal, simple):
    return SARIMAX(y, order=order, seasonal_order=seasonal + (S,), simple_differencing=simple,
                   enforce_stationarity=False, enforce_invertibility=False, concentrate_scale=True)


weeks = 8
y = series("washers")[-weeks * 7 * S:]
print("series: Bousfield washers, last %d weeks, %d points, %d missing" % (weeks, len(y), np.isnan(y).sum()), flush=True)

for order, seasonal, simple in (((1, 0, 1), (0, 1, 1), True), ((1, 0, 1), (1, 1, 1), True), ((1, 0, 1), (1, 1, 1), False)):
    name = "SARIMA%s x %s, %s" % (order, seasonal + (S,), "differenced beforehand" if simple else "differenced inside the model")
    m = model(y, order, seasonal, simple)
    t = time.perf_counter()
    m.loglike(m.start_params)
    one = time.perf_counter() - t
    print("%s: state size %d, one likelihood evaluation %.2f s" % (name, m.k_states, one), flush=True)
    if one > 30:
        print("  too slow to fit; skipped", flush=True)
        continue
    t = time.perf_counter()
    res = m.fit(disp=False, maxiter=50)
    took = time.perf_counter() - t
    print("  full fit (at most 50 iterations): %.1f s, %d likelihood evaluations, converged %s, params %s" % (
        took, res.mle_retvals.get("fcalls", -1), res.mle_retvals.get("converged"), np.round(res.params, 3)), flush=True)
    if simple and seasonal == (1, 1, 1):
        params = res.params

# ---- per-origin cost: fixed parameters applied to a recent window, then a 143-step forecast ----
print("\nApplying fixed parameters at one origin (SARIMA(1,0,1) x (1,1,1,144), differenced inside the model)", flush=True)
full = series("washers")
for days in (3, 7, 14):
    window = full[-days * S:]
    m = model(window, (1, 0, 1), (1, 1, 1), False)
    t = time.perf_counter()
    reps = 3
    for _ in range(reps):
        f = m.filter(params).forecast(143)
    per = (time.perf_counter() - t) / reps
    print("  %2d-day window: %.2f s per origin -> %.0f min for 2,088 test origins, %.0f min for Bousfield's validation origins (1,265)" % (
        days, per, per * 2088 / 60, per * 1265 / 60), flush=True)
