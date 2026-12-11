"""Plan step 3: is statsforecast's ARIMA a workable faster route for SARIMA at s = 144?

Needs statsforecast, which is not a project dependency. Run with:
  uv run --with "statsforecast==1.7.6" python scripts/step3_statsforecast_timing.py
Only fit days are used: validation and test days are missing values here.
"""
import time
import warnings

import numpy as np
from statsforecast.models import ARIMA

from josephs_stuff import data as D

warnings.filterwarnings("ignore")
S = D.STEPS_PER_DAY
data = D.load()
fit_minute = (data.minute_set() == "fit")[::D.STEP]
y_all = data.fraction10("washers")[D.BOUSFIELD].astype(float).copy()
y_all[~fit_minute] = np.nan

# warm up the compiler on a tiny problem so timings below are not compile time
ARIMA(order=(1, 0, 1), season_length=12, seasonal_order=(0, 1, 1)).fit(np.random.default_rng(0).normal(size=200))

for weeks in (4, 8):
    y = y_all[-weeks * 7 * S:]
    for order, seasonal, method in (((1, 0, 1), (0, 1, 1), "CSS"), ((1, 0, 1), (0, 1, 1), "CSS-ML"), ((1, 0, 1), (1, 1, 1), "CSS-ML")):
        t = time.perf_counter()
        try:
            m = ARIMA(order=order, season_length=S, seasonal_order=seasonal, method=method).fit(y)
            took = time.perf_counter() - t
            coef = {k: round(float(v), 3) for k, v in m.model_["coef"].items()}
            f = m.predict(h=143)["mean"]
            print("%d weeks (%d points, %d missing), SARIMA%s x %s, %s: fit %.1f s, coefficients %s, forecast finite %s" % (
                weeks, len(y), np.isnan(y).sum(), order, seasonal + (S,), method, took, coef, bool(np.isfinite(f).all())), flush=True)
        except Exception as e:
            print("%d weeks, SARIMA%s x %s, %s: FAILED after %.1f s: %s: %s" % (
                weeks, order, seasonal + (S,), method, time.perf_counter() - t, type(e).__name__, str(e)[:200]), flush=True)

# per-origin cost: fixed coefficients applied to a recent window, then a 143-step forecast
m = ARIMA(order=(1, 0, 1), season_length=S, seasonal_order=(0, 1, 1), method="CSS-ML").fit(y_all[-4 * 7 * S:])
for days in (7, 14, 28):
    window = y_all[-days * S:]
    t = time.perf_counter()
    for _ in range(3):
        f = m.forward(window, h=143)["mean"]
    per = (time.perf_counter() - t) / 3
    print("fixed coefficients on a %2d-day window: %.2f s per origin -> %.0f min for Bousfield's 2,088 test origins" % (days, per, per * 2088 / 60), flush=True)
