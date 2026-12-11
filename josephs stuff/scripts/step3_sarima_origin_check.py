"""Plan step 3: can SARIMA forecasts at every origin come from ONE pass over the series?

With fixed parameters, the Kalman filter's state at time t summarises all history up to t.
Forecasting from an origin is then just stepping that state forward 143 times, which costs
almost nothing. This checks that the shortcut gives the same numbers as statsmodels' own
forecast, and times one pass. Parameters here are arbitrary; nothing is fitted or scored.
Only fit days are used. Run with:  uv run python scripts/step3_sarima_origin_check.py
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
y = data.fraction10("dryers")[D.BOUSFIELD].astype(float).copy()
y[~fit_minute] = np.nan
y = y[200 * S:214 * S]                      # two weeks in spring 2026
print("window: %d points, %d missing" % (len(y), np.isnan(y).sum()))

m = SARIMAX(y, order=(1, 0, 1), seasonal_order=(0, 1, 1, S), enforce_stationarity=False, enforce_invertibility=False)
params = np.array([0.9, -0.2, -0.8, 0.01])   # ar1, ma1, seasonal ma1, variance
t = time.perf_counter()
res = m.filter(params)
one_pass = time.perf_counter() - t
print("one filter pass: %.1f s for %d points (state size %d) -> about %.1f min for the full 65,520-point series" % (
    one_pass, len(y), m.k_states, one_pass * 65520 / len(y) / 60))

Z, T = m.ssm["design"][:, :, 0] if m.ssm["design"].ndim == 3 else m.ssm["design"], m.ssm["transition"]
T = T[:, :, 0] if T.ndim == 3 else T
worst = 0.0
for origin in (len(y) - 1, len(y) - 300, len(y) - 1000):
    ref = SARIMAX(y[:origin + 1], order=(1, 0, 1), seasonal_order=(0, 1, 1, S), enforce_stationarity=False,
                  enforce_invertibility=False).filter(params).forecast(143)
    a = res.filtered_state[:, origin].copy()
    t = time.perf_counter()
    mine = np.empty(143)
    for h in range(143):
        a = T @ a
        mine[h] = (Z @ a)[0]
    took = time.perf_counter() - t
    worst = max(worst, np.abs(mine - ref).max())
    print("origin at index %d: largest difference from statsmodels' forecast %.2e; shortcut took %.4f s" % (origin, np.abs(mine - ref).max(), took))
print("shortcut matches" if worst < 1e-6 else "SHORTCUT DOES NOT MATCH")
