"""Recursive rest-of-day forecasting on a 10-minute grid (used by stack_gb.py and recursive_eval.py).

From each origin (hall, absolute minute) the forecaster knows the real counts at the origin
and 10..80 minutes before it, then steps forward 10 minutes at a time to 23:50. The lags
(10/30/60/90 min) are multiples of 10, so every input is on the same grid: real values before
the origin, fed-back predictions after it. Washers and dryers step together.

step_fn(feats, ctx) -> (feed, extra)
  feats  dict of input columns for the live forecasts at this step (stack_features.NEW_FEATURES
         names, so OLD_FEATURES are a subset)
  ctx    dict of context arrays (horizon, hour, day_of_week, hall, <kind>_cap,
         <kind>_origin_count / _origin_dev / _origin_trend)
  feed   {kind: predicted machines} - fed back (rounded to whole machines here)
  extra  {name: array} - anything to record alongside (e.g. base-model predictions)
recurse() returns the records of every step that has a real actual value.
"""
import numpy as np

from stack_features import KINDS, LAGS, time_features

STEP = 10
HIST = 9                       # origin, -10, ..., -80 minutes


def make_origins(data, day_nos, hours=range(23), typical=None, uid_offset=0):
    """Forecast origins at the given hours of the given days, for every hall with full history.
    typical: the Typical used for these forecasts (default data.typical, all training days)."""
    typical = typical or data.typical
    halls = np.unique(data.hall)
    D, H, O = np.meshgrid(np.asarray(day_nos) * 1440, halls, np.asarray(list(hours)), indexing="ij")
    D, H, O = D.ravel(), H.ravel(), O.ravel()
    origin = D + 60 * O
    hist_idx = np.stack([data.fetch(H, origin - STEP * j) for j in range(HIST - 1, -1, -1)], axis=1)
    ok = (hist_idx >= 0).all(axis=1)
    D, H, origin, hist_idx = D[ok], H[ok], origin[ok], hist_idx[ok]
    out = dict(hall=H, origin=origin, day=D // 1440, n_steps=(D + 1440 - STEP - origin) // STEP,
               hist={}, cap={}, n_dropped=int((~ok).sum()), typical=typical,
               uid=uid_offset + np.arange(len(H)))
    for k in KINDS:
        cap = data.cap[k].reindex(H).to_numpy().astype(np.float32)
        hist = data.counts[k][hist_idx] / cap[:, None]
        out["cap"][k] = cap
        out["hist"][k] = hist.astype(np.float32)
        out["%s_origin_count" % k] = data.counts[k][hist_idx[:, -1]].astype(np.float32)
        out["%s_origin_dev" % k] = hist[:, -1] - typical.at(k, H, origin)
        out["%s_origin_trend" % k] = hist[:, -1] - hist[:, -3]
    return out


def subset(O, mask):
    """The origins where mask is True (same typical, keeps uids)."""
    out = {}
    for key, v in O.items():
        if key in ("hist", "cap"):
            out[key] = {k: a[mask] for k, a in v.items()}
        elif isinstance(v, np.ndarray) and len(v) == len(mask):
            out[key] = v[mask]
        else:
            out[key] = v
    return out


def recurse(data, O, step_fn):
    S, K = len(O["hall"]), int(O["n_steps"].max())
    state = {}
    for k in KINDS:
        state[k] = np.full((S, HIST + K), np.nan, dtype=np.float32)
        state[k][:, :HIST] = O["hist"][k]
    recs = []
    for step in range(1, K + 1):
        ids = np.nonzero(O["n_steps"] >= step)[0]
        if not len(ids):
            break
        hall = O["hall"][ids]
        t = O["origin"][ids] + STEP * step
        col = HIST - 1 + step
        feats = time_features(t)
        feats["hall"] = hall.astype(np.float32)
        for k in KINDS:
            for L in LAGS:
                feats["%s_available_fraction_%dm_ago" % (k, L)] = state[k][ids, col - L // STEP]
        for k in KINDS:
            typ = O["typical"].at(k, hall, t)
            lag10 = feats["%s_available_fraction_10m_ago" % k]
            feats["%s_typical" % k] = typ
            feats["%s_dev" % k] = lag10 - typ
            feats["%s_trend" % k] = lag10 - feats["%s_available_fraction_30m_ago" % k]
        ctx = {"horizon": np.full(len(ids), STEP * step, dtype=np.float32), "hour": feats["hour"],
               "day_of_week": feats["day_of_week"], "hall": feats["hall"]}
        for k in KINDS:
            ctx["%s_cap" % k] = O["cap"][k][ids]
            for s in ("origin_count", "origin_dev", "origin_trend"):
                ctx["%s_%s" % (k, s)] = O["%s_%s" % (k, s)][ids]

        feed, extra = step_fn(feats, ctx)
        for k in KINDS:
            feed[k] = np.round(np.clip(feed[k], 0, ctx["%s_cap" % k]))
            state[k][ids, col] = feed[k] / ctx["%s_cap" % k]

        aidx = data.fetch(hall, t)
        has = aidx >= 0
        rec = {n: np.asarray(a)[has] for n, a in {**ctx, **extra}.items()}
        for k in KINDS:
            rec["%s_actual" % k] = data.counts[k][aidx[has]].astype(np.float32)
            rec["%s_feed" % k] = feed[k][has]
        rec["origin_day"] = O["day"][ids][has]
        rec["origin_id"] = ids[has]
        rec["uid"] = O["uid"][ids][has]
        recs.append(rec)
    return {n: np.concatenate([r[n] for r in recs]) for n in recs[0]}
