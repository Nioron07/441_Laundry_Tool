"""Loader check (plan step 2): reproduce Matt's two model-free baselines.

Run with:  uv run python -m josephs_stuff.check_baselines

Scoring these baselines on test days is the one permitted use of test days before the final
evaluation, because it only checks the loader and the scoring function. Exits non-zero if any
number is off.
"""
from __future__ import annotations

import sys

import numpy as np

from . import data as D
from .baselines import hold_last, typical_day
from .protocol import make_origins, score

# From Matt's recursive_eval.log (test days) and the Dec 10 recomputation (validation days).
EXPECT = {
    "test": {"origins": 9997, "dropped": 25584, "points": 769319,
             "hold_last": (3.048, 3.332), "typical_day": (2.952, 3.234)},
    "validation": {"origins": 6164, "points": 474628,
                   "hold_last": (3.183, 3.460), "typical_day": (2.984, 3.240)},
}
# Hold last value by horizon on test days, from Matt's log.
EXPECT_HORIZON = {"washers": (0.762, 1.589, 2.002, 2.192, 2.416, 3.247, 3.798),
                  "dryers": (0.699, 1.386, 2.079, 2.278, 2.612, 3.686, 4.206)}


def main() -> int:
    data = D.load()
    print("dataset: %d halls, %d days (%s to %s); fit %d / validation %d / test %d days" % (
        len(data.halls), data.n_days, data.date(0), data.date(data.n_days - 1),
        len(data.days("fit")), len(data.days("validation")), len(data.days("test"))))
    bad = []

    def check(label, got, want, tol=0.0005):
        ok = abs(got - want) <= tol
        print("  %-44s %10.3f   expected %10.3f   %s" % (label, got, want, "ok" if ok else "MISMATCH"))
        if not ok:
            bad.append(label)

    for name, train_sets in (("test", ("fit", "validation")), ("validation", ("fit",))):
        exp = EXPECT[name]
        origins = make_origins(data, data.days(name))
        print("\n%s days" % name.upper())
        check("origins", len(origins), exp["origins"], 0)
        if "dropped" in exp:
            check("candidate origins dropped", origins.n_dropped, exp["dropped"], 0)
        results = {"hold_last": score(data, origins, hold_last(data, origins)),
                   "typical_day": score(data, origins, typical_day(data, origins, train_sets))}
        for method, s in results.items():
            for i, k in enumerate(D.KINDS):
                check("%s, %s: scored points" % (method, k), s.n_points(k), exp["points"], 0)
                check("%s, %s: MAE" % (method, k), s.mae(k), exp[method][i])
        if name == "test":
            bh = results["hold_last"].by_horizon()
            for k in D.KINDS:
                for h, want in zip(bh.index, EXPECT_HORIZON[k]):
                    check("hold_last, %s: MAE at %d min" % (k, h), bh.loc[h, k], want)
            print("\nHold last value by group of halls (test days):")
            print(results["hold_last"].by_group().round(3).to_string())

    print("\n%s" % ("ALL CHECKS PASSED" if not bad else "FAILED: " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
