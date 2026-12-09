from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.base import clone
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from datetime import datetime
import os

OUT_DIR = "model_cpu output"   # log and charts go here
os.makedirs(OUT_DIR, exist_ok=True)

LOG_PATH = os.path.join(OUT_DIR, "results.log")
_log = open(LOG_PATH, "a", encoding="utf-8", buffering=1)


def log(msg=""):
    """Everything this script would print goes to results.log instead."""
    _log.write(msg + "\n")


log("\n==== run started %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def model_slug(model):
    """Short filename-safe id, e.g. rf_n250_depth_10 / dtree_depth_none."""
    params = model.get_params()
    depth = params.get("max_depth")
    depth = "none" if depth is None else str(depth)
    if isinstance(model, RandomForestRegressor):
        return "rf_n%d_depth_%s" % (params["n_estimators"], depth)
    return "dtree_depth_%s" % depth


df = pd.read_csv("machine_counts_per_minute.csv")
df.dropna(inplace=True)

cap = pd.read_csv("hall_capacity.csv").set_index("hall")
washer_cap = cap["washers"]
dryer_cap = cap["dryers"]
# fraction targets are capacity-relative per hall, so they convert back to
# machines with that row's own hall capacity -- not a single global scale

AUX = ["hall", "washers_available", "dryers_available",
       "washers_available_fraction", "dryers_available_fraction"]


def score(name, kind, y_test_aux, preds, is_fraction, cap_series):
    """Report every trial as RMSE in whole machines against the true absolute count."""
    actual = y_test_aux["washers_available" if kind == "washers" else "dryers_available"]
    if is_fraction:
        capacity = cap_series.reindex(y_test_aux["hall"]).to_numpy()
        pred_machines = np.round(preds * capacity)
    else:
        pred_machines = np.round(preds)
    rmse = np.sqrt(mean_squared_error(actual, pred_machines))
    log("%s: %s" % (name, kind))
    log("    machines: MAE = %.4f, RMSE = %.4f, R2 = %.4f"
        % (mean_absolute_error(actual, pred_machines), rmse,
           r2_score(actual, pred_machines)))
    return rmse

trials = [
    ["No prior data (number)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available", "dryers_available"],
    ["No prior data (fraction)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available_fraction", "dryers_available_fraction"],
    ["30m prior data (number)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_60m_ago","washers_available_90m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available", "dryers_available"],
    ["30m prior data (fraction)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available_fraction", "dryers_available_fraction"],
    ["60m prior data (number)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp","washers_available_90m_ago","dryers_available_90m_ago","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available", "dryers_available"],
    ["60m prior data (fraction)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_90m_ago", "washers_available_fraction", "dryers_available_fraction"],
    ["90m prior data (number)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp","washers_available_fraction_30m_ago","washers_available_fraction_60m_ago","washers_available_fraction_90m_ago","dryers_available_fraction_30m_ago","dryers_available_fraction_60m_ago","dryers_available_fraction_90m_ago", "washers_available", "dryers_available"],
    ["90m prior data (fraction)", "washers_available","dryers_available","washers_available_fraction","dryers_available_fraction", "timestamp", "washers_available_30m_ago","washers_available_60m_ago","washers_available_90m_ago","dryers_available_30m_ago","dryers_available_60m_ago","dryers_available_90m_ago","washers_available_fraction", "dryers_available_fraction"],
]
models = [
    DecisionTreeRegressor(),
    DecisionTreeRegressor(max_depth=40),
    DecisionTreeRegressor(max_depth=30),
    DecisionTreeRegressor(max_depth=20),
    DecisionTreeRegressor(max_depth=10),
    RandomForestRegressor(n_estimators=100, max_depth=20, n_jobs=-1),
    RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1),
    RandomForestRegressor(n_estimators=100, max_depth=5, n_jobs=-1),
    RandomForestRegressor(n_estimators=250, max_depth=20, n_jobs=-1),
    RandomForestRegressor(n_estimators=250, max_depth=10, n_jobs=-1),
    RandomForestRegressor(n_estimators=250, max_depth=5, n_jobs=-1),
    RandomForestRegressor(n_estimators=500, max_depth=20, n_jobs=-1),
    RandomForestRegressor(n_estimators=500, max_depth=10, n_jobs=-1),
    RandomForestRegressor(n_estimators=500, max_depth=5, n_jobs=-1),
]

for spec in models:
    slug = model_slug(spec)
    log("\n---- %s (%s) ----" % (slug, spec.__class__.__name__))
    results = []

    for data in trials:
        X = df.drop(data[1:-2], axis=1)
        aux = df[AUX]
        is_fraction = "fraction" in data[-2]

        for kind, target, cap_series in (
            ("washers", data[-2], washer_cap),
            ("dryers", data[-1], dryer_cap),
        ):
            X_train, X_test, aux_train, aux_test = train_test_split(
                X, aux, test_size=0.2, random_state=42)
            model = clone(spec)
            model.fit(X_train, aux_train[target])
            preds = model.predict(X_test)
            rmse = score(data[0], kind, aux_test, preds, is_fraction, cap_series)
            results.append((data[0], rmse))

    # every bar is in whole machines, so number and fraction share one axis
    labels = [t[0].replace(" (number)", "") for t in trials[::2]]
    num = [r[1] for r in results if "(number)" in r[0]]
    frac = [r[1] for r in results if "(fraction)" in r[0]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (kind, off) in zip(axes, (("washers", 0), ("dryers", 1))):
        x = np.arange(len(labels))
        ax.bar(x - 0.2, num[off::2], 0.4, label="number target", color="#2a78d6")
        ax.bar(x + 0.2, frac[off::2], 0.4, label="fraction target", color="#eb6834")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("RMSE (machines)")
        ax.set_title("Test RMSE in machines, %s -- %s" % (kind, slug))
        ax.legend()
    plt.tight_layout()
    out = "rmse_by_trial_%s.png" % slug
    plt.savefig(os.path.join(OUT_DIR, out))
    plt.close(fig)
    log("saved %s" % out)

log("==== run finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
