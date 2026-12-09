"""Change-hurdle model vs the tuned single forest.

Stage 1 (classifier): P(availability differs from 30 minutes ago).
Stage 2 (regressor):  size of the change, trained only on rows that changed.
Combined two ways:
  expected   lag + P * change            (E[Y]; minimises squared error)
  hard gate  lag + change if P > 0.5     (commits to a change; aims at extremes)

Both stages are depth-10 XGBoost random forests on the GPU with the tuned
settings from grid_rf_depth10 (features 50% per split). Stage 1 regresses the
0/1 "changed" flag, so each leaf predicts the share of its rows that changed,
which is a probability directly.

Setup matches the chosen model: 100 trees, 90-minute history, fraction
targets, the same 91 held-out test days as model_gpu.py / grid_rf_depth10.py.
"Busy" rows are those with 20% or fewer machines actually free.
"""
import os
import warnings
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

warnings.filterwarnings(
    "ignore", message=r".*Falling back to prediction using DMatrix due to mismatched devices")

DEVICE = "cuda"
SEED = 42
TEST_SIZE = 0.2
N_TREES = 100
BUSY = 0.2            # "busy" = at most this share of machines actually free
GATE = 0.5            # hard gate: predict a change when P(change) > GATE
# tuned in grid_rf_depth10 (date-grouped CV, 30-min history)
TUNED = {
    "washers": {"colsample_bynode": 0.5, "subsample": 0.1, "min_child_weight": 1},
    "dryers": {"colsample_bynode": 0.5, "subsample": 0.3, "min_child_weight": 1},
}

OUT_DIR = "hurdle_rf output"
os.makedirs(OUT_DIR, exist_ok=True)
_log = open(os.path.join(OUT_DIR, "hurdle_rf.log"), "w", encoding="utf-8", buffering=1)


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")


def forest(**params):
    """Depth-10 random forest: one boosting round of parallel trees, averaged."""
    return XGBRegressor(n_estimators=1, num_parallel_tree=N_TREES, learning_rate=1.0,
                        reg_lambda=1e-5, max_depth=10, tree_method="hist",
                        device=DEVICE, n_jobs=-1, random_state=SEED, **params)


class ChangeHurdleModel(BaseEstimator, RegressorMixin):
    """Two-stage hurdle on the change from a lagged value.

    Stage 1: classifier for P(y != lag)   (any regressor on a 0/1 target)
    Stage 2: regressor for E[y - lag | y != lag]
    """

    def __init__(self, lag_col, classifier, regressor, tol=1e-3, gate=0.5):
        self.lag_col = lag_col
        self.classifier = classifier
        self.regressor = regressor
        self.tol = tol        # fractions are stored to 4 decimals; 1 machine >= 0.02
        self.gate = gate

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        delta = y - X[self.lag_col].to_numpy()
        changed = np.abs(delta) > self.tol
        self.change_rate_ = changed.mean()
        self.classifier_ = clone(self.classifier).fit(X, changed.astype(np.float32))
        self.regressor_ = clone(self.regressor).fit(X[changed], delta[changed])
        return self

    def predict_proba_change(self, X):
        """P(value differs from the lag)."""
        return np.clip(self.classifier_.predict(X), 0.0, 1.0)

    def predict_change(self, X):
        """Expected change, given that there is one."""
        return self.regressor_.predict(X)

    def predict(self, X, hard=False):
        lag = X[self.lag_col].to_numpy()
        p, d = self.predict_proba_change(X), self.predict_change(X)
        step = (p > self.gate) * d if hard else p * d
        return np.clip(lag + step, 0.0, 1.0)


log("==== started %s (device=%s) ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), DEVICE))

# ---- data (same rows and test days as model_gpu.py) -----------------------
df = pd.read_csv("machine_counts_per_minute.csv")
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
cap = pd.read_csv("hall_capacity.csv").set_index("hall")

LAGS = ["%s_available_fraction_%dm_ago" % (m, t)
        for m in ("washers", "dryers") for t in (30, 60, 90)]
FEATURES = ["minute", "hour", "day", "day_of_week", "month", "hall"] + LAGS
TARGETS = {  # kind: (fraction target, true count, hall capacity, 30m lag)
    "washers": ("washers_available_fraction", "washers_available", cap["washers"],
                "washers_available_fraction_30m_ago"),
    "dryers": ("dryers_available_fraction", "dryers_available", cap["dryers"],
               "dryers_available_fraction_30m_ago"),
}

dates = df["timestamp"].str[:10]
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
train_idx, test_idx = next(gss.split(df, groups=dates))
train, test = df.iloc[train_idx], df.iloc[test_idx]
log("train %d rows / %d days, test %d rows / %d days, %d features, %d trees per forest"
    % (len(train), dates.iloc[train_idx].nunique(), len(test),
       dates.iloc[test_idx].nunique(), len(FEATURES), N_TREES))

MODELS = ["Single forest", "Hurdle: expected", "Hurdle: hard gate", "Naive: 30 min ago"]


def to_machines(frac, kind):
    capacity = TARGETS[kind][2].reindex(test["hall"]).to_numpy()
    return np.round(frac * capacity)


def metrics(pred, actual, busy):
    err = pred - actual
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    return {"rmse": rmse(err), "mae": float(np.mean(np.abs(err))), "bias": float(err.mean()),
            "busy_rmse": rmse(err[busy]), "busy_bias": float(err[busy].mean())}


rows, preds = [], {}
for kind, (target, count_col, cap_series, lag_col) in TARGETS.items():
    log("\n---- %s (tuned: %s) ----" % (kind, TUNED[kind]))
    Xtr, Xte, ytr = train[FEATURES], test[FEATURES], train[target]
    actual = test[count_col].to_numpy().astype(float)
    capacity = cap_series.reindex(test["hall"]).to_numpy()
    busy = actual <= BUSY * capacity

    single = forest(**TUNED[kind]).fit(Xtr, ytr)
    hurdle = ChangeHurdleModel(lag_col, forest(**TUNED[kind]), forest(**TUNED[kind]),
                               gate=GATE).fit(Xtr, ytr)

    p = {
        "Single forest": to_machines(single.predict(Xte), kind),
        "Hurdle: expected": to_machines(hurdle.predict(Xte), kind),
        "Hurdle: hard gate": to_machines(hurdle.predict(Xte, hard=True), kind),
        "Naive: 30 min ago": to_machines(Xte[lag_col].to_numpy(), kind),
    }
    preds[kind] = dict(p, Actual=actual)

    # stage diagnostics, in machines where it makes sense
    lag_m = p["Naive: 30 min ago"]
    changed = actual != lag_m
    prob = hurdle.predict_proba_change(Xte)
    step_m = np.round(hurdle.predict_change(Xte) * capacity)
    log("stage 1: %.1f%% of training rows changed vs 30 min ago (test %.1f%%); "
        "AUC %.3f, accuracy at P>%.1f: %.3f, predicted change on %.1f%% of rows"
        % (100 * hurdle.change_rate_, 100 * changed.mean(), roc_auc_score(changed, prob),
           GATE, np.mean((prob > GATE) == changed), 100 * np.mean(prob > GATE)))
    real_step = (actual - lag_m)[changed]
    log("stage 2, on rows that really changed: change-size RMSE %.3f machines "
        "(predicting no change: %.3f), direction right %.1f%%"
        % (np.sqrt(np.mean((step_m[changed] - real_step) ** 2)),
           np.sqrt(np.mean(real_step ** 2)),
           100 * np.mean(np.sign(step_m[changed]) == np.sign(real_step))))
    log("busy rows (<= %d%% free): %d of %d (%.1f%%)"
        % (100 * BUSY, busy.sum(), len(busy), 100 * busy.mean()))

    log("%-20s %8s %8s %8s %11s %11s" % ("", "RMSE", "MAE", "bias", "busy RMSE", "busy bias"))
    for name in MODELS:
        m = metrics(p[name], actual, busy)
        rows.append(dict(kind=kind, model=name, **m))
        log("%-20s %8.4f %8.4f %+8.4f %11.4f %+11.4f"
            % (name, m["rmse"], m["mae"], m["bias"], m["busy_rmse"], m["busy_bias"]))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT_DIR, "hurdle_rf_metrics.csv"), index=False)
log("\nbias = mean(predicted - actual) in machines; positive = too optimistic")


# ---- charts ---------------------------------------------------------------
# One color per model in every chart; Actual is ink, not a series color.
# Aqua and yellow are below 3:1 contrast, so bars carry value labels and
# lines carry distinct dash patterns.
COLORS = {"Single forest": "#2a78d6", "Hurdle: expected": "#eb6834",
          "Hurdle: hard gate": "#1baf7a", "Naive: 30 min ago": "#eda100"}
DASHES = {"Single forest": "-", "Hurdle: expected": "-",
          "Hurdle: hard gate": (0, (4, 2)), "Naive: 30 min ago": (0, (1, 1.5))}
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2, "text.color": INK, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def gridlines(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("saved %s" % path)


log("")

# 1. RMSE on all rows vs busy rows
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
w = 0.2
for ax, kind in zip(axes, TARGETS):
    sub = res[res["kind"] == kind].set_index("model")
    x = np.arange(2)
    for i, name in enumerate(MODELS):
        vals = [sub.loc[name, "rmse"], sub.loc[name, "busy_rmse"]]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=COLORS[name], label=name,
                      edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=INK_2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["All rows", "Busy rows (<= %d%% free)" % (100 * BUSY)])
    ax.set_title(kind.capitalize(), loc="left", fontsize=11)
    gridlines(ax)
axes[0].set_ylabel("RMSE (machines, lower is better)")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.1), ncol=4, fontsize=9)
fig.suptitle("Hurdle vs single forest: held-out error, all rows and busy rows",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "rmse_all_vs_busy.png")

# 2. bias by hour of day: where is each model too optimistic?
hours = test["hour"].to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, kind in zip(axes, TARGETS):
    actual = preds[kind]["Actual"]
    ax.axhline(0, color=AXIS, linewidth=1)
    for name in MODELS:
        bias = pd.Series(preds[kind][name] - actual).groupby(hours).mean()
        ax.plot(bias.index, bias.values, color=COLORS[name], linestyle=DASHES[name],
                linewidth=2, label=name)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels(["%02d:00" % h for h in range(0, 24, 3)])
    ax.set_xlabel("hour of day")
    ax.set_title(kind.capitalize(), loc="left", fontsize=11)
    gridlines(ax)
axes[0].set_ylabel("mean predicted - actual (machines)\nabove 0 = too optimistic")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.16), ncol=4, fontsize=9)
fig.suptitle("Bias by hour of day, all held-out days", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "bias_by_hour.png")

# 3. the same busy held-out day as grid_rf_depth10's example chart
test_dates = dates.iloc[test_idx].to_numpy()
per_day = (pd.DataFrame({"hall": test["hall"].to_numpy(), "date": test_dates,
                         "w": test["washers_available_fraction"].to_numpy(),
                         "d": test["dryers_available_fraction"].to_numpy()})
           .groupby(["hall", "date"]).agg(size=("w", "size"), w=("w", "std"), d=("d", "std")))
full_days = per_day[per_day["size"] >= 0.9 * per_day["size"].max()]
hall, day = (full_days["w"] + full_days["d"]).idxmax()
mask = (test["hall"] == hall).to_numpy() & (test_dates == day)
order = np.argsort(test["timestamp"].to_numpy()[mask])
times = pd.to_datetime(test["timestamp"].to_numpy()[mask][order])
hall_name = cap.loc[hall, "hall_name"]

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for ax, kind in zip(axes, TARGETS):
    actual = preds[kind]["Actual"][mask][order]
    ax.plot(times, actual, color=INK, linewidth=2, label="Actual")
    parts = []
    for name in MODELS[:3]:
        y = preds[kind][name][mask][order]
        ax.plot(times, y, color=COLORS[name], linestyle=DASHES[name], linewidth=1.5,
                label=name)
        parts.append("%s %.2f" % (name.replace("Hurdle: ", "").lower(),
                                  np.sqrt(np.mean((y - actual) ** 2))))
    ax.set_title("%s available (capacity %d) · RMSE this day: %s"
                 % (kind.capitalize(), TARGETS[kind][2][hall], ", ".join(parts)),
                 loc="left", fontsize=10)
    ax.set_ylabel("machines free")
    ax.set_ylim(bottom=0)
    gridlines(ax)
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=4, fontsize=9)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[1].set_xlabel("time of day")
fig.suptitle("%s, %s (held-out day)" % (hall_name, day), x=0.01, ha="left", fontsize=12)
fig.tight_layout()
save(fig, "example_day_%s_%s.png" % (hall_name.replace(" ", "_"), day))

log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
_log.close()
