"""Reporting shared by every evaluation script, in the same form as Matt's meta_eval.py and
recursive_eval.py: a log, CSV tables and charts written to "<script> output/" next to the script.

Tables (same columns as Matt's): n, mae, rmse, bias, exact, within1
  bias    = mean(predicted - actual) in machines (+ = too optimistic: more free than there were)
  exact   = share of points predicted exactly; within1 = share within one machine
  busy    = points where the real count is <= 20% of the hall's machines
Horizon bands are Matt's: 0-1 h, 1-3 h, 3-6 h, 6-12 h, 12-24 h.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import KINDS, STEP, LaundryData
from .protocol import MAX_STEPS, Origins, Score, actuals

BUSY = 0.2
BANDS = [(10, 60, "0-1 h"), (70, 180, "1-3 h"), (190, 360, "3-6 h"), (370, 720, "6-12 h"), (730, 1440, "12-24 h")]
BAND_NAMES = [b[2] for b in BANDS]
REPORT_H = [10, 30, 60, 120, 180, 360, 720]
METRICS = ["n", "mae", "rmse", "bias", "exact", "within1"]

# Matt's chart style and colours. Colour follows the method, in every chart of every script.
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN, YELLOW, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
KIND_COLORS = {"washers": BLUE, "dryers": ORANGE}
FLAT, TYPICAL = "Flat (last value)", "Typical day"
BASELINE_STYLE = {FLAT: (YELLOW, (0, (2, 2))), TYPICAL: (GREEN, (0, (4, 2)))}       # as in Matt's charts
MATT_STYLE = (PINK, (0, (6, 2, 1, 2)))                                              # his stacked trees, as he draws them


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2, "text.color": INK, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })


class Report:
    """Output folder + log for one script run, like Matt's log() and save()."""

    def __init__(self, script: str, smoke: bool = False):
        p = Path(script).resolve()
        self.dir = p.parent / ("%s smoke output" % p.stem if smoke else "%s output" % p.stem)
        self.dir.mkdir(exist_ok=True)
        self.rel = os.path.relpath(self.dir, p.parent)
        self._log = open(self.dir / ("%s.log" % p.stem), "w", encoding="utf-8", buffering=1)
        style()
        self.log("==== started %s%s ====" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ", SMOKE TEST" if smoke else ""))

    def log(self, msg: str = ""):
        print(msg, flush=True)
        self._log.write(msg + "\n")

    def csv(self, df: pd.DataFrame, name: str, index: bool = True):
        df.to_csv(self.dir / name, index=index)

    def save(self, fig, name: str):
        fig.savefig(self.dir / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.log("saved %s" % os.path.join(self.rel, name))

    def close(self):
        self.log("==== finished %s ====" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self._log.close()


# ---- tables -------------------------------------------------------------------------------
def error_rows(data: LaundryData, origins: Origins, s: Score) -> pd.DataFrame:
    """One row per scored (forecast, horizon) point and machine type, like Matt's E."""
    frames = []
    for k in KINDS:
        i, j = np.nonzero(np.isfinite(s.signed[k]))
        a, e = actuals(data, origins, k)[i, j], s.signed[k][i, j]
        cap = data.cap[k][origins.hall[i]]
        frames.append(pd.DataFrame({"kind": k, "horizon": STEP * (j + 1), "hall": origins.hall[i],
                                    "start_hour": origins.t0[i] // 60 % 24, "cap": cap, "actual": a,
                                    "pred": a + e, "err": e, "busy": a <= BUSY * cap}))
    E = pd.concat(frames, ignore_index=True)
    E["band"] = pd.cut(E["horizon"], [b[0] - 1 for b in BANDS] + [BANDS[-1][1]], labels=BAND_NAMES).astype(str)
    return E


def summarize(E: pd.DataFrame, by) -> pd.DataFrame:
    x = E.assign(abs=E["err"].abs(), sq=E["err"] ** 2, exact=E["err"] == 0, within1=E["err"].abs() <= 1)
    out = x.groupby(by, sort=False).agg(n=("err", "size"), mae=("abs", "mean"), rmse=("sq", "mean"), bias=("err", "mean"),
                                        exact=("exact", "mean"), within1=("within1", "mean"))
    out["rmse"] = np.sqrt(out["rmse"])
    return out[METRICS]


def tables(data: LaundryData, E: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Matt's six tables: overall, by_band, busy_by_band, by_horizon, by_hall, start_hour_x_band."""
    hall = summarize(E, ["kind", "hall"]).reset_index().sort_values(["kind", "hall"]).reset_index(drop=True)
    hall["cap"] = [int(data.cap[k][h]) for k, h in zip(hall["kind"], hall["hall"])]
    hall["name"] = [data.hall_names[int(h)] for h in hall["hall"]]
    hall["mae_pct_cap"] = 100 * hall["mae"] / hall["cap"]
    heat = E.assign(abs=E["err"].abs()).groupby(["kind", "start_hour", "band"])["abs"].mean().unstack("band")[BAND_NAMES]
    return {"overall": summarize(E, "kind"),
            "by_band": summarize(E, ["kind", "band"]).reindex(BAND_NAMES, level=1),
            "busy_by_band": summarize(E[E["busy"]], ["kind", "band"]).reindex(BAND_NAMES, level=1),
            "by_horizon": summarize(E, ["kind", "horizon"]).reset_index(),
            "by_hall": hall, "start_hour_x_band": heat}


def fmt_table(df: pd.DataFrame) -> str:
    if "n" in df:
        df = df.assign(n=df["n"].astype(int))
    return "\n".join("    " + line for line in df.to_string(float_format=lambda v: "%.3f" % v).splitlines())


def log_tables(rep: Report, T: dict[str, pd.DataFrame]):
    rep.log("\nbias = mean(predicted - actual) in machines (+ = too optimistic); exact / within1 = share of points")
    rep.log("\n---- overall (all horizons) ----\n" + fmt_table(T["overall"]))
    for k in KINDS:
        rep.log("\n---- %s by horizon band ----\n" % k + fmt_table(T["by_band"].loc[k]))
        rep.log("  busy rows only (actual <= %d%% free):\n" % (100 * BUSY) + fmt_table(T["busy_by_band"].loc[k]))
        h = T["by_hall"][T["by_hall"]["kind"] == k].sort_values("mae")[["name", "cap", "n", "mae", "mae_pct_cap", "bias", "within1"]]
        rep.log("  by hall:\n" + fmt_table(h.set_index("name")))


def method_curve(E: pd.DataFrame, method: str) -> pd.DataFrame:
    """Rows of Matt's mae_by_horizon.csv for one method: method, kind, horizon, n, mae, bias."""
    r = E.assign(abs=E["err"].abs()).groupby(["kind", "horizon"], sort=False).agg(
        n=("err", "size"), mae=("abs", "mean"), bias=("err", "mean")).reset_index()
    return r.assign(method=method)[["method", "kind", "horizon", "n", "mae", "bias"]]


def log_methods(rep: Report, res: pd.DataFrame, methods: list[str]):
    """Matt's recursive_eval table: MAE (bias) at the report horizons and overall, per method."""
    for k in KINDS:
        r = res[res["kind"] == k]
        rep.log("\n---- %s: MAE (machines) by horizon; bias in brackets (+ = too optimistic) ----" % k)
        rep.log("    %-40s" % "" + "".join("%15s" % ("%d min" % h if h < 60 else "%g h" % (h / 60)) for h in REPORT_H) + "%10s" % "all")
        for m in methods:
            x = r[r["method"] == m].set_index("horizon")
            cells = ["%7.3f (%+.2f)" % (x.loc[h, "mae"], x.loc[h, "bias"]) if h in x.index else "-" for h in REPORT_H]
            rep.log("    %-40s" % m + "".join("%15s" % c for c in cells) + "%10.3f" % np.average(x["mae"], weights=x["n"]))
        typ = r[r["method"] == TYPICAL].set_index("horizon")["mae"]
        for m in methods:
            if m in BASELINE_STYLE:
                continue
            a = r[r["method"] == m].set_index("horizon")["mae"]
            worse = a[a > typ.reindex(a.index)]
            rep.log("    %-40s worse than the typical day from: %s" % (m, "%d min" % worse.index.min() if len(worse) else "never"))
        x = r[r["method"] == methods[0]].set_index("horizon")["n"]
        rep.log("    forecasts per horizon: " + ", ".join("%s %d" % ("%dm" % h if h < 60 else "%gh" % (h / 60), x.get(h, 0)) for h in REPORT_H))


# ---- charts -------------------------------------------------------------------------------
def chart_methods(rep: Report, res: pd.DataFrame, shown: dict, days_label: str):
    """mae_by_horizon.png and bias_by_horizon.png: one line per method (at most 5), to 12 hours."""
    for metric, label, fname in (("mae", "MAE (machines, lower is better)", "mae_by_horizon.png"),
                                 ("bias", "bias (machines, + = too optimistic)", "bias_by_horizon.png")):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, k in zip(axes, KINDS):
            r = res[(res["kind"] == k) & (res["horizon"] <= 12 * 60)]
            for m, (color, dash) in shown.items():
                x = r[r["method"] == m]
                ax.plot(x["horizon"] / 60, x[metric], color=color, linestyle=dash, linewidth=2, label=m)
            if metric == "bias":
                ax.axhline(0, color=AXIS, linewidth=1)
            else:
                ax.set_ylim(bottom=0)
            ax.set_title(k.capitalize(), loc="left", fontsize=11)
            ax.set_xlabel("hours after the forecast origin")
            ax.set_ylabel(label)
            ax.set_xticks(range(0, 13, 2))
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
        fig.suptitle("Rest-of-day forecasts: %s (%s)" % ("MAE" if metric == "mae" else "bias", days_label), x=0.01, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=5, fontsize=9)
        rep.save(fig, fname)


def chart_by_hall(rep: Report, hall: pd.DataFrame, title: str):
    """by_hall.png: MAE as % of the hall's machines, washers and dryers (Matt's chart)."""
    order = hall.groupby("name")["mae_pct_cap"].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(order) + 1.5))
    y = np.arange(len(order))
    for i, k in enumerate(KINDS):
        h = hall[hall["kind"] == k].set_index("name").reindex(order)
        bars = ax.barh(y + (i - 0.5) * 0.38, h["mae_pct_cap"], 0.38, color=KIND_COLORS[k], label=k.capitalize(), edgecolor=SURFACE, linewidth=1.5)
        ax.bar_label(bars, labels=["%.1f%% (%.2f)" % pm for pm in zip(h["mae_pct_cap"], h["mae"])], padding=3, fontsize=7.5, color=INK_2)
    caps = hall.pivot(index="name", columns="kind", values="cap").reindex(order)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s (W %d / D %d)" % (n, caps.loc[n, "washers"], caps.loc[n, "dryers"]) for n in order])
    ax.set_xlabel("MAE as % of the hall's machines (MAE in machines in brackets), all horizons")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(title, loc="left", fontsize=12)
    fig.tight_layout()
    rep.save(fig, "by_hall.png")


def chart_heatmap(rep: Report, heat: pd.DataFrame, title: str):
    """start_hour_heatmap.png: MAE by forecast start hour x horizon band (Matt's chart)."""
    cmap = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#2a78d6", "#0d2f5c"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 8))
    vmax = np.nanmax(heat.to_numpy())
    for ax, k in zip(axes, KINDS):
        hm = heat.loc[k]
        im = ax.imshow(hm.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        for (i, j), v in np.ndenumerate(hm.to_numpy()):
            if np.isfinite(v):
                ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=7.5, color=SURFACE if v > 0.55 * vmax else INK)
        ax.set_xticks(range(len(BAND_NAMES)))
        ax.set_xticklabels(BAND_NAMES)
        ax.set_yticks(range(len(hm.index)))
        ax.set_yticklabels(["%02d:00" % h for h in hm.index])
        ax.set_xlabel("forecast horizon")
        ax.set_title(k.capitalize(), loc="left", fontsize=11)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("forecast start time")
    fig.colorbar(im, ax=axes, shrink=0.6, label="MAE (machines)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    rep.save(fig, "start_hour_heatmap.png")


def chart_example(rep: Report, data: LaundryData, origins: Origins, lines: dict, days_label: str):
    """example_forecast.png: one rest-of-day forecast, chosen by Matt's rule (the 12:00-15:00 start
    whose real washer count varies most). lines: name -> (forecasts {kind: [n, 143]} in machines, colour, dash)."""
    hour = origins.t0 // 60 % 24
    act = {k: actuals(data, origins, k) for k in KINDS}
    cand = np.nonzero((hour >= 12) & (hour <= 15))[0]
    if len(cand) == 0:
        return
    u = cand[np.nanargmax(np.nanstd(act["washers"][cand], axis=1))]
    n = int(origins.n_steps[u])
    hz = STEP * np.arange(1, n + 1) / 60
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, k in zip(axes, KINDS):
        cap = data.cap[k][origins.hall[u]]
        ax.plot(hz, act[k][u, :n], color=INK, linewidth=2, label="Actual")
        for name, (pred, color, dash) in lines.items():
            ax.plot(hz, np.round(np.clip(pred[k][u, :n], 0, cap)), color=color, linestyle=dash, linewidth=1.8, label=name)
        ax.set_title("%s available (capacity %d)" % (k.capitalize(), cap), loc="left", fontsize=10)
        ax.set_ylabel("machines free")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[1].set_xlabel("hours after the forecast origin")
    fig.suptitle("Rest-of-day forecast from %s %02d:00, %s (%s)" % (data.date(origins.day[u]), hour[u], data.hall_names[int(origins.hall[u])], days_label),
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9)
    rep.save(fig, "example_forecast.png")


def chart_bars(rep: Report, table: pd.DataFrame, title: str, fname: str, xlabel: str = ""):
    """Grouped bars, washers and dryers, one group per row of `table` (index = group label)."""
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(table) + 2), 4.8))
    x = np.arange(len(table))
    for i, k in enumerate(KINDS):
        bars = ax.bar(x + (i - 0.5) * 0.38, table[k], 0.38, color=KIND_COLORS[k], label=k.capitalize(), edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.3f", padding=3, color=INK_2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MAE (machines, lower is better)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9)
    rep.save(fig, fname)
