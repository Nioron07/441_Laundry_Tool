"""Terminal app for the final stacked XGBoost model (the meta model) from final_model.py.

Pick a hall and a time, and enter the free washers and dryers 10, 30, 60 and 90 minutes ago (the
lag features). A blank cell takes the last value entered above it (the top cell, if blank, takes
the first value below it), so at least one value per machine type is needed. Then:
  Predict now   the count at that time. Same as the "next 10 min" spot test.
  Rest of day   every 10 minutes from now to 23:50, starting from 10 minutes ago and run
                recursively as in recursion.py: each 10-minute prediction is rounded and fed back
                as a lag. The tests give each origin real counts every 10 minutes for the 80
                minutes before it; here the steps between the lags take the last lag above them
                (20 min ago = 10 min ago, 40 and 50 = 30, 70 and 80 = 60). Its first row equals
                Predict now.
Lag fractions are rounded to 4 decimals, as in the dataset the models were trained on.

Models: final_model output/models (general, busy and meta boosters for each machine type).
The typical-day table the models use (mean fraction free per hall, weekday and hour over all
training days) is saved once to final_model output/models/typical_day.csv; building it needs
machine_counts_per_minute_v2.csv, after that the app runs without the dataset.

Run with:  python forecast_tui.py
"""
import json
import os
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xgboost as xgb
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Grid, Horizontal
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Select, Static

from stack_features import DATA, KINDS, LAGS as FEATURE_LAGS, NEW_FEATURES, SEED, matrix, predict, time_features

warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix")
MODEL_DIR = os.path.join("final_model output", "models")
TYPICAL_CSV = os.path.join(MODEL_DIR, "typical_day.csv")
STEP = 10
LAGS = tuple(range(0, 90, STEP))      # minutes before the origin: 0, 10, ..., 80 (the 9 history steps)
AGO = tuple(FEATURE_LAGS)             # the input rows, minutes before now: 10, 30, 60, 90 (origin = 10 min ago)
CAP = pd.read_csv("hall_capacity.csv").set_index("hall")
with open(os.path.join(MODEL_DIR, "final_config.json"), encoding="utf-8") as f:
    META = json.load(f)["meta_features"]


def build_typical():
    """Mean fraction free per hall, weekday and hour over all training days (stack_features.Typical
    built from data.train_idx, for a day outside the training days)."""
    from sklearn.model_selection import GroupShuffleSplit
    fr = ["%s_available_fraction" % k for k in KINDS]
    df = pd.read_csv(DATA, usecols=["timestamp", "hall"] + fr, dtype={c: np.float32 for c in fr})
    tr, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                 .split(df, groups=df["timestamp"].str[:10]))
    df = df.iloc[tr]
    m = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M").to_numpy().astype("datetime64[m]").astype(np.int64)
    df = df.assign(weekday=(m // 1440 + 3) % 7, hour=(m // 60) % 24)
    for k, c in zip(KINDS, fr):
        df[k] = df[c].astype(np.float64)
    cell = df.groupby(["hall", "weekday", "hour"])[list(KINDS)].mean()
    grid = pd.MultiIndex.from_product([sorted(df["hall"].unique()), range(7), range(24)], names=cell.index.names)
    out = cell.reindex(grid)
    hall_mean = df.groupby("hall")[list(KINDS)].mean()      # fallback for a cell with no training rows
    for k in KINDS:
        out[k] = out[k].fillna(pd.Series(out.index.get_level_values("hall"), index=out.index).map(hall_mean[k]))
    out.reset_index().to_csv(TYPICAL_CSV, index=False, float_format="%.17g")


def load_typical():
    if not os.path.exists(TYPICAL_CSV):
        build_typical()
    return pd.read_csv(TYPICAL_CSV).set_index(["hall", "weekday", "hour"])


TYPICAL = load_typical()
HALLS = sorted(TYPICAL.index.get_level_values("hall").unique())
_models = None


def load_models():
    global _models
    if _models is None:
        def booster(name):
            b = xgb.Booster()
            b.load_model(os.path.join(MODEL_DIR, name + ".json"))
            b.set_param({"device": "cpu"})     # one row at a time: the CPU is faster than the GPU
            return b
        _models = {k: {w: booster("%s_%s" % (k, w)) for w in ("general", "busy", "meta")} for k in KINDS}
    return _models


def typical(kind, hall, t):
    """Typical fraction free at absolute minute t."""
    return np.float32(TYPICAL.loc[(hall, (t // 1440 + 3) % 7, (t // 60) % 24), kind])


def forecast(hall, now, history, steps, decimals=None):
    """Recursive forecast from origin `now`. history: kind -> {minutes before the origin: free
    machines}; a missing step is only allowed if no lag reaches it. decimals: round the history's
    fractions as in the dataset (4 for the spot test). Returns (times, kind -> free machines)."""
    models = load_models()
    cap = {k: np.float32(CAP.loc[hall, k]) for k in KINDS}
    t0 = int((np.datetime64(now, "m") - np.datetime64(0, "m")).astype(np.int64))   # absolute minute
    # fraction free on the 10-minute grid: 80 min ago ... now, then the fed-back predictions
    state = {k: [np.float32(history[k].get(m, np.nan)) / cap[k] for m in LAGS[::-1]] for k in KINDS}
    if decimals is not None:
        state = {k: [np.float32(round(float(v), decimals)) for v in state[k]] for k in KINDS}
    origin = {}
    for k in KINDS:
        origin[k + "_origin_count"] = np.float32(history[k][0])
        origin[k + "_origin_dev"] = state[k][-1] - typical(k, hall, t0)
        origin[k + "_origin_trend"] = state[k][-1] - state[k][-3]
    out = {k: [] for k in KINDS}
    for s in range(1, steps + 1):
        t = t0 + STEP * s
        feats = {n: v[0] for n, v in time_features(np.array([t])).items()}
        feats["hall"] = np.float32(hall)
        for k in KINDS:
            for L in FEATURE_LAGS:
                feats["%s_available_fraction_%dm_ago" % (k, L)] = state[k][-(L // STEP)]
        for k in KINDS:
            feats[k + "_typical"] = typical(k, hall, t)
            feats[k + "_dev"] = feats["%s_available_fraction_10m_ago" % k] - feats[k + "_typical"]
            feats[k + "_trend"] = feats["%s_available_fraction_10m_ago" % k] - feats["%s_available_fraction_30m_ago" % k]
        X = matrix({n: [v] for n, v in feats.items()}, NEW_FEATURES)
        src = {"horizon": STEP * s, "hour": feats["hour"], "day_of_week": feats["day_of_week"], "hall": hall, **origin}
        for k in KINDS:
            src[k + "_cap"] = cap[k]
            src[k + "_gen"] = np.clip(predict(models[k]["general"], X, NEW_FEATURES), 0, 1) * cap[k]
            src[k + "_busy"] = np.clip(predict(models[k]["busy"], X, NEW_FEATURES), 0, 1) * cap[k]
            src[k + "_typ"] = feats[k + "_typical"] * cap[k]
        for k in KINDS:
            mx = matrix({n: np.atleast_1d(src.get("%s_%s" % (k, n), src.get(n))) for n in META}, META)
            p = predict(models[k]["meta"], mx, META, base_margin=src[k + "_gen"])
            v = float(np.round(np.clip(p[0], 0, cap[k])))
            out[k].append(int(v))
            state[k].append(np.float32(v) / cap[k])
    return [now + timedelta(minutes=STEP * (s + 1)) for s in range(steps)], out


class ForecastApp(App):
    TITLE = "Laundry forecast (stacked XGBoost)"
    CSS = """
    Screen { padding: 1 2; }
    #form { grid-size: 3; grid-columns: 18 14 14; grid-rows: 3; height: auto; margin: 1 0; }
    #form Label { padding: 1 0; }
    #buttons { height: auto; margin-bottom: 1; }
    #buttons Button { margin-right: 2; }
    #hall { width: 46; }
    #time { width: 46; }
    #status { height: auto; margin-bottom: 1; }
    """
    BINDINGS = [("q", "quit", "Quit")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Select([(f"{r.hall_name}  ({r.washers} washers, {r.dryers} dryers)", h) for h, r in CAP.loc[HALLS].iterrows()],
                     prompt="Choose a hall", id="hall")
        now = datetime.now().replace(second=0, microsecond=0)
        yield Input(now.replace(minute=now.minute // STEP * STEP).strftime("%Y-%m-%d %H:%M"), id="time",
                    placeholder="time now, YYYY-MM-DD HH:MM")
        with Grid(id="form"):
            yield Label("Free machines")
            yield Label("Washers")
            yield Label("Dryers")
            for m in AGO:
                yield Label(f"{m} min ago")
                for k in KINDS:
                    yield Input(id=f"{k}_{m}", type="integer", placeholder="0")
        with Horizontal(id="buttons"):
            yield Button("Predict now", id="now", variant="primary")
            yield Button("Rest of day", id="day", variant="success")
        yield Static("A blank cell takes the last value entered above it.", id="status")
        yield DataTable(id="table")
        yield Footer()

    def read_inputs(self):
        hall = self.query_one("#hall", Select).value
        if hall is Select.BLANK:
            raise ValueError("Choose a hall.")
        try:
            now = datetime.strptime(self.query_one("#time", Input).value.strip(), "%Y-%m-%d %H:%M")
        except ValueError:
            raise ValueError("Time must look like 2026-12-12 14:30.")
        if now.minute % STEP:
            raise ValueError("Time must be on a 10-minute mark (e.g. 14:30).")
        lags, filled = {}, []
        for k in KINDS:
            cap = int(CAP.loc[hall, k])
            typed = {}
            for m in AGO:
                text = self.query_one(f"#{k}_{m}", Input).value.strip()
                if text:
                    typed[m] = int(text)
                    if not 0 <= typed[m] <= cap:
                        raise ValueError(f"Free {k} must be between 0 and {cap} for this hall.")
            if not typed:
                raise ValueError(f"Enter at least one value for {k}.")
            last = typed[min(typed)]                     # for blank cells above the first value
            lags[k] = {}
            for m in range(STEP, AGO[-1] + 1, STEP):    # 10, 20, ..., 90 minutes ago
                if m in typed:
                    last = typed[m]
                elif m in AGO:
                    filled.append(f"{k} {m} min ago = {last}")
                lags[k][m - STEP] = last                 # minutes before the origin, 10 minutes ago
        return hall, now, lags, filled

    def on_button_pressed(self, event: Button.Pressed) -> None:
        status = self.query_one("#status", Static)
        try:
            hall, now, lags, filled = self.read_inputs()
        except ValueError as e:
            status.update(f"[red]{e}[/red]")
            return
        self.filled = "  (blank cells filled: %s)" % ", ".join(filled) if filled else ""
        origin = now - timedelta(minutes=STEP)
        end = now.replace(hour=23, minute=50)
        steps = 1 if event.button.id == "now" else max(1, int((end - origin).total_seconds() // 60) // STEP)
        status.update("Forecasting... (the first run loads the models)")
        self.run_forecast(hall, origin, lags, steps)

    @work(thread=True, exclusive=True)
    def run_forecast(self, hall, origin, lags, steps) -> None:
        try:
            times, pred = forecast(hall, origin, lags, steps, decimals=4)
        except Exception as e:
            self.call_from_thread(self.query_one("#status", Static).update, f"[red]Forecast failed: {e}[/red]")
            return
        self.call_from_thread(self.show, hall, times, pred)

    def show(self, hall, times, pred) -> None:
        r = CAP.loc[hall]
        self.query_one("#status", Static).update(
            f"{r.hall_name}: free machines forecast ({r.washers} washers, {r.dryers} dryers in total){self.filled}")
        table = self.query_one("#table", DataTable)
        table.clear(columns=True)
        table.add_columns("Time", "Free washers", "Free dryers")
        for t, w, d in zip(times, pred["washers"], pred["dryers"]):
            table.add_row(t.strftime("%a %H:%M"), str(w), str(d))


if __name__ == "__main__":
    ForecastApp().run()
