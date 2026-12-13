"""Terminal app for Chronos-2 zero-shot forecasts of free laundry machines.

Pick a hall, enter the free washers and dryers now and 10, 30, 60 and 90 minutes ago (the same
lags as the dataset), then forecast the next 10 minutes or the rest of the day (to 23:50).
Inputs follow Joseph's setup (josephs stuff/src/josephs_stuff/chronos_io.py): washers and dryers
as two joint targets in fraction free, with time of day and weekday as covariates.

The context is only the 90 minutes typed in (the 10-minute steps without a lag are left missing),
so forecasts, especially far ahead, are weaker than Joseph's tested setup with 57 days of history.

Run with:  python chronos_tui.py      (the model, about 0.5 GB, downloads on first use)
"""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Grid, Horizontal
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Select, Static

MODEL_ID = "amazon/chronos-2"
KINDS = ("washers", "dryers")
LAGS = (0, 10, 30, 60, 90)          # minutes ago
STEP = 10
CAP = pd.read_csv(Path(__file__).with_name("hall_capacity.csv")).set_index("hall")

_pipeline = None


def load_pipeline():
    global _pipeline
    if _pipeline is None:
        import torch
        from chronos import Chronos2Pipeline
        _pipeline = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map="cuda" if torch.cuda.is_available() else "cpu")
    return _pipeline


def calendar(times):
    return {"time_of_day": np.array([t.hour + t.minute / 60 for t in times], dtype=np.float32),
            "weekday": np.array([t.weekday() for t in times], dtype=np.float32)}


def forecast(hall, now, lags, steps):
    """lags: kind -> {minutes ago: free machines}. Returns (times, kind -> rounded free machines)."""
    cap = {k: float(CAP.loc[hall, k]) for k in KINDS}
    past = [now - timedelta(minutes=m) for m in range(LAGS[-1], -1, -STEP)]     # 90, 80, ..., 0 min ago
    target = np.full((2, len(past)), np.nan, dtype=np.float32)
    for i, k in enumerate(KINDS):
        for m, v in lags[k].items():
            target[i, len(past) - 1 - m // STEP] = v / cap[k]
    future = [now + timedelta(minutes=STEP * (j + 1)) for j in range(steps)]
    pipe = load_pipeline()
    out = pipe.predict([{"target": target, "past_covariates": calendar(past), "future_covariates": calendar(future)}],
                       prediction_length=steps)
    median = [round(float(q), 4) for q in pipe.quantiles].index(0.5)
    frac = out[0][:, median, :].float().cpu().numpy()                          # [2, steps]
    return future, {k: np.clip(np.round(frac[i] * cap[k]), 0, cap[k]).astype(int) for i, k in enumerate(KINDS)}


class ChronosApp(App):
    TITLE = "Laundry forecast (Chronos-2)"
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
        yield Select([(f"{r.hall_name}  ({r.washers} washers, {r.dryers} dryers)", h) for h, r in CAP.iterrows()],
                     prompt="Choose a hall", id="hall")
        now = datetime.now().replace(second=0, microsecond=0)
        yield Input(now.replace(minute=now.minute // STEP * STEP).strftime("%Y-%m-%d %H:%M"), id="time",
                    placeholder="time now, YYYY-MM-DD HH:MM")
        with Grid(id="form"):
            yield Label("Free machines")
            yield Label("Washers")
            yield Label("Dryers")
            for m in LAGS:
                yield Label("now" if m == 0 else f"{m} min ago")
                for k in KINDS:
                    yield Input(id=f"{k}_{m}", type="integer", placeholder="0")
        with Horizontal(id="buttons"):
            yield Button("Next 10 min", id="next", variant="primary")
            yield Button("Rest of day", id="day", variant="success")
        yield Static("Enter every value, then choose a forecast.", id="status")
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
        lags = {}
        for k in KINDS:
            cap = int(CAP.loc[hall, k])
            lags[k] = {}
            for m in LAGS:
                text = self.query_one(f"#{k}_{m}", Input).value.strip()
                if not text:
                    raise ValueError("Enter every lag value.")
                v = int(text)
                if not 0 <= v <= cap:
                    raise ValueError(f"Free {k} must be between 0 and {cap} for this hall.")
                lags[k][m] = v
        return hall, now, lags

    def on_button_pressed(self, event: Button.Pressed) -> None:
        status = self.query_one("#status", Static)
        try:
            hall, now, lags = self.read_inputs()
        except ValueError as e:
            status.update(f"[red]{e}[/red]")
            return
        steps = 1 if event.button.id == "next" else max(1, (23 * 60 + 50 - now.hour * 60 - now.minute) // STEP)
        status.update("Forecasting... (the first run loads the model)")
        self.run_forecast(hall, now, lags, steps)

    @work(thread=True, exclusive=True)
    def run_forecast(self, hall, now, lags, steps) -> None:
        try:
            times, pred = forecast(hall, now, lags, steps)
        except Exception as e:
            self.call_from_thread(self.query_one("#status", Static).update, f"[red]Forecast failed: {e}[/red]")
            return
        self.call_from_thread(self.show, hall, times, pred)

    def show(self, hall, times, pred) -> None:
        r = CAP.loc[hall]
        self.query_one("#status", Static).update(
            f"{r.hall_name}: free machines forecast ({r.washers} washers, {r.dryers} dryers in total)")
        table = self.query_one("#table", DataTable)
        table.clear(columns=True)
        table.add_columns("Time", "Free washers", "Free dryers")
        for t, w, d in zip(times, pred["washers"], pred["dryers"]):
            table.add_row(t.strftime("%a %H:%M"), str(w), str(d))


if __name__ == "__main__":
    ChronosApp().run()
