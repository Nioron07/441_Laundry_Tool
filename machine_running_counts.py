"""Per-minute count of washers and dryers AVAILABLE in each hall, plus a time-series graph.

available = machines in the hall (equipment sheet) - machines currently running

The usage log only records machine START events. A start is treated as keeping that
machine busy for a fixed cycle length (washer 45 min, dryer 60 min by default) unless the
same machine starts again sooner - then the new start replaces the old one (e.g. someone
cancels and picks a different cycle), so a machine is never double-counted.

    running interval for a start = [start, min(start + cycle, next start on same machine))

'Dryer' and 'Stackdryer' are combined into one dryer count. Capacity (max machines) per
hall comes from the residential laundry equipment sheet.

Outputs (in --out-dir):
    machine_counts_per_minute.csv   one row per (minute, hall):
                                    timestamp, minute, hour, day, day_of_week, month,
                                    hall, washers_available, dryers_available,
                                    washers/dryers_available_fraction (available / total),
                                    washers/dryers_available_{30,60,90}m_ago
                                    washers/dryers_available_fraction_{30,60,90}m_ago
                                    (blank = hall not reporting that machine type yet;
                                     minutes where a hall reports neither are omitted)
                                    day_of_week and hall are numeric codes (see code_lookup.csv)
    code_lookup.csv                 column, code, name - maps day_of_week / hall codes to words
    machine_counts_per_hall.png     grid of per-hall curves (or machine_counts_<hall>.png)

Examples:
    python machine_running_counts.py
    python machine_running_counts.py --start 2026-10-20 --end 2026-10-27
    python machine_running_counts.py --hall ISR --start 2026-10-22 --end 2026-10-23
    python machine_running_counts.py --washer-minutes 40 --dryer-minutes 60 --no-show
"""

import argparse
import math
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DEFAULT_USAGE = HERE / "Urbana Usage(Urbana Usage).csv"
DEFAULT_EQUIPMENT = HERE / "Residential Laundry Equipment 1(Sheet1).csv"
TS_FORMAT = "%m/%d/%y %I:%M %p"

WASHER_COLS = ["Top Load", "Front Load", "Catering Washers"]
DRYER_COLS = ["Floor Electric", "Stacked Gas", "Stacked Electric", "Steam Tumblers",
              "Catering Tumblers"]
SHEET_COLS = ["Hall", "Location"] + WASHER_COLS + DRYER_COLS

# usage-log room_name substring -> (equipment-sheet Hall, equipment-sheet Location)
ROOM_MAP = [
    ("ALLEN HALL", "Allen", "Room 49"),
    ("BOUSFIELD RM 101", "Bousfield", "Room 101"),
    ("BOUSFIELD RM 103", "Bousfield", "Room 103"),
    ("BUSEY EVANS RM 8", "Busey-Evans", "Evans Room 8"),
    ("CLARK HALL RM 30", "Clark Hall", "Room 30"),
    ("DANIELS NORTH", "Daniels", "North Room 119"),
    ("DANIELS SOUTH", "Daniels", "South Room 40"),
    ("FAR OGLESBY", "FAR", "Oglesby Room 1"),          # RM 1 + BASEMENT naming
    ("FAR TRELEASE", "FAR", "Trelease Room 13"),
    ("GOODWIN-GREEN GOODWIN", "GG", "Goodwin Room 8"),
    ("GOODWIN-GREEN GREEN", "GG", "Green Room 31"),
    ("HOPKINS RM 150", "Hopkins", "Room 150"),
    ("ISR TOWNSEND", "ISR", "Townsend Room 80"),       # log says RM 35, sheet says Room 80
    ("ISR WARDALL", "ISR", "Wardall Room 12"),
    ("LAR NORTH", "LAR", "LAR North Room 45"),
    ("LAR SOUTH", "LAR", "LAR South Room 29"),
    ("NUGENT RM 126", "Nugent", "Room 126"),
    ("NUGENT RM 31", "Nugent", "Room 31"),
    ("NUGENT RM 35", "Nugent", "Room 35"),
    ("ORCHARD DOWNS NORTH", "Orchard Downs", "North Laundry"),
    ("ORCHARD DOWNS SOUTH", "Orchard Downs", "South Laundry"),  # incl. Hub 1/2/3
    ("PAR BABCOCK", "PAR", "Babcock Room 23"),
    ("PAR BLAISDELL", "PAR", "Blaisdell Room 21B"),
    ("PAR CARR", "PAR", "Carr Room 22"),
    ("PAR SAUNDERS", "PAR", "Saunders Room 23"),
    ("SCOTT RM 170", "Scott", "Room 170"),
    ("SHERMAN 5 STORY", "Sherman", "5-story Room 29"),
    ("SHERMAN 13 STORY", "Sherman", "13-story Room 52"),
    ("SNYDER RM 182", "Snyder", "Room 182"),
    ("TVD TAFT", "TVD", "Taft Room 13"),
    ("TVD VAN DOREN", "TVD", "Van Doren Room 13"),
    ("WASSAJA", "Wassaja", "Room 1109"),
    ("WESTON RM 100", "Weston", "Room 100"),
]
CATEGORY = {"Washer": "washers", "Dryer": "dryers", "Stackdryer": "dryers"}
CATS = ("washers", "dryers")

COLORS = {"washers": "#2a78d6", "dryers": "#eb6834"}
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"


# --------------------------------------------------------------------------- data

def load_equipment(path: Path) -> pd.DataFrame:
    """Per-location machine maxima from the equipment sheet."""
    eq = pd.read_csv(path, header=None, skiprows=2, usecols=range(len(SHEET_COLS)))
    eq.columns = SHEET_COLS
    eq = eq[eq["Hall"].notna() & eq["Location"].notna()].copy()
    eq["Hall"] = eq["Hall"].str.strip()
    eq["Location"] = eq["Location"].str.strip()
    eq[WASHER_COLS + DRYER_COLS] = eq[WASHER_COLS + DRYER_COLS].fillna(0).astype(int)
    eq["washers_max"] = eq[WASHER_COLS].sum(axis=1)
    eq["dryers_max"] = eq[DRYER_COLS].sum(axis=1)
    return eq[["Hall", "Location", "washers_max", "dryers_max"]].reset_index(drop=True)


def map_room(room: str):
    up = room.upper()
    for key, hall, loc in ROOM_MAP:
        if key in up:
            return hall, loc
    return None, None


def load_usage(path: Path, equipment: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["room_name"] = df["room_name"].str.strip()
    df["ts"] = pd.to_datetime(df["event_timestamp"], format=TS_FORMAT)
    df["cat"] = df["machine_type"].map(CATEGORY)
    if df["cat"].isna().any():
        raise SystemExit(f"Unknown machine_type(s): {sorted(df.loc[df.cat.isna(), 'machine_type'].unique())}")

    rooms = pd.DataFrame({"room_name": df["room_name"].unique()})
    rooms[["hall", "location"]] = rooms["room_name"].apply(lambda r: pd.Series(map_room(r)))
    unmapped = rooms[rooms["hall"].isna()]
    if len(unmapped):
        raise SystemExit("Unmapped usage rooms (add them to ROOM_MAP):\n  "
                         + "\n  ".join(unmapped["room_name"]))
    known = set(zip(equipment["Hall"], equipment["Location"]))
    bad = [(h, l) for h, l in zip(rooms["hall"], rooms["location"]) if (h, l) not in known]
    if bad:
        raise SystemExit(f"ROOM_MAP targets missing from equipment sheet: {bad}")
    return df.merge(rooms, on="room_name", how="left")


def running_counts(df: pd.DataFrame, cycle: dict, halls: list[str]):
    """Return (per-minute counts DataFrame, first-event minute per (hall, cat))."""
    t0 = df["ts"].min()
    df = df.assign(m=((df["ts"] - t0) // pd.Timedelta(minutes=1)).astype(np.int64))
    df = df.sort_values(["machine_id", "m"], kind="mergesort")
    nxt = df.groupby("machine_id")["m"].shift(-1)
    natural_end = df["m"] + df["cat"].map(cycle)
    df["end"] = np.where(nxt.isna(), natural_end, np.minimum(natural_end, nxt)).astype(np.int64)

    n = int(df["end"].max())                      # minutes 0 .. n-1
    index = pd.date_range(t0, periods=n, freq="min", name="minute")
    cols, first_event = {}, {}
    for hall in halls:
        for cat in CATS:
            g = df[(df["hall"] == hall) & (df["cat"] == cat)]
            name = f"{hall}_{cat}"
            if g.empty:
                cols[name] = np.full(n, np.nan)
                first_event[(hall, cat)] = pd.NaT
                continue
            delta = (np.bincount(g["m"], minlength=n + 1)
                     - np.bincount(g["end"], minlength=n + 1))
            count = np.cumsum(delta)[:n].astype(float)
            first = int(g["m"].min())
            count[:first] = np.nan                # not reporting yet
            cols[name] = count
            first_event[(hall, cat)] = index[first]
    return pd.DataFrame(cols, index=index), first_event


LAGS = (10, 30, 60, 90)  # minutes-ago lag columns


def to_long(available: pd.DataFrame, halls: list[str], capacity: pd.DataFrame) -> pd.DataFrame:
    """Wide (minute x hall columns) -> long: one row per minute per hall, with
    time-component columns, fraction-available columns and lagged availability."""
    parts = []
    for hall in halls:
        part = {"ts": available.index, "hall": halls.index(hall)}   # numeric hall code
        for cat in CATS:
            part[f"{cat}_available"] = available[f"{hall}_{cat}_available"]
        for cat in CATS:
            total = capacity.loc[hall, f"{cat}_max"]
            part[f"{cat}_available_fraction"] = (part[f"{cat}_available"] / total).round(4)
        for cat in CATS:
            for lag in LAGS:
                # index is a continuous 1-minute range, so shift(n) = n minutes ago
                part[f"{cat}_available_{lag}m_ago"] = part[f"{cat}_available"].shift(lag)
        for cat in CATS:
            for lag in LAGS:
                part[f"{cat}_available_fraction_{lag}m_ago"] = (
                    part[f"{cat}_available_fraction"].shift(lag))
        part = pd.DataFrame(part).reset_index(drop=True)
        parts.append(part.dropna(subset=["washers_available", "dryers_available"], how="all"))
    long = pd.concat(parts, ignore_index=True).sort_values("ts", kind="mergesort")

    count_cols = [c for c in long.columns
                  if (c.endswith("_available") or c.endswith("_ago")) and "fraction" not in c]
    long[count_cols] = long[count_cols].astype("Int64")      # whole numbers, blank if missing
    ts = long.pop("ts")
    time_cols = pd.DataFrame({
        "timestamp": ts.dt.strftime("%Y-%m-%d %H:%M"),
        "minute": ts.dt.minute,
        "hour": ts.dt.hour,
        "day": ts.dt.day,
        "day_of_week": ts.dt.dayofweek,                    # 0 = Monday ... 6 = Sunday
        "month": ts.dt.month,
    }, index=long.index)
    return pd.concat([time_cols, long], axis=1).reset_index(drop=True)


# --------------------------------------------------------------------------- plot

def draw_panel(ax, data: pd.DataFrame, hall: str, cap: pd.Series, lw: float, big: bool):
    peak = 0
    for cat, z in (("dryers", 3), ("washers", 4)):  # washers drawn on top
        s = data[f"{hall}_{cat}_available"]
        if s.notna().any():
            ax.plot(s.index, s.values, color=COLORS[cat], linewidth=lw, alpha=0.85, zorder=z)
            ax.axhline(cap[f"{cat}_max"], color=COLORS[cat], linestyle=(0, (4, 3)),
                       linewidth=1.2, alpha=0.6, zorder=2)
            peak = max(peak, cap[f"{cat}_max"], np.nanmax(s.values))
    ax.set_ylim(0, max(peak, 1) * 1.12)
    ax.set_title(f"{hall}   (W {cap.washers_max} / D {cap.dryers_max})", loc="left",
                 fontsize=13 if big else 9.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=10 if big else 7.5)
    locator = mdates.AutoDateLocator(maxticks=8 if big else 5)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def plot(counts: pd.DataFrame, capacity: pd.DataFrame, halls: list[str], args, out_png: Path):
    data = counts.loc[args.start:args.end] if (args.start or args.end) else counts
    if data.empty:
        raise SystemExit("No data in the requested --start/--end window.")
    span = data.index[-1] - data.index[0]
    freq = args.resample
    if freq == "auto":
        freq = "1h" if span > pd.Timedelta(days=3) else "1min"
    if freq not in ("1min", "min", "1T"):
        data = data.resample(freq).min()          # fewest machines available in each bucket
    res_label = "per minute" if freq in ("1min", "min", "1T") else f"lowest per {freq}"

    if args.hall:
        fig, ax = plt.subplots(figsize=(14, 6))
        axes = [ax]
        panel_halls = [args.hall]
    else:
        ncols = 4
        nrows = math.ceil(len(halls) / ncols)
        fig, axs = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 2.6 * nrows),
                                sharex=True, squeeze=False)
        axes = axs.ravel()
        panel_halls = halls
        for ax in axes[len(halls):]:
            ax.set_visible(False)

    lw = 1.5 if args.hall else 0.9
    for ax, hall in zip(axes, panel_halls):
        draw_panel(ax, data, hall, capacity.loc[hall], lw, big=bool(args.hall))
    if args.hall:
        axes[0].set_ylabel("Machines available", color=INK_MUTED)

    handles = [
        Line2D([], [], color=COLORS["washers"], linewidth=2, label="Washers available"),
        Line2D([], [], color=COLORS["dryers"], linewidth=2, label="Dryers available"),
        Line2D([], [], color=COLORS["washers"], linestyle=(0, (4, 3)), alpha=0.6,
               label="Total washers (equipment sheet)"),
        Line2D([], [], color=COLORS["dryers"], linestyle=(0, (4, 3)), alpha=0.6,
               label="Total dryers (equipment sheet)"),
    ]
    title = ("Machines available" + (f" - {args.hall}" if args.hall else " per hall")
             + f"  ({data.index[0]:%Y-%m-%d} to {data.index[-1]:%Y-%m-%d}, {res_label})")
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, color=INK)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.94 if args.hall else 0.975),
               ncol=4, frameon=False, fontsize=9, labelcolor=INK_MUTED)
    fig.text(0.01, 0.005,
             "Available = total machines - machines running. "
             f"A start counts as running for {args.washer_minutes} min (washer) / "
             f"{args.dryer_minutes} min (dryer), or until that machine's next start. "
             "Gaps = hall not reporting that machine type yet.",
             fontsize=8, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.88 if args.hall else 0.95))
    fig.savefig(out_png, dpi=140)
    print(f"Wrote plot -> {out_png}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--usage", type=Path, default=DEFAULT_USAGE)
    p.add_argument("--equipment", type=Path, default=DEFAULT_EQUIPMENT)
    p.add_argument("--out-dir", type=Path, default=HERE)
    p.add_argument("--washer-minutes", type=int, default=45, help="washer cycle length")
    p.add_argument("--dryer-minutes", type=int, default=60, help="dryer cycle length")
    p.add_argument("--start", help="graph window start, e.g. 2026-10-20")
    p.add_argument("--end", help="graph window end, e.g. 2026-10-27")
    p.add_argument("--resample", default="auto",
                   help="graph resolution: auto (1h if window > 3 days else 1min), "
                        "or a pandas freq like 1min, 15min, 1h, 1D")
    p.add_argument("--hall", help="plot only this hall (equipment-sheet name, e.g. ISR)")
    p.add_argument("--no-show", action="store_true", help="don't open the plot window")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    equipment = load_equipment(args.equipment)
    df = load_usage(args.usage, equipment)

    # capacity = sum over locations that actually appear in the usage log
    used = df[["hall", "location"]].drop_duplicates()
    reporting = equipment.merge(used, left_on=["Hall", "Location"],
                                right_on=["hall", "location"])
    skipped = equipment.merge(used, left_on=["Hall", "Location"], right_on=["hall", "location"],
                              how="left", indicator=True).query("_merge == 'left_only'")
    if len(skipped):
        print("Equipment-sheet locations with no usage data (excluded): "
              + ", ".join(f"{h} / {l}" for h, l in zip(skipped.Hall, skipped.Location)))
    halls = list(dict.fromkeys(reporting["Hall"]))          # sheet order
    capacity = reporting.groupby("Hall", sort=False)[["washers_max", "dryers_max"]].sum()

    if args.hall and args.hall not in halls:
        raise SystemExit(f"--hall must be one of: {', '.join(halls)}")

    cycle = {"washers": args.washer_minutes, "dryers": args.dryer_minutes}
    counts, _ = running_counts(df, cycle, halls)

    # ---- invert: available = total machines - machines running
    available = pd.DataFrame(index=counts.index)
    for hall in halls:
        for cat in CATS:
            available[f"{hall}_{cat}_available"] = (capacity.loc[hall, f"{cat}_max"]
                                                    - counts[f"{hall}_{cat}"])

    # ---- outputs
    lookup_path = args.out_dir / "code_lookup.csv"
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pd.DataFrame(
        [("day_of_week", i, d) for i, d in enumerate(days)]
        + [("hall", i, h) for i, h in enumerate(halls)],
        columns=["column", "code", "name"],
    ).to_csv(lookup_path, index=False)
    print(f"Wrote code lookup -> {lookup_path}")

    csv_path = args.out_dir / "machine_counts_per_minute.csv"
    long = to_long(available, halls, capacity)
    print(f"Writing {len(long):,} rows (minute x hall) -> {csv_path} ...")
    long.to_csv(csv_path, index=False, na_rep="")

    # ---- summary + capacity sanity check
    rows, over = [], []
    for hall in halls:
        row = {"hall": hall}
        for cat in CATS:
            s = counts[f"{hall}_{cat}"].dropna()
            mx = capacity.loc[hall, f"{cat}_max"]
            row[f"{cat}_total"] = mx
            row[f"{cat}_min_avail"] = int(mx - s.max()) if len(s) else None
            row[f"{cat}_%none_avail"] = round(100 * (s >= mx).mean(), 2) if len(s) and mx else None
            if len(s) and (s > mx).any():
                over.append(f"{hall} {cat}: {(s > mx).sum():,} min above max {mx} (peak {int(s.max())})")
        rows.append(row)
    print("\n" + pd.DataFrame(rows).set_index("hall").to_string())
    print("\nCapacity check: " + ("all counts within equipment-sheet max." if not over
                                  else "EXCEEDED\n  " + "\n  ".join(over)))

    suffix = f"_{args.hall.replace(' ', '_')}" if args.hall else "_per_hall"
    plot(available, capacity, halls, args, args.out_dir / f"machine_counts{suffix}.png")


if __name__ == "__main__":
    main()
