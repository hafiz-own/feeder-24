"""Stage 1 of the FEEDER-24 pipeline: load and clean any folder laid out like data/train or data/test.

Training, submissions and app.py all call load_folder(), so every folder is cleaned the same way.
Every rule is row-wise or looks only at the same feeder's nearby hours: nothing is fitted on the training set.

    uv run python src/feeder.py --check                  # asserts + counts on data/train and data/test
    uv run python src/feeder.py data/train --save outputs/clean
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

H = pd.Timedelta(hours=1)
UNLOGGED_AS_OFF = False  # tested 16:49: no change on common rows (0.3337 vs 0.3337), not kept
UTC_TO_PKT = pd.Timedelta(hours=5)  # meter ts is UTC, everything else PKT
KW_FACTOR = 20  # a reading above 20 x capacity cannot be MW, so it is kW
SPIKE_FACTOR = 1.5  # after the kW fix, load above 1.5 x capacity is a bad reading
STUCK_RUN = 6  # this many identical nonzero readings in a row means a frozen meter
LEAKY = ["complaints_24h"]  # train archive includes complaints caused by the trip itself: never a feature
FLAGS = ["gap", "kw_fixed", "link_drop", "stuck", "spike", "pickup"]


def _read(folder, name, required=True):
    path = Path(folder) / name
    if not path.exists():
        if required:
            raise FileNotFoundError(f"{name} is missing from {folder}")
        return None
    return pd.read_csv(path)


def _need(frame, name, cols):
    missing = set(cols) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} lacks columns: {sorted(missing)}")


def spread(events, keys):
    """Spread [a, b) intervals over the clock hours they touch: one row per key and hour, frac = share of hour covered."""
    if events.empty:
        return pd.DataFrame(columns=keys + ["ts", "frac"])
    start = events.a.dt.floor("h")
    n = ((events.b - start) / H).apply(np.ceil).clip(lower=1).astype(int)
    rep = events.loc[events.index.repeat(n)].copy()
    rep["ts"] = start.loc[rep.index] + rep.groupby(level=0).cumcount() * H
    rep["frac"] = (np.minimum(rep.b, rep.ts + H) - np.maximum(rep.a, rep.ts)) / H
    out = rep[rep.frac > 0].groupby(keys + ["ts"]).frac.sum().clip(upper=1)
    return out.reset_index()


def clean_sheds(raw, keys):
    _need(raw, "shedding_log.csv", ["feeder_id", "date", "start_time", "end_time"])
    s = raw.drop_duplicates().copy()
    day = pd.to_datetime(s.date, format="%d/%m/%Y", errors="coerce")  # typed by hand as dd/mm/yyyy
    day = day.fillna(pd.to_datetime(s.date, dayfirst=True, errors="coerce", format="mixed"))
    s["a"] = day + pd.to_timedelta(s.start_time.str.strip() + ":00", errors="coerce")
    s["b"] = day + pd.to_timedelta(s.end_time.str.strip() + ":00", errors="coerce")
    s.loc[s.b <= s.a, "b"] += pd.Timedelta(days=1)  # slot runs past midnight
    return s.dropna(subset=["a", "b"])[keys + ["a", "b"]]


def clean_trips(raw, keys):
    _need(raw, "trip_log.csv", ["feeder_id", "trip_time", "restored_time"])
    t = raw.drop_duplicates().copy()
    t["a"] = pd.to_datetime(t.trip_time, errors="coerce")
    t["b"] = pd.to_datetime(t.restored_time, errors="coerce")
    t["b"] = t.b.where(t.b > t.a, t.a + H)  # shortcut: missing or bad restore time counts as 1 h, upgrade if it ever occurs
    t["cause"] = t.cause.fillna("unknown") if "cause" in t else "unknown"
    return t.dropna(subset=["a"])[keys + ["a", "b", "cause"]]


def clean_meter(raw, keys, feeders):
    """Rules 1 to 4 and 8 to 10: UTC to PKT, duplicates, kW, full hourly grid, dropped links, stuck, spikes."""
    _need(raw, "meter_readings.csv", ["feeder_id", "ts", "load", "voltage_kv"])
    m = raw.drop_duplicates().copy()
    m["ts"] = pd.to_datetime(m.ts) + UTC_TO_PKT
    m = m.drop_duplicates(keys + ["ts"]).sort_values(keys + ["ts"])
    cap = m.feeder_id.map(feeders.capacity_mw)
    nonzero = m.load.where(m.load > 0)
    med = nonzero.groupby([m[k] for k in keys]).transform(lambda s: s.rolling(24, center=True, min_periods=1).median())
    kw_stretch = med > KW_FACTOR * cap
    # in a kW stretch, a reading under 2 x capacity is either an MW reading next to the switch or a near-zero kW
    # reading in an outage: cannot tell, so it becomes missing
    m["ambiguous"] = kw_stretch & (m.load > 0) & (m.load <= 2 * cap)
    m["kw_fixed"] = (kw_stretch & (m.load > 2 * cap)) | (m.load > KW_FACTOR * cap)
    m["load"] = m.load.where(~m.kw_fixed, m.load / 1000)

    # full hourly grid per series, starting at the feeder's commissioning date
    span_keys = [k for k in keys if k != "feeder_id"]
    lo = m.ts.min().floor("D") if not span_keys else m.groupby(span_keys).ts.transform("min").dt.floor("D")
    hi = m.ts.max().floor("D") if not span_keys else m.groupby(span_keys).ts.transform("max").dt.floor("D")
    m["lo"], m["hi"] = lo, hi + pd.Timedelta(hours=23)
    spans = m.groupby(span_keys or (lambda _: 0))[["lo", "hi"]].first().reset_index(drop=not span_keys)
    grids = []
    for sp in spans.itertuples(index=False):
        for fid, f in feeders.iterrows():
            start = max(sp.lo, f.commissioned)
            if start > sp.hi:
                continue
            g = pd.DataFrame({"ts": pd.date_range(start, sp.hi, freq="h")})
            g["feeder_id"] = fid
            for k in span_keys:
                g[k] = getattr(sp, k)
            grids.append(g)
    grid = pd.concat(grids, ignore_index=True)
    m = grid.merge(m.drop(columns=["lo", "hi"]), on=keys + ["ts"], how="left")
    m["gap"] = m.load.isna()
    m["kw_fixed"] = m.kw_fixed.fillna(False).astype(bool)

    # frozen meter: identical nonzero value repeated, keep only the first of the run
    new_run = m.load.ne(m.groupby(keys).load.shift()) | m.load.isna()
    run_id = new_run.cumsum()
    run_len = m.groupby(run_id).load.transform("size")
    m["stuck"] = (run_len >= STUCK_RUN) & (m.load > 0) & ~new_run
    m["spike"] = (m.load > SPIKE_FACTOR * m.feeder_id.map(feeders.capacity_mw)) | m.ambiguous.fillna(False).astype(bool)
    return m.drop(columns="ambiguous")


def add_outages(m, sheds, trips, keys):
    """Rules 5 to 8 and 11: outage share per hour, pick-up after an outage, dropped links, demand target."""
    for name, ev in [("shed_frac", sheds), ("trip_frac", trips)]:
        frac = spread(ev, keys).rename(columns={"frac": name})
        m = m.merge(frac, on=keys + ["ts"], how="left")
        m[name] = m[name].fillna(0.0)
    m["off_frac"] = (m.shed_frac + m.trip_frac).clip(upper=1)
    off = m.off_frac > 0
    zero = (m.load == 0) & ~off  # zero reading, voltage 0, nothing logged
    # unlogged sheds look like logged ones (non-critical only, 19-22 h, 1-2 h runs, 1.22x surge after): count them
    # as off for the pick-up rule, so the hour after is not taken as demand (audit agent_traps.md)
    down = off | zero if UNLOGGED_AS_OFF else off
    grp = [m[k] for k in keys]
    prev_off = down.groupby(grp).shift(fill_value=False)
    # length of the outage run that ends just before each hour (k for the pick-up rule, capped at 3)
    run = down.groupby(grp + [(~down).cumsum()]).cumsum()
    m["pickup"] = ~down & prev_off
    m["pickup_k"] = run.groupby(grp).shift(fill_value=0).where(m.pickup, 0).clip(upper=3).astype(int)
    m["link_drop"] = zero
    bad = m.gap | m.link_drop | m.stuck | m.spike
    m["load_clean"] = m.load.where(~bad)  # what flowed, bad readings removed (outage hours stay as recorded)
    m["demand"] = m.load_clean.where(~off & ~m.pickup)  # Task B target: only hours the feeder was fully on
    return m


def load_folder(folder, static="data"):
    """Clean every table in a train- or test-like folder. feeders.csv and calendar.csv come from the folder or `static`."""
    folder = Path(folder)
    side = lambda name: _read(folder, name, required=False) if (folder / name).exists() else _read(static, name)
    feeders = side("feeders.csv")
    _need(feeders, "feeders.csv", ["feeder_id", "grid_station", "critical", "capacity_mw", "priority_weight", "commissioned"])
    feeders["commissioned"] = pd.to_datetime(feeders.commissioned)
    feeders = feeders.set_index("feeder_id")
    calendar = side("calendar.csv")
    calendar["date"] = pd.to_datetime(calendar.date)

    meter_raw = _read(folder, "meter_readings.csv")
    keys = ["window_id", "feeder_id"] if "window_id" in meter_raw else ["feeder_id"]
    unknown = set(meter_raw.feeder_id) - set(feeders.index)
    if unknown:
        raise ValueError(f"meter_readings.csv has feeders not in feeders.csv: {sorted(unknown)[:5]}")
    sheds = clean_sheds(_read(folder, "shedding_log.csv"), keys)
    trips = clean_trips(_read(folder, "trip_log.csv"), keys)
    hourly = add_outages(clean_meter(meter_raw, keys, feeders), sheds, trips, keys)
    hourly["grid_station"] = hourly.feeder_id.map(feeders.grid_station)
    # a feeder commissioned later on the same station may have taken load from its neighbours (F40 from F12)
    newest = feeders.groupby("grid_station").commissioned.max()
    hourly["after_station_change"] = hourly.ts >= hourly.grid_station.map(newest)

    weather = _read(folder, "weather.csv")
    _need(weather, "weather.csv", ["ts_local", "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"])
    weather["ts"] = pd.to_datetime(weather.ts_local)
    weather = weather.drop(columns="ts_local").drop_duplicates([k for k in keys if k != "feeder_id"] + ["ts"])

    out = dict(hourly=hourly, sheds=sheds, trips=trips, weather=weather, feeders=feeders, calendar=calendar, keys=keys)
    for key, name in [("labels", "task_a_labels.csv"), ("rows_a", "task_a_rows.csv"), ("rows_b", "task_b_rows.csv"),
                      ("supply", "station_supply.csv")]:
        frame = _read(folder, name, required=False)
        if frame is not None:
            frame["date"] = pd.to_datetime(frame.date)
            out[key] = frame
    return out


def summary(h):
    """Rows touched by each rule."""
    s = {f: int(h[f].sum()) for f in FLAGS}
    s.update(rows=len(h), outage_hours=int((h.off_frac > 0).sum()), demand_hours=int(h.demand.notna().sum()))
    return s


def _check():
    # unit cases for the hourly spreading
    keys = ["feeder_id"]
    s = clean_sheds(pd.DataFrame({"feeder_id": ["F01", "F01"], "date": ["01/07/2026", "02/07/2026"],
                                  "start_time": ["23:00", "13:30"], "end_time": ["00:00", "14:30"]}), keys)
    sp = spread(s, keys).set_index("ts").frac
    assert sp[pd.Timestamp("2026-07-01 23:00")] == 1 and len(sp) == 3, sp
    assert sp[pd.Timestamp("2026-07-02 13:00")] == 0.5 and sp[pd.Timestamp("2026-07-02 14:00")] == 0.5, sp
    assert pd.Timestamp("2025-02-28 19:00") + UTC_TO_PKT == pd.Timestamp("2025-03-01 00:00")

    for folder in ["data/train", "data/test"]:
        d = load_folder(folder)
        h, keys = d["hourly"], d["keys"]
        assert not h.duplicated(keys + ["ts"]).any(), "duplicate feeder-hours"
        cap = h.feeder_id.map(d["feeders"].capacity_mw)
        assert not (h.load_clean > SPIKE_FACTOR * cap).any(), "spike left"
        assert h.demand[h.off_frac > 0].isna().all(), "demand set in an outage hour"
        print(folder, summary(h))
    w0 = h[h.window_id == 0]
    assert len(w0) == 40 * 168, len(w0)
    assert (w0.ts.max() + H).normalize() == d["rows_b"].query("window_id == 0").date.iloc[0], "history must end at target day"
    print("checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", default="data/train")
    p.add_argument("--save", help="write cleaned tables as parquet to this folder")
    p.add_argument("--check", action="store_true", help="run asserts on data/train and data/test")
    a = p.parse_args()
    if a.check:
        _check()
    else:
        d = load_folder(a.folder)
        print(summary(d["hourly"]))
        if a.save:
            Path(a.save).mkdir(parents=True, exist_ok=True)
            for k, v in d.items():
                if isinstance(v, pd.DataFrame):
                    v.to_parquet(Path(a.save) / f"{k}.parquet")
            print("saved to", a.save)
