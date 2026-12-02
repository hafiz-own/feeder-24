"""MVP entry point: run the frozen models on a folder laid out like data/test.

    uv run python src/predict.py data/test --out outputs/demo            # model in models/final/
Writes submission_a.csv, submission_b.csv, submission_c.csv and report.json (per window and station: hourly
forecast vs supply, shed grid, expected plan cost, trip risk per feeder and block) for the React app or Streamlit.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import predict_folder, replay_station_day, submissions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def report(table):
    """Nested dict for the UI. Expected cost = the plan replayed on our own forecast (real demand is unknown)."""
    out = []
    for (win, gs, date), g in table.groupby(["window_id", "grid_station", "date"], observed=True):
        piv = lambda c: g.pivot_table(index="feeder_id", columns="hour", values=c, observed=True).reindex(columns=range(24))
        dem, shed, prob = piv("demand_mw").fillna(0), piv("shed").fillna(0).astype(int), piv("trip_prob")
        meta = g.drop_duplicates("feeder_id").set_index("feeder_id").loc[dem.index]
        sup = g.drop_duplicates("hour").set_index("hour").available_mw.reindex(range(24)).to_numpy() \
            if "available_mw" in g else None
        cost = None
        if sup is not None:
            parts = replay_station_day(shed.to_numpy().astype(bool), dem.to_numpy(), sup,
                                       meta.priority_weight.to_numpy(), meta.critical.to_numpy().astype(bool))
            cost = {k: round(v, 1) for k, v in parts.items()} | {"total": round(sum(parts.values()), 1)}
        out.append({
            "window_id": int(win), "grid_station": str(gs), "date": str(date.date()),
            "forecast_mw": dem.sum().round(3).tolist(),
            "supply_mw": None if sup is None else np.round(sup, 3).tolist(),
            "served_mw": (dem * (1 - shed)).sum().round(3).tolist(),
            "expected_cost": cost,
            "feeders": [{"feeder_id": str(f), "critical": bool(meta.loc[f].critical),
                         "priority_weight": float(meta.loc[f].priority_weight),
                         "demand_mw": dem.loc[f].round(3).tolist(), "shed": shed.loc[f].tolist(),
                         "trip_prob_block": [round(float(prob.loc[f, h]), 4) for h in (0, 6, 12, 18)]}
                        for f in dem.index]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder like data/test (task_a_rows.csv, task_b_rows.csv, station_supply.csv, history)")
    ap.add_argument("--run", default=str(ROOT / "models/final"), help="model folder (bundle.json, model_a.txt, model_b.txt)")
    ap.add_argument("--out", default=str(ROOT / "outputs/demo"))
    ap.add_argument("--static", default=str(ROOT / "data"), help="folder with feeders.csv and calendar.csv")
    args = ap.parse_args()
    t0 = time.monotonic()
    try:
        table = predict_folder(args.folder, args.run, args.static)
    except (FileNotFoundError, KeyError, ValueError) as e:  # readable message for the engineer, not a traceback
        sys.exit(f"Cannot read {args.folder}: {e}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for t, frame in zip("abc", submissions(table)):
        frame.to_csv(out / f"submission_{t}.csv", index=False)
    sup_file = Path(args.folder) / "station_supply.csv"
    if sup_file.exists():
        sup = pd.read_csv(sup_file, parse_dates=["date"])
        table = table.merge(sup, on=["window_id", "grid_station", "date", "hour"], how="left")
    rep = report(table)
    (out / "report.json").write_text(json.dumps({"seconds": round(time.monotonic() - t0, 1), "stations": rep}))
    print(f"{len(rep)} station-days, {len(table)} rows -> {out} in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
