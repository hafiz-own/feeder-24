"""Submission with C from the MILP planner (validated margin 1.05) on the final model's demand; A and B unchanged."""
import sys, time
from multiprocessing import get_context
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import plan_c, predict_folder, replay_station_day, submissions

def one(args):
    g, s = args
    return plan_c(g, g.demand_mw, s, 1.05, "milp")

if __name__ == "__main__":
    t0 = time.monotonic()
    out = predict_folder(ROOT / "data/test", ROOT / "models/final", ROOT / "data")
    greedy = out.shed.copy()
    sup = pd.read_csv(ROOT / "data/test/station_supply.csv", parse_dates=["date"])
    keys = ["window_id", "grid_station", "date"]
    tasks = [(g, sup[(sup.window_id == k[0]) & (sup.grid_station == k[1]) & (sup.date == k[2])])
             for k, g in out.groupby(keys, observed=True)]
    with get_context("spawn").Pool(18) as pool:
        out["shed"] = pd.concat(pool.map(one, tasks, chunksize=1)).reindex(out.index).astype(int)
    d = ROOT / "outputs/submission_milp"; d.mkdir(parents=True, exist_ok=True)
    for t, f in zip("abc", submissions(out)):
        f.to_csv(d / f"submission_{t}.csv", index=False)
    assert not out[out.critical.astype(bool)].shed.any()
    for name, col in [("greedy", greedy), ("milp", out.shed)]:  # expected cost on our own forecast
        tot = {}
        for k, g in out.assign(p=col).groupby(keys, observed=True):
            piv = lambda c: g.pivot_table(index="feeder_id", columns="hour", values=c, observed=True).reindex(columns=range(24)).fillna(0)
            D = piv("demand_mw"); m = g.drop_duplicates("feeder_id").set_index("feeder_id").loc[D.index]
            S = sup[(sup.window_id == k[0]) & (sup.grid_station == k[1])].set_index("hour").available_mw.reindex(range(24)).to_numpy()
            for r, v in replay_station_day(piv("p").to_numpy().astype(bool), D.to_numpy(), S, m.priority_weight.to_numpy(), m.critical.to_numpy().astype(bool)).items():
                tot[r] = tot.get(r, 0) + v
        print(name, {r: round(v) for r, v in tot.items()}, "total", round(sum(tot.values())), "shed share", round(col.mean(), 3))
    print("changed hours", int((out.shed != greedy).sum()), "took", round(time.monotonic() - t0), "s")
