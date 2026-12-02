"""Rotation tie-break test: among lowest-weight candidates that cover the gap, prefer least-shed-so-far."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import load, log
from fit import supply_profiles
from pipeline import MAX_DAY, MAX_RUN, PICKUP, replay_station_day, hour_shape

import json
from fit import cv_b
c = load(); fb = c["fb"]
params = json.load(open("outputs/runs/params_v2.json"))
shape = hour_shape(fb)
b = cv_b(fb, params["b"], shape)  # b_smooth_v1 forecasts
fb = fb.assign(pb=b["pb"], base=b["base"])
log(f"B rmse {b['rmse']:.4f}")


def plan_rot(F, S, weight, critical, margin, mode):
    n = len(F); shed = np.zeros((n, 24), bool); run = np.zeros(n, int); total = np.zeros(n, int)
    for t in range(24):
        need = F[:, t] * margin * (1 + PICKUP * np.minimum(run, 3))
        on = np.ones(n, bool)
        for relax in range(3):
            while need[on].sum() > S[t]:
                ok = on & ~critical & ((run < MAX_RUN) | (relax >= 1)) & ((total < MAX_DAY) | (relax >= 2))
                if not ok.any():
                    break
                cand = np.flatnonzero(ok)
                cand = cand[weight[cand] == weight[cand].min()]
                gap = need[on].sum() - S[t]
                covers = cand[need[cand] >= gap]
                if mode == "rot" and len(covers):
                    pick = covers[np.lexsort((need[covers], total[covers]))[0]]  # least shed so far, then smallest
                elif mode == "rot" :
                    pick = cand[np.lexsort((-need[cand], total[cand]))[0]]
                else:
                    pick = covers[np.argmin(need[covers])] if len(covers) else cand[np.argmax(need[cand])]
                on[pick] = False
            if need[on].sum() <= S[t]:
                break
        if need[on].sum() > S[t]:
            on[:] = True
        shed[:, t] = ~on; run = np.where(on, 0, run + 1); total += ~on
    return shed


v = fb[fb.fold != ""].copy(); v["known"] = v.demand.notna(); v["real"] = np.where(v.known, v.demand, v.pb)
days = []
for (_, date), g in v.groupby(["grid_station", "date"], observed=True):
    piv = lambda col: g.pivot_table(index="feeder_id", columns="hour", values=col, observed=True).reindex(columns=range(24)).fillna(0)
    F = piv("pb"); meta = g.drop_duplicates("feeder_id").set_index("feeder_id").loc[F.index]
    days.append((g.fold.iloc[0], F.to_numpy(), piv("real").loc[F.index].to_numpy(), piv("base").sum().to_numpy(),
                 meta.priority_weight.to_numpy(), meta.critical.to_numpy().astype(bool)))
prof = supply_profiles(shape)
rows = []
for seed in range(3):
    pick = np.random.default_rng(seed).integers(len(prof), size=len(days))
    for (fold, F, D, sb, w, cr), i in zip(days, pick):
        S = sb * prof[i]
        r = {"fold": fold}
        for m in (1.0, 1.05, 1.10):
            for mode in ("greedy", "rot"):
                comp = replay_station_day(plan_rot(F, S, w, cr, m, mode), D, S, w, cr)
                r[f"{mode}_{m}"] = sum(comp.values()); r[f"{mode}_{m}_pen"] = comp["daily"] + comp["run"]
        rows.append(r)
r = pd.DataFrame(rows)
cols = [c for c in r.columns if c != "fold" and not c.endswith("_pen")]
print(r[cols].mean().round(1).to_string())
print("penalties:", r[[c for c in r.columns if c.endswith("_pen")]].mean().round(1).to_dict())
print(r.groupby("fold")[["greedy_1.05", "rot_1.05", "rot_1.0", "rot_1.1"]].mean().round(1).to_string())
