"""M1: Task C audit. Cost breakdown, give-up rule, greedy vs exact MILP, supply realism, per-hour margin.
Writes outputs/audit/m1.json."""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from common import OUT, ROOT, load, log, progress

sys.path.insert(0, str(ROOT / "src"))
from fit import supply_profiles  # noqa: E402
from pipeline import MAX_DAY, MAX_RUN, PICKUP, plan_station_day, replay_station_day  # noqa: E402

c = load()
fb = c["fb"]
MARGIN = c["bundle"]["margin"]
res = {}


# ---------- planner variants (copy of plan_station_day with the give-up branch as an option) ----------
def plan_variant(F, S, weight, critical, margin, giveup="nothing", stats=None):
    n = len(F)
    shed = np.zeros((n, 24), bool)
    run, total = np.zeros(n, int), np.zeros(n, int)
    for t in range(24):
        def attempt(m):
            need = F[:, t] * m * (1 + PICKUP * np.minimum(run, 3))
            on = np.ones(n, bool)
            for relax in range(3):
                while need[on].sum() > S[t]:
                    ok = on & ~critical & ((run < MAX_RUN) | (relax >= 1)) & ((total < MAX_DAY) | (relax >= 2))
                    if not ok.any():
                        break
                    cand = np.flatnonzero(ok)
                    cand = cand[weight[cand] == weight[cand].min()]
                    covers = cand[need[cand] >= need[on].sum() - S[t]]
                    on[covers[np.argmin(need[covers])] if len(covers) else cand[np.argmax(need[cand])]] = False
                if need[on].sum() <= S[t]:
                    break
            return on, need[on].sum() <= S[t]
        on, fits = attempt(margin)
        if not fits:
            if stats is not None:
                stats["giveup_hours"] += 1
            if giveup == "nothing":
                on[:] = True
            elif giveup == "retry":  # retry at margin 1.0; if still no fit, shed nothing
                on, fits1 = attempt(1.0)
                if not fits1:
                    on[:] = True
            elif giveup == "max":  # retry at 1.0; if still no fit, keep the maximum shed (hope forecast is high)
                on, _ = attempt(1.0)
        shed[:, t] = ~on
        run = np.where(on, 0, run + 1)
        total += ~on
    return shed


assert all((plan_variant(F, S, w, cr, m) == plan_station_day(F, S, w, cr, m)).all()
           for F, S, w, cr, m in [(np.random.default_rng(i).uniform(0, 5, (8, 24)),
                                   np.random.default_rng(i + 9).uniform(10, 30, 24),
                                   np.array([1, 1, 2, 2, 3, 3, 5, 5.]), np.array([0, 0, 0, 0, 0, 0, 1, 1], bool),
                                   1.05) for i in range(20)]), "plan_variant('nothing') must equal plan_station_day"


# ---------- exact MILP ----------
def milp_plan(D, S, weight, critical, time_limit=5.0):
    """Minimise the replay cost exactly (draws from D). Returns shed bool (n x 24)."""
    n = len(D)
    N = n * 24
    # variables: s (N), y1,y2,y3 (3N pick-up), r (N run penalty), d (n daily), o (24 overload)
    iS, iY, iR, iD, iO = 0, N, 4 * N, 5 * N, 5 * N + n
    nv = iO + 24
    idx = lambda i, t: i * 24 + t
    cost = np.zeros(nv)
    for i in range(n):
        for t in range(24):
            cost[iS + idx(i, t)] = weight[i] * D[i, t]
    cost[iR:iR + N] = 15.0
    cost[iD:iD + n] = 15.0
    cost[iO:iO + 24] = (D * weight[:, None]).sum(axis=0)
    rows, lb, ub = [], [], []
    A = lil_matrix((N * 4 + n + 24, nv))
    r = 0
    for i in range(n):
        for t in range(24):
            s = lambda k: iS + idx(i, t - k) if t - k >= 0 else None
            # y_k >= s_{t-1}+..+s_{t-k} - (k-1) - s_t   ->  y_k - sum + s_t >= -(k-1)
            for k in (1, 2, 3):
                A[r, iY + (k - 1) * N + idx(i, t)] = 1
                A[r, s(0)] += 1
                prev = [s(j) for j in range(1, k + 1)]
                if any(p is None for p in prev):
                    lb.append(-np.inf)  # not enough past hours: constraint inactive (y >= 0 suffices)
                else:
                    for p in prev:
                        A[r, p] += -1
                    lb.append(-(k - 1))
                ub.append(np.inf)
                r += 1
            # run: r_t >= s_t + s_{t-1} + s_{t-2} - 2
            A[r, iR + idx(i, t)] = 1
            if t >= 2:
                for j in range(3):
                    A[r, s(j)] += -1
                lb.append(-2)
            else:
                lb.append(-np.inf)
            ub.append(np.inf)
            r += 1
    for i in range(n):  # daily: d_i >= sum_t s - 6
        A[r, iD + i] = 1
        for t in range(24):
            A[r, iS + idx(i, t)] = -1
        lb.append(-MAX_DAY), ub.append(np.inf)
        r += 1
    big = (D * (1 + 3 * PICKUP)).sum(axis=0) + 1
    for t in range(24):  # draw: sum D(1-s) + 0.12 D (y1+y2+y3) <= S + M o
        for i in range(n):
            A[r, iS + idx(i, t)] = -D[i, t]
            for k in range(3):
                A[r, iY + k * N + idx(i, t)] = PICKUP * D[i, t]
        A[r, iO + t] = -big[t]
        lb.append(-np.inf), ub.append(S[t] - D[:, t].sum())
        r += 1
    lo, hi = np.zeros(nv), np.full(nv, np.inf)
    hi[iS:iS + N] = 1
    hi[iO:] = 1
    for i in np.flatnonzero(critical):
        hi[iS + i * 24: iS + i * 24 + 24] = 0
    integ = np.zeros(nv)
    integ[iS:iS + N] = 1
    integ[iO:] = 1
    sol = milp(cost, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integ, bounds=Bounds(lo, hi),
               options={"time_limit": time_limit, "disp": False})
    if sol.x is None:
        return None
    shed = sol.x[iS:iS + N].reshape(n, 24) > 0.5
    o = sol.x[iO:] > 0.5
    shed[:, o] = False  # shedding in an overload hour only adds cost
    return shed


# ---------- validation station-days (same construction as fit.choose_margin) ----------
v = fb[fb.fold != ""].copy()
v["known"] = ~v.demand.isna()
v["real"] = np.where(v.known, v.demand, v.pb)
days = []
for (gs, date), g in v.groupby(["grid_station", "date"], observed=True):
    piv = lambda col: g.pivot_table(index="feeder_id", columns="hour", values=col, observed=True).reindex(
        columns=range(24)).fillna(0)
    F = piv("pb")
    meta = g.drop_duplicates("feeder_id").set_index("feeder_id").loc[F.index]
    days.append(dict(fold=g.fold.iloc[0], gs=gs, date=date, F=F.to_numpy(), D=piv("real").loc[F.index].to_numpy(),
                     sb=piv("base").sum().to_numpy(), w=meta.priority_weight.to_numpy(),
                     crit=meta.critical.to_numpy().astype(bool), cover=g.known.mean(),
                     weekday=date.dayofweek < 5, juloct=date.month in (7, 8, 9, 10)))
prof = supply_profiles()
log(f"M1 start: {len(days)} station-days, {prof.shape[0]} supply profiles. Steps: 1-2 replays (3 seeds), 3 MILP, 4 supply, 5 per-hour margin")

# ---------- 1+2: cost breakdown and give-up variants (3 seeds, as choose_margin) ----------
recs = []
t0 = time.monotonic()
for seed in range(3):
    pick = np.random.default_rng(seed).integers(len(prof), size=len(days))
    for dd, i in progress(zip(days, pick), len(days), f"step 1-2 replays seed {seed + 1}/3", 230):
        S = dd["sb"] * prof[i]
        F, D, w, cr = dd["F"], dd["D"], dd["w"], dd["crit"]
        base = dict(seed=seed, fold=dd["fold"], weekday=dd["weekday"], juloct=dd["juloct"], cover=dd["cover"],
                    short_h_real=int((D.sum(0) > S).sum()), short_h_fc=int((F.sum(0) * MARGIN > S).sum()))
        plans = {"nothing": np.zeros_like(D, bool), "perfect_greedy": plan_station_day(D, S, w, cr, 1.0)}
        st = {"giveup_hours": 0}
        for m in (1.0, MARGIN, 1.10):
            plans[f"greedy_{m}"] = plan_variant(F, S, w, cr, m, "nothing", st if m == MARGIN else None)
            plans[f"retry_{m}"] = plan_variant(F, S, w, cr, m, "retry")
            plans[f"max_{m}"] = plan_variant(F, S, w, cr, m, "max")
        base["giveup_hours"] = st["giveup_hours"]
        for k, pl in plans.items():
            comp = replay_station_day(pl, D, S, w, cr)
            recs.append({**base, "plan": k, **comp, "total": sum(comp.values()), "shed_h": int(pl.sum())})
r = pd.DataFrame(recs)
r.to_pickle(OUT / "m1_costs.pkl")
log("step 1-2 done"); print("replays done", round(time.monotonic() - t0), "s", flush=True)
comp_cols = ["unserved", "overload", "critical", "daily", "run", "total", "shed_h"]
tab = r.groupby("plan")[comp_cols].mean().round(2)
res["cost_by_plan_per_station_day"] = tab.to_dict("index")
tl = r[r.weekday & r.juloct]
res["cost_by_plan_testlike_weekday_juloct"] = tl.groupby("plan").total.mean().round(2).to_dict()
res["cost_by_plan_per_fold"] = r.groupby(["fold", "plan"]).total.mean().round(2).unstack().to_dict("index")
g = r[r.plan == f"greedy_{MARGIN}"]
res["giveup"] = {"station_days_with_giveup_share": round(float((g.giveup_hours > 0).mean()), 4),
                 "giveup_hours_per_station_day": round(float(g.giveup_hours.mean()), 3),
                 "cost_on_giveup_days": {k: round(float(r[(r.plan == k) & r.index.isin(r.index)].loc[
                     r[(r.plan == k)].giveup_hours > 0].total.mean()), 2) for k in
                     [f"greedy_{MARGIN}", f"retry_{MARGIN}", f"max_{MARGIN}", "perfect_greedy", "nothing"]}}
print(tab.to_string(), flush=True)
print(json.dumps(res["giveup"]), flush=True)
(OUT / "m1.json").write_text(json.dumps(res, indent=2, default=str))

# ---------- 3: greedy vs MILP, all station-days in parallel (one HiGHS solve uses one core) ----------
from multiprocessing import get_context
pick0 = np.random.default_rng(0).integers(len(prof), size=len(days))


def milp_day(j):
    dd, S = days[j], days[j]["sb"] * prof[pick0[j]]
    F, D, w, cr = dd["F"], dd["D"], dd["w"], dd["crit"]
    cost = lambda pl: sum(replay_station_day(pl, D, S, w, cr).values())
    pm, pf = milp_plan(D, S, w, cr), milp_plan(F * MARGIN, S, w, cr)
    comp = replay_station_day(pf, D, S, w, cr) if pf is not None else {}
    return {"fold": dd["fold"], "perfect_greedy": cost(plan_station_day(D, S, w, cr, 1.0)),
            "perfect_milp": cost(pm) if pm is not None else np.nan,
            "fc_greedy": cost(plan_station_day(F, S, w, cr, MARGIN)),
            "fc_milp": cost(pf) if pf is not None else np.nan,
            **{f"fc_milp_{k}": v for k, v in comp.items()}}


t0 = time.monotonic()
with get_context("fork").Pool(18) as pool:
    mrecs = list(progress(pool.imap_unordered(milp_day, range(len(days)), chunksize=4), len(days),
                          "step 3 MILP (18 workers)", 46))
# hand checks: MILP never worse than greedy on real demand, and replay agrees on simple cases
w3, cr3 = np.array([1.0, 2.0, 5.0]), np.array([False, False, True])
D3 = np.tile([[2.0], [2.0], [1.0]], 24)
S3 = np.full(24, 4.0)  # one feeder must be off every hour; cheapest with rotation
p = milp_plan(D3, S3, w3, cr3)
cm, cg = sum(replay_station_day(p, D3, S3, w3, cr3).values()), sum(
    replay_station_day(plan_station_day(D3, S3, w3, cr3, 1.0), D3, S3, w3, cr3).values())
print("hand case milp", cm, "greedy", cg)
assert cm <= cg + 1e-6
m = pd.DataFrame(mrecs)
m.to_pickle(OUT / "m1_milp.pkl")
res["milp_vs_greedy"] = {"station_days": len(m), "mean": m.drop(columns="fold").mean().round(2).to_dict(),
                         "milp_worse_than_greedy_on_real_demand": int((m.perfect_milp > m.perfect_greedy + 1e-6).sum()),
                         "seconds": round(time.monotonic() - t0)}
print(json.dumps(res["milp_vs_greedy"]), flush=True)
(OUT / "m1.json").write_text(json.dumps(res, indent=2, default=str))

log("step 3 done")
# ---------- 4: supply realism: test supply vs our simulated validation supply ----------
tab_te = c["table"]
fc_te = tab_te.groupby(["window_id", "grid_station", "hour"]).demand_mw.sum()
sup = c["test"]["supply"].set_index(["window_id", "grid_station", "hour"]).available_mw
ratio_te = (sup / fc_te).dropna()
sim = []
for dd, i in zip(days, np.random.default_rng(0).integers(len(prof), size=len(days))):
    S = dd["sb"] * prof[i]
    sim.append(S / np.maximum(dd["F"].sum(0), 1e-6))
sim = np.concatenate(sim)
q = [0.05, 0.1, 0.25, 0.5, 0.75]
res["supply_over_forecast"] = {"test_quantiles": dict(zip(map(str, q), np.quantile(ratio_te, q).round(3))),
                               "sim_quantiles": dict(zip(map(str, q), np.quantile(sim, q).round(3))),
                               "test_short_share(<1.05)": round(float((ratio_te < MARGIN).mean()), 4),
                               "sim_short_share(<1.05)": round(float((sim < MARGIN).mean()), 4),
                               "test_by_hour_median": ratio_te.groupby(level="hour").median().round(3).to_dict()}
print(json.dumps(res["supply_over_forecast"]), flush=True)

# ---------- 5: station-level forecast error by hour; per-hour margin ----------
sv = v[v.known].groupby(["grid_station", "date", "hour"], observed=True).agg(real=("demand", "sum"), fc=("pb", "sum"))
sv["rel"] = sv.real / sv.fc
byh = sv.groupby(level="hour").rel.agg(["mean", "std", lambda x: x.quantile(0.9)]).round(3)
byh.columns = ["mean", "std", "q90"]
res["station_rel_error_by_hour"] = byh.to_dict("index")
res["station_bias_overall"] = round(float(sv.real.sum() / sv.fc.sum()), 4)
sd = byh["std"].to_numpy()
recs2 = []
for seed in range(3):
    pick = np.random.default_rng(seed).integers(len(prof), size=len(days))
    for dd, i in progress(zip(days, pick), len(days), f"step 5 per-hour margin seed {seed + 1}/3", 230):
        S = dd["sb"] * prof[i]
        F, D, w, cr = dd["F"], dd["D"], dd["w"], dd["crit"]
        row = {"seed": seed, "fold": dd["fold"]}
        for k in (0.0, 0.25, 0.5, 0.75, 1.0):
            Fk = F * (1 + k * sd)[None, :]  # hour-specific margin = 1 + k x station error sd at that hour
            row[f"k{k}"] = sum(replay_station_day(plan_variant(Fk, S, w, cr, 1.0, "max"), D, S, w, cr).values())
        row["flat_max"] = sum(replay_station_day(plan_variant(F, S, w, cr, MARGIN, "max"), D, S, w, cr).values())
        recs2.append(row)
r2 = pd.DataFrame(recs2)
res["per_hour_margin"] = {"mean": r2.drop(columns=["seed", "fold"]).mean().round(2).to_dict(),
                          "per_fold": r2.drop(columns="seed").groupby("fold").mean().round(2).to_dict("index"),
                          "note": "k chosen on the same validation days; std from OOF residuals (optimistic)"}
print(json.dumps(res["per_hour_margin"]["mean"]), flush=True)
(OUT / "m1.json").write_text(json.dumps(res, indent=2, default=str))
log("M1 done")
