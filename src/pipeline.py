"""Stage 2 of the FEEDER-24 pipeline: features per (feeder, target day) from the 7 days before only, the Task B
baseline rule, the Task C shedding planner and predict_folder(), the one entry point for submissions and app.py.

Every train day is a pseudo-window: its features see days D-7 to D-1, exactly like a test window.

    uv run python src/pipeline.py --check     # asserts + fold sizes
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from feeder import load_folder  # noqa: E402

HIST = 7  # days of history in every test window
WEATHER = ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
FOLDS = {"jul_aug_2025": ("2025-07-01", "2025-08-31"), "sep_oct_2025": ("2025-09-01", "2025-10-31"),
         "may_jun_2026": ("2026-05-01", "2026-06-30")}
GAP = pd.Timedelta(days=7)  # training rows this close to a fold would use fold days as their history
MARGIN = 1.10  # placeholder until step 5 picks it on validation
PICKUP = 0.12  # demand x (1 + 0.12 k) in the first hour back after k shed hours (k <= 3)
MAX_RUN, MAX_DAY = 2, 6  # shed hours in a row, shed hours per day before penalties
FEATURES_A = ["feeder_id", "block", "dow", "is_holiday", "ramadan", "capacity_mw", "transformer_age_years",
              "loss_band", "category", "critical", "trips_7d", "trips_block_7d", "hours_since_trip", "trip_hours",
              "shed_hours", "bad_hours", "loadcap_mean", "loadcap_max", "volt_mean", "dem_mean_all", "temp_max",
              *WEATHER]
FEATURES_B = ["hour", "dow", "is_holiday", "ramadan", *WEATHER, "temp_max", "temp_delta", "lag1_ratio", "lag7_ratio",
              "med_ratio", "dem_n_h", "bad_hours", "shed_hours", "trip_hours", "feeder_id", "category", "capacity_mw",
              "loadcap_mean"]
MIN_BASE = 0.05  # MW; below this the ratio target explodes, so such rows are not trained on


def past(frame, keys, fn):
    """Per series, statistic over the HIST rows (days) before each row: never the row itself."""
    return frame.groupby(level=keys, group_keys=False).transform(
        lambda x: fn(x.shift(1).rolling(HIST, min_periods=1)))


def default_targets(d):
    keys = d["keys"]
    if "rows_b" in d:
        return d["rows_b"][keys + ["date"]].drop_duplicates()
    t = d["labels"][keys + ["date"]].drop_duplicates()
    start = d["hourly"].groupby(keys).ts.min().dt.normalize().rename("start")
    t = t.join(start, on=keys)
    return t[t.date >= t.start + pd.Timedelta(days=HIST)].drop(columns="start")  # needs 7 full days behind it


def build_features(d, targets=None):
    """fa: one row per (series, date, block) for Task A. fb: one row per (series, date, hour) for B and C."""
    keys, feeders = d["keys"], d["feeders"]
    targets = default_targets(d) if targets is None else targets
    h = d["hourly"].assign(date=lambda x: x.ts.dt.normalize(), hour=lambda x: x.ts.dt.hour)
    bad = h.gap | h.link_drop | h.stuck | h.spike
    h["loadcap"] = h.load_clean / h.feeder_id.map(feeders.capacity_mw)
    h["volt"] = h.voltage_kv.where(~bad & (h.off_frac == 0))
    h["bad"] = bad.astype(float)
    ix = keys + ["date"]

    dem = h.set_index(ix + ["hour"]).demand.unstack("hour").reindex(columns=range(24))
    start = dem.reset_index().groupby(keys).date.min()
    full = dem.index.union(pd.MultiIndex.from_frame(targets[ix])).sort_values()
    dem = dem.reindex(full)
    step = pd.Series(full.get_level_values("date"), index=full).groupby(level=keys).diff().dropna()
    assert (step == pd.Timedelta(days=1)).all(), "days are not consecutive within a series"

    day = h.groupby(ix).agg(dem_sum=("demand", "sum"), dem_n=("demand", "count"), lc_sum=("loadcap", "sum"),
                            lc_n=("loadcap", "count"), lc_max=("loadcap", "max"), v_sum=("volt", "sum"),
                            v_n=("volt", "count"), bad_hours=("bad", "sum"), shed_hours=("shed_frac", "sum"),
                            trip_hours=("trip_frac", "sum")).reindex(full)
    sums = past(day.drop(columns="lc_max").fillna(0), keys, lambda r: r.sum())
    f = pd.DataFrame(index=full)
    f["dem_mean_all"] = sums.dem_sum / sums.dem_n.replace(0, np.nan)
    f["loadcap_mean"] = sums.lc_sum / sums.lc_n.replace(0, np.nan)
    f["loadcap_max"] = past(day[["lc_max"]], keys, lambda r: r.max()).lc_max
    f["volt_mean"] = sums.v_sum / sums.v_n.replace(0, np.nan)
    f[["bad_hours", "shed_hours", "trip_hours"]] = sums[["bad_hours", "shed_hours", "trip_hours"]]

    tr = d["trips"].assign(date=lambda x: x.a.dt.normalize(), block=lambda x: x.a.dt.hour // 6)
    tb = tr.groupby(ix + ["block"]).size().unstack("block").reindex(index=full, columns=range(4)).fillna(0)
    tb = past(tb, keys, lambda r: r.sum())
    f["trips_7d"] = tb.sum(axis=1)

    t = targets[ix].drop_duplicates()
    t_ix = pd.MultiIndex.from_frame(t)
    # hours from the last trip start before 00:00 of day D, capped at the history length
    last = pd.merge_asof(t.sort_values("date"), tr[keys + ["a"]].sort_values("a"), left_on="date", right_on="a",
                         by=keys, allow_exact_matches=False)
    since = ((last.date - last.a) / pd.Timedelta(hours=1)).fillna(HIST * 24).clip(upper=HIST * 24)
    f["hours_since_trip"] = pd.Series(since.to_numpy(), index=pd.MultiIndex.from_frame(last[ix])).reindex(full)

    hourly = {"dem_mean_h": past(dem, keys, lambda r: r.mean()), "dem_med_h": past(dem, keys, lambda r: r.median()),
              "dem_n_h": past(dem.notna().astype(float), keys, lambda r: r.sum()),
              "dem_lag1_h": dem.groupby(level=keys).shift(1), "dem_lag7_h": dem.groupby(level=keys).shift(HIST),
              "demand": dem}  # demand on day D itself is the Task B target, never a feature
    fb = pd.concat({k: v.loc[t_ix].stack() for k, v in hourly.items()}, axis=1).reset_index()
    fb = fb.join(f.loc[t_ix], on=ix)
    fa = t.join(f, on=ix).merge(pd.DataFrame({"block": range(4)}), how="cross")
    fa["trips_block_7d"] = tb.loc[pd.MultiIndex.from_frame(fa[ix])].to_numpy()[np.arange(len(fa)), fa.block]
    fb["block"] = fb.hour // 6

    # day D itself: forecast weather (block means, smooth) and calendar are known the evening before
    w = d["weather"].assign(date=lambda x: x.ts.dt.normalize(), block=lambda x: x.ts.dt.hour // 6)
    wk = [k for k in keys if k != "feeder_id"]
    wb = w.groupby(wk + ["date", "block"])[WEATHER].mean().join(
        w.groupby(wk + ["date"]).temp_c.max().rename("temp_max"), on=wk + ["date"])
    td = w.groupby(wk + ["date"]).temp_c.mean()
    roll = lambda x: x.shift(1).rolling(HIST, min_periods=1).mean()
    hist = (td.groupby(level=wk).transform(roll) if wk else roll(td)).rename("temp_hist")  # train weather has no key
    wb = wb.join(hist)
    wb["temp_delta"] = wb.temp_c - wb.pop("temp_hist")
    cal = d["calendar"].set_index("date")[["is_holiday", "ramadan"]]
    stat = feeders[["grid_station", "capacity_mw", "transformer_age_years", "loss_band", "category", "critical",
                    "priority_weight"]]
    out = []
    for frame in (fa, fb):
        frame = frame.join(wb, on=wk + ["date", "block"]).join(cal, on="date").join(stat, on="feeder_id")
        frame["dow"] = frame.date.dt.day_of_week
        frame[["is_holiday", "ramadan"]] = frame[["is_holiday", "ramadan"]].fillna(0)
        for c, cats in [("feeder_id", feeders.index), ("loss_band", sorted(feeders.loss_band.unique())),
                        ("category", sorted(feeders.category.unique()))]:
            frame[c] = pd.Categorical(frame[c].astype(str), categories=list(cats))
        out.append(frame)
    fa, fb = out
    base = forecast_b(fb).where(lambda x: x >= MIN_BASE)
    for c in ("lag1", "lag7", "med"):  # trend within the week, relative to the B baseline
        fb[f"{c}_ratio"] = fb[f"dem_{c}_h"] / base
    if "labels" in d:
        fa = fa.merge(d["labels"][["feeder_id", "date", "block", "trip"]].assign(
            feeder_id=lambda x: pd.Categorical(x.feeder_id, categories=list(feeders.index))),
            on=["feeder_id", "date", "block"], how="left")
    return fa, fb


def folds(dates):
    """(name, train mask, valid mask) per season fold, with a 7-day gap on both sides of the valid block."""
    for name, (a, b) in FOLDS.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        yield name, ((dates < a - GAP) | (dates > b + GAP)).to_numpy(), dates.between(a, b).to_numpy()


def forecast_b(fb):
    """Baseline Task B: same-hour mean of the last 7 days, then the feeder's 7-day mean, then half its capacity."""
    return fb.dem_mean_h.fillna(fb.dem_mean_all).fillna(0.5 * fb.capacity_mw).astype(float)


LOADCAP = ["fc_cap_mean", "fc_cap_max", "fc_vs_7dmax"]  # A features from the target-day B forecast (17:15 test: AUC +0.011)


def add_loadcap(fa, fb, fc):
    """Per feeder-block: B forecast mean / capacity, max / capacity, max / 7-day max load."""
    key = ["window_id", "feeder_id", "date", "block"] if "window_id" in fa else ["feeder_id", "date", "block"]
    g = fb.assign(_fc=np.asarray(fc)).groupby(key, observed=True).agg(
        m=("_fc", "mean"), x=("_fc", "max"), cap=("capacity_mw", "first"), lc=("loadcap_max", "first")).reset_index()
    g["fc_cap_mean"], g["fc_cap_max"] = g.m / g.cap, g.x / g.cap
    g["fc_vs_7dmax"] = g.x / (g.lc * g.cap)
    out = fa.merge(g[key + LOADCAP], on=key, how="left")
    assert len(out) == len(fa), "load/capacity join changed the A rows"
    return out


SMOOTH_K = 5  # pseudo-days of the shape prior; audit: flat optimum for k 3 to 14


def hour_shape(fb):
    """Typical hourly shape per (category, hour): same-hour mean / feeder 7-day mean, rows with 7 clean days only."""
    full = fb[fb.dem_n_h == 7]
    s = (full.dem_mean_h / full.dem_mean_all).groupby([full.category.astype(str), full.hour], observed=True).mean()
    return {f"{c}|{h}": float(v) for (c, h), v in s.items()}


def smooth_base(fb, shape, k=SMOOTH_K):
    """B base: same-hour mean shrunk towards feeder mean x category shape when few clean days (n) are behind it."""
    prior = fb.dem_mean_all * pd.Series([shape.get(f"{c}|{h}", 1.0) for c, h in zip(fb.category.astype(str), fb.hour)],
                                        index=fb.index)
    n = fb.dem_n_h.fillna(0)
    b = (n * fb.dem_mean_h.fillna(0) + k * prior.fillna(fb.dem_mean_all)) / (n + k)
    return b.fillna(fb.dem_mean_all).fillna(0.5 * fb.capacity_mw).astype(float)


def plan_station_day(F, S, weight, critical, margin=MARGIN):
    """Greedy shed plan for one station-day. F: feeders x 24 forecast MW, S: 24 available MW. Returns bool shed."""
    n = len(F)
    shed = np.zeros((n, 24), bool)
    run, total = np.zeros(n, int), np.zeros(n, int)
    for t in range(24):
        need = F[:, t] * margin * (1 + PICKUP * np.minimum(run, 3))  # pick-up applies if a shed feeder comes back
        on = np.ones(n, bool)
        for relax in range(3):  # 0: all rules, 1: allow > 2 h in a row, 2: also > 6 h a day (each +15/h < overload)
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
        if need[on].sum() > S[t]:
            on[:] = True  # overload cannot be avoided: shedding would only add cost
        shed[:, t] = ~on
        run = np.where(on, 0, run + 1)
        total += ~on
    return shed


def plan_station_day_milp(F, S, weight, critical, margin=MARGIN, time_limit=3.0):
    """Exact shed plan: minimises the replay cost on F x margin (unserved, overload, pick-up, daily and run limits).
    Falls back to the greedy plan if HiGHS returns nothing."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    D = F * margin
    n = len(D)
    N = n * 24
    iS, iY, iR, iD, iO = 0, N, 4 * N, 5 * N, 5 * N + n  # shed, pick-up k=1..3, run penalty, daily penalty, overload
    nv = iO + 24
    idx = lambda i, t: i * 24 + t
    cost = np.zeros(nv)
    cost[iS:iS + N] = (weight[:, None] * D).ravel()
    cost[iR:iR + N] = 15.0
    cost[iD:iD + n] = 15.0
    cost[iO:] = (D * weight[:, None]).sum(axis=0)
    A = lil_matrix((N * 4 + n + 24, nv))
    lb, ub, r = [], [], 0
    for i in range(n):
        for t in range(24):
            for k in (1, 2, 3):  # y_k >= s(t-1)+..+s(t-k) - (k-1) - s(t): back after >= k shed hours
                A[r, iY + (k - 1) * N + idx(i, t)] = 1
                A[r, iS + idx(i, t)] += 1
                if t - k >= 0:
                    for j in range(1, k + 1):
                        A[r, iS + idx(i, t - j)] += -1
                    lb.append(-(k - 1))
                else:
                    lb.append(-np.inf)
                ub.append(np.inf)
                r += 1
            A[r, iR + idx(i, t)] = 1  # r >= s(t) + s(t-1) + s(t-2) - 2: third hour in a row and later
            if t >= 2:
                for j in range(3):
                    A[r, iS + idx(i, t - j)] += -1
                lb.append(-2)
            else:
                lb.append(-np.inf)
            ub.append(np.inf)
            r += 1
    for i in range(n):  # d >= shed hours - 6
        A[r, iD + i] = 1
        A[r, iS + i * 24: iS + i * 24 + 24] = -1
        lb.append(-MAX_DAY), ub.append(np.inf)
        r += 1
    big = (D * (1 + 3 * PICKUP)).sum(axis=0) + 1
    for t in range(24):  # draw incl. pick-up <= supply, unless the hour is written off as an overload
        for i in range(n):
            A[r, iS + idx(i, t)] = -D[i, t]
            for k in range(3):
                A[r, iY + k * N + idx(i, t)] = PICKUP * D[i, t]
        A[r, iO + t] = -big[t]
        lb.append(-np.inf), ub.append(S[t] - D[:, t].sum())
        r += 1
    hi = np.full(nv, np.inf)
    hi[iS:iS + N], hi[iO:] = 1, 1
    for i in np.flatnonzero(critical):
        hi[iS + i * 24: iS + i * 24 + 24] = 0
    integ = np.zeros(nv)
    integ[iS:iS + N], integ[iO:] = 1, 1
    sol = milp(cost, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integ, bounds=Bounds(np.zeros(nv), hi),
               options={"time_limit": time_limit, "mip_rel_gap": 0.01, "disp": False})
    if sol.x is None:
        return plan_station_day(F, S, weight, critical, margin)
    shed = sol.x[iS:iS + N].reshape(n, 24) > 0.5
    shed[:, sol.x[iO:] > 0.5] = False  # shedding in a written-off hour only adds cost
    return shed


def replay_station_day(shed, D, S, weight, critical):
    """Cost of a plan on real demand by the PDF's 6 rules. shed, D: feeders x 24; S: 24. Returns cost per rule.
    Our reading: overload hours do not count toward pick-up, daily or run limits; charges use real demand."""
    critical = critical.astype(bool)[:, None]
    shed = shed.astype(bool)
    cost = dict(unserved=0.0, overload=0.0, critical=30.0 * (shed & critical).sum(), daily=0.0, run=0.0)
    shed = shed & ~critical  # rule 4: the instruction is ignored
    k, run = np.zeros(len(D), int), np.zeros(len(D), int)
    for t in range(24):
        on = ~shed[:, t]
        draw = D[:, t] * (1 + PICKUP * np.minimum(k, 3))  # k > 0 only for a feeder coming back this hour
        if draw[on].sum() > S[t]:
            cost["overload"] += float((D[:, t] * weight).sum())  # rule 2: whole station lost, shed ones included
        else:
            cost["unserved"] += float((D[shed[:, t], t] * weight[shed[:, t]]).sum())
        k = np.where(shed[:, t], k + 1, 0)
        run = np.where(shed[:, t], run + 1, 0)
        cost["run"] += 15.0 * (run > MAX_RUN).sum()
    cost["daily"] = 15.0 * np.clip(shed.sum(axis=1) - MAX_DAY, 0, None).sum()
    return cost


def plan_c(fb, demand, supply, margin=MARGIN, planner="greedy"):
    """Shed 0/1 for every row of fb, planned per station-day on the demand forecast."""
    sk = [k for k in ["window_id"] if k in fb] + ["grid_station", "date"]
    s = supply.set_index(sk + ["hour"]).available_mw
    shed = pd.Series(0, index=fb.index)
    work = fb.assign(_d=demand.to_numpy())
    for key, g in work.groupby(sk, observed=True):
        F = g.pivot_table(index="feeder_id", columns="hour", values="_d", observed=True).reindex(columns=range(24))
        meta = g.drop_duplicates("feeder_id").set_index("feeder_id").loc[F.index]
        S = s.loc[key].reindex(range(24)).to_numpy()
        plan = (plan_station_day_milp if planner == "milp" else plan_station_day)(F.fillna(0).to_numpy(), S, meta.priority_weight.to_numpy(),
                                meta.critical.to_numpy().astype(bool), margin)
        flat = pd.DataFrame(plan.astype(int), index=F.index.astype(str), columns=range(24)).stack()
        shed.loc[g.index] = flat.loc[list(zip(g.feeder_id.astype(str), g.hour))].to_numpy()
    return shed


def _strcat(X):
    """CatBoost takes categories as strings."""
    X = X.copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].astype(str)
    return X


def predict_folder(folder, run, static="data"):
    """One hour-level table with all three answers for a test-like folder."""
    import lightgbm as lgb
    d = load_folder(folder, static)
    for name in ["rows_a", "rows_b"]:
        if name not in d:
            raise FileNotFoundError(f"{name.replace('rows', 'task')}_rows.csv is missing from {folder}")
    keys = d["keys"]
    fa, fb = build_features(d)
    run = Path(run)
    bundle = json.loads((run / "bundle.json").read_text())
    fb["demand_mw"] = smooth_base(fb, bundle["shape"], bundle["k"]) if "shape" in bundle else forecast_b(fb)
    if "model_b" in bundle:  # ratio model on top of the 7-day mean; older runs use the rule alone
        r_lgb = lgb.Booster(model_file=str(run / bundle["model_b"])).predict(fb[bundle["features_b"]])
        r = r_lgb
        if "model_b_cb" in bundle:  # B = mean of LightGBM and CatBoost ratios
            from catboost import CatBoostRegressor
            cb = CatBoostRegressor().load_model(str(run / bundle["model_b_cb"]))
            r = (r_lgb + cb.predict(_strcat(fb[bundle["features_b"]]))) / 2
        lgb_mw = (fb.demand_mw * r_lgb).clip(lower=0)
        fb["demand_mw"] *= r
    fb["demand_mw"] = fb.demand_mw.clip(lower=0)
    if set(LOADCAP) & set(bundle["features"]):  # A uses the B forecast, so B runs first
        fa = add_loadcap(fa, fb, lgb_mw)  # A was trained on LightGBM-only B forecasts
    fa["trip_prob"] = lgb.Booster(model_file=str(run / "model_a.txt")).predict(fa[bundle["features"]])
    fa["trip_flag"] = (fa.trip_prob >= bundle["threshold"]).astype(int)
    if "supply" in d:
        fb["shed"] = plan_c(fb, fb.demand_mw, d["supply"], bundle.get("margin", MARGIN), bundle.get("planner", "greedy"))
    ix = keys + ["date"]
    to_str = lambda x: x.assign(feeder_id=x.feeder_id.astype(str))
    fa = to_str(fa).merge(d["rows_a"][ix + ["block", "row_id"]].rename(columns={"row_id": "row_id_a"}),
                          on=ix + ["block"])
    out = to_str(fb).merge(d["rows_b"][ix + ["hour", "row_id"]].rename(columns={"row_id": "row_id_b"}),
                           on=ix + ["hour"])
    out = out.merge(fa[ix + ["block", "row_id_a", "trip_prob", "trip_flag"]], on=ix + ["block"], how="left")
    assert len(out) == len(d["rows_b"]) and out.row_id_a.notna().all(), "a test row lost its prediction"
    return out


def submissions(out):
    """The three submission frames, sliced from predict_folder's table."""
    a = out.drop_duplicates("row_id_a")[["row_id_a", "trip_prob", "trip_flag"]].rename(columns={"row_id_a": "row_id"})
    b = out[["row_id_b", "demand_mw"]].rename(columns={"row_id_b": "row_id"})
    c = out[["row_id_b", "shed"]].rename(columns={"row_id_b": "row_id"})
    return [x.astype({"row_id": int}).sort_values("row_id").reset_index(drop=True) for x in (a, b, c)]


def _check():
    # C planner hand cases
    w1, no = np.ones(2), np.zeros(2, bool)
    assert not plan_station_day(np.ones((2, 24)), np.full(24, 10.0), w1, no).any(), "shed with ample supply"
    p = plan_station_day(np.full((2, 24), 5.0), np.full(24, 6.0), w1, np.array([True, False]), margin=1)
    assert not p[0].any() and p[1, :2].all(), "critical shed, or the other feeder not shed"
    # 4 x 3 MW on 9.8 MW: one shed per hour, room for one feeder's pick-up (3 x 1.24)
    p = plan_station_day(np.full((4, 24), 3.0), np.full(24, 9.8), np.ones(4), np.zeros(4, bool), margin=1)
    assert (p.sum(axis=0) == 1).all() and (p.sum(axis=1) <= MAX_DAY).all(), p.sum(axis=1)
    longest = max(len(s) for row in p for s in "".join(map(str, row.astype(int))).split("0"))
    assert longest <= MAX_RUN, longest

    # C replay hand cases (2 feeders, weight 2 and 1)
    w, no, z = np.array([2.0, 1.0]), np.zeros(2, bool), np.zeros((2, 24), bool)
    total = lambda shed, D, S, crit=no: sum(replay_station_day(shed, D, S, w, crit).values())
    D3, ample = np.full((2, 24), 3.0), np.full(24, 20.0)
    assert total(z, D3, ample) == 0, "cost with ample supply"
    S = ample.copy(); S[0] = 5
    assert total(z, D3, S) == 9, "overload must charge the whole station: 3x2 + 3x1"
    p = z.copy(); p[0, :2] = True; S = np.full(24, 6.5)  # F1 back at hour 2 draws 3 x 1.24, station 6.72 > 6.5
    c = replay_station_day(p, D3, S, w, no)
    assert c["unserved"] == 12 and c["overload"] == 9, c
    assert replay_station_day(p, D3, ample, w, np.array([True, False])) == dict(
        unserved=0, overload=0, critical=60, daily=0, run=0), "critical shed must be ignored and cost 30/h"
    p = z.copy(); p[1, 0:14:2] = True  # 7 hours, never 2 in a row
    assert replay_station_day(p, D3, ample, w, no)["daily"] == 15
    p = z.copy(); p[1, 5:8] = True
    assert replay_station_day(p, D3, ample, w, no)["run"] == 15

    tr = load_folder("data/train")
    # leakage: corrupting day D must not change any feature of day D (weather and calendar on D are allowed)
    sub = dict(tr, hourly=tr["hourly"][tr["hourly"].feeder_id.isin(["F01", "F02"]) & (tr["hourly"].ts < "2025-05-01")],
               labels=tr["labels"][tr["labels"].feeder_id.isin(["F01", "F02"]) & (tr["labels"].date < "2025-05-01")])
    D = pd.Timestamp("2025-04-10")
    bad = sub["hourly"].copy()
    on_d = bad.ts.dt.normalize() == D
    bad.loc[on_d, ["demand", "load_clean", "voltage_kv", "shed_frac"]] = 999
    trips = pd.concat([tr["trips"], pd.DataFrame({"feeder_id": ["F01"], "a": [D + pd.Timedelta(hours=10)],
                                                  "b": [D + pd.Timedelta(hours=11)], "cause": ["x"]})])
    (a1, b1), (a2, b2) = build_features(sub), build_features(dict(sub, hourly=bad, trips=trips))
    cols_a = [c for c in a1 if c not in ("trip",)]
    cols_b = [c for c in b1 if c != "demand"]
    pd.testing.assert_frame_equal(a1[a1.date == D][cols_a], a2[a2.date == D][cols_a])
    pd.testing.assert_frame_equal(b1[b1.date == D][cols_b], b2[b2.date == D][cols_b])
    assert (b1[b1.date == D].demand != b2[b2.date == D].demand).all(), "corruption did not take"

    fa, fb = build_features(tr)
    start = tr["hourly"].groupby("feeder_id").ts.min().dt.normalize()
    assert ((fa.date - fa.feeder_id.astype(str).map(start)) >= pd.Timedelta(days=HIST)).all(), "short history"
    assert fa.trip.notna().all()
    print(f"train: {len(fa)} A rows, {len(fb)} B rows ({fb.demand.notna().sum()} with demand), "
          f"days {fa.date.min().date()} to {fa.date.max().date()}")
    for name, trn, val in folds(fa.date):
        print(f"  fold {name}: train {trn.sum()} rows (trip {fa.trip[trn].mean():.3f}), "
              f"valid {val.sum()} rows (trip {fa.trip[val].mean():.3f})")

    te = load_folder("data/test")
    fa, fb = build_features(te)
    assert len(fa) == len(te["rows_a"]) and len(fb) == len(te["rows_b"]), (len(fa), len(fb))
    assert forecast_b(fb).notna().all()
    assert fb.temp_delta.notna().all(), "temp_delta missing"
    assert not np.isinf(fb[["lag1_ratio", "lag7_ratio", "med_ratio"]].to_numpy()).any(), "infinite ratio"  # NaN is ok
    h = te["hourly"]
    target = te["rows_b"].query("window_id == 0").date.iloc[0]
    hand = h[(h.window_id == 0) & (h.feeder_id == "F01") & (h.ts.dt.hour == 14) & (h.ts < target)].demand.mean()
    got = fb[(fb.window_id == 0) & (fb.feeder_id == "F01") & (fb.hour == 14)].dem_mean_h.iloc[0]
    assert np.isclose(hand, got), (hand, got)
    s = plan_c(fb, forecast_b(fb), te["supply"])
    assert s[fb.critical == 1].sum() == 0, "critical feeder shed"
    print(f"test: {len(fa)} A rows, {len(fb)} B rows, shed share {s.mean():.3f} at margin {MARGIN}")
    print("checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="run asserts and print fold sizes")
    if p.parse_args().check:
        _check()
