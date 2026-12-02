"""Stage 3: cross-validate on season folds, train Task A, write a run folder with test predictions.

    uv run python src/fit.py --name baseline_v1
Writes outputs/runs/NAME/: model_a.txt, bundle.json, metrics.json, task_a.csv, task_b.csv, task_c.csv.
"""
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import lightgbm as lgb
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_squared_error, precision_recall_curve, r2_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from feeder import load_folder  # noqa: E402
from pipeline import (FEATURES_A, FEATURES_B, MIN_BASE, build_features, folds, forecast_b, hour_shape, smooth_base, SMOOTH_K, LOADCAP, add_loadcap,  # noqa: E402
                      plan_station_day, plan_station_day_milp, predict_folder, _strcat, replay_station_day, submissions)

START = time.monotonic()
MARGINS = [1.0, 1.05, 1.10, 1.15, 1.20, 1.30]
MILP_MARGINS = [1.05, 1.10, 1.15, 1.20]
KEEP_MILP_GAIN, KEEP_MILP_FOLDS = 0.05, 2  # fixed 16:20 before the run


def best_cutoff(y, p):
    """Cut-off with the best F1, chosen on out-of-fold predictions only."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1[:-1]))
    return float(thr[i])


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def supply_profiles(shape=None):
    """Test supply per station-hour divided by the station's 7-day same-hour mean (history only): 75 x 24."""
    te = load_folder("data/test")
    _, f = build_features(te)
    sk = ["window_id", "grid_station", "hour"]
    base = f.assign(_b=smooth_base(f, shape) if shape else forecast_b(f)).groupby(sk, observed=True)._b.sum()
    prof = (te["supply"].set_index(sk).available_mw / base).unstack("hour").reindex(columns=range(24))
    assert prof.notna().all().all() and len(prof) == 75, prof.shape
    return prof.to_numpy()


def choose_margin(fb, pb, yb, base, seeds=3, shape=None, milp=False):
    """Replay plans on validation station-days with simulated supply; margin = lowest pooled cost."""
    fold = np.full(len(fb), "", object)
    for name, _, val in folds(fb.date):
        fold[val] = name
    v = fb[fold != ""].assign(fold=fold[fold != ""], fc=pb[fold != ""], base=base[fold != ""],
                              known=~np.isnan(yb[fold != ""]))
    v["real"] = np.where(v.known, yb[fold != ""], v.fc)  # shortcut: missing real demand filled with the forecast
    days = []
    for (_, _), g in v.groupby(["grid_station", "date"], observed=True):
        piv = lambda c: g.pivot_table(index="feeder_id", columns="hour", values=c, observed=True).reindex(
            columns=range(24)).fillna(0)
        F = piv("fc")
        meta = g.drop_duplicates("feeder_id").set_index("feeder_id").loc[F.index]
        days.append((g.fold.iloc[0], F.to_numpy(), piv("real").loc[F.index].to_numpy(), piv("base").sum().to_numpy(),
                     meta.priority_weight.to_numpy(), meta.critical.to_numpy().astype(bool), g.known.mean() >= 0.80))  # top quarter by coverage (median 0.77)
    prof, rows = supply_profiles(shape), []
    for seed in range(seeds):
        pick = np.random.default_rng(seed).integers(len(prof), size=len(days))
        for (fname, F, D, sb, w, crit, full), i in zip(days, pick):
            S = sb * prof[i]
            cost = lambda shed: sum(replay_station_day(shed, D, S, w, crit).values())
            rec = {"seed": seed, "fold": fname, "full": full, "nothing": cost(np.zeros_like(D, bool)),
                   "perfect": cost(plan_station_day(D, S, w, crit, 1.0))}
            rec.update({m: cost(plan_station_day(F, S, w, crit, m)) for m in MARGINS})
            rows.append(rec)
    r = pd.DataFrame(rows)
    cols = ["nothing", "perfect", *MARGINS]
    per_day = lambda x: {str(k): round(float(val), 2) for k, val in x[cols].mean().items()}
    pooled = r[MARGINS].sum()
    margin = float(pooled.idxmin())
    res = {"cost_per_station_day": per_day(r),
           "per_fold": {f: per_day(g) for f, g in r.groupby("fold")},
           "best_covered_days_only": per_day(r[r.full]),
           "seed_spread_chosen": [round(float(g[margin].mean()), 2) for _, g in r.groupby("seed")],
           "station_days": len(days), "seeds": seeds, "chosen_margin": margin,
           "supply": "75 test station-day profiles (supply / 7-day station mean) x validation station base"}
    for f, g in r.groupby("fold"):
        assert g[margin].sum() < g.nothing.sum(), f"margin {margin} does not beat shed-nothing on {f}"
    res["planner"] = "greedy"
    if milp:  # same station-days and seed-0 supply draws for both planners
        pick = np.random.default_rng(0).integers(len(prof), size=len(days))
        tasks = [(F, D, sb * prof[i], w, crit) for (_, F, D, sb, w, crit, _), i in zip(days, pick)]
        t0, mrows = time.monotonic(), []
        with get_context("spawn").Pool(18) as pool:  # spawn: a forked HiGHS pool hangs (audit)
            for j, out in enumerate(pool.imap(_milp_costs, tasks, chunksize=4), 1):
                mrows.append(out)
                if j % 92 == 0 or j == len(tasks):
                    el = time.monotonic() - t0
                    print(f"MILP sweep {j}/{len(tasks)}, {el:.0f}s, ~{el / j * (len(tasks) - j):.0f}s left", flush=True)
        mm = pd.DataFrame(mrows).assign(fold=[d[0] for d in days])
        g0 = r[r.seed == 0].reset_index(drop=True)
        g_best = float(g0[MARGINS].sum().idxmin())
        m_best = float(mm[MILP_MARGINS].sum().idxmin())
        g_tot, m_tot = g0[g_best].sum(), mm[m_best].sum()
        folds_better = sum(mm[mm.fold == f][m_best].sum() < g0[g0.fold == f][g_best].sum() for f in set(mm.fold))
        keep = m_tot <= (1 - KEEP_MILP_GAIN) * g_tot and folds_better >= KEEP_MILP_FOLDS
        res["milp"] = {"cost_per_station_day_seed0": {str(k): round(float(v), 2) for k, v in mm[MILP_MARGINS].mean().items()},
                       "greedy_seed0": {str(k): round(float(v), 2) for k, v in g0[MARGINS].mean().items()},
                       "greedy_best": g_best, "milp_best": m_best, "gain": round(float(1 - m_tot / g_tot), 4),
                       "folds_better": int(folds_better), "kept": bool(keep), "seconds": round(time.monotonic() - t0)}
        print("MILP vs greedy", json.dumps(res["milp"]), flush=True)
        if keep:
            res["planner"], margin = "milp", m_best
    return res, margin


def _milp_costs(task):
    F, D, S, w, crit = task
    return {m: sum(replay_station_day(plan_station_day_milp(F, S, w, crit, m), D, S, w, crit).values()) for m in MILP_MARGINS}


def cv_a(fa, params=None, feats=None):
    """Task A LightGBM on the season folds: out-of-fold probabilities, per-fold AUC, mean train AUC."""
    X, y = fa[feats or FEATURES_A], fa.trip.astype(int).to_numpy()
    model = lambda: lgb.LGBMClassifier(random_state=0, verbose=-1, **(params or {}))
    oof, scored, per_fold, train_auc = np.full(len(fa), np.nan), np.zeros(len(fa), bool), {}, []
    for name, trn, val in folds(fa.date):
        m = model().fit(X[trn], y[trn])
        oof[val] = m.predict_proba(X[val])[:, 1]
        scored |= val
        train_auc.append(roc_auc_score(y[trn], m.predict_proba(X[trn])[:, 1]))
        per_fold[name] = {"auc_a": round(roc_auc_score(y[val], oof[val]), 4)}
    return {"oof": oof, "scored": scored, "per_fold": per_fold, "train_auc": float(np.mean(train_auc)),
            "auc": float(roc_auc_score(y[scored], oof[scored])), "model": model}


def b_target(fb, shape=None):
    """Base (smoothed same-hour mean if a shape table is given, else the 7-day rule), demand, rows, ratio target."""
    base = (smooth_base(fb, shape) if shape else forecast_b(fb)).to_numpy()
    yb = fb.demand.to_numpy()
    known = fb.demand.notna().to_numpy()
    ok = known & (base >= MIN_BASE)
    ratio = np.clip(np.where(ok, yb / np.where(ok, base, 1), 1), 0, 3)
    return base, yb, known, ok, ratio


def cv_b(fb, params=None, shape=None):
    """Task B ratio model on the season folds: MW forecasts for every validation row, per-fold RMSE."""
    # weight base^2 makes the ratio loss equal squared error in MW
    base, yb, known, ok, ratio = b_target(fb, shape)
    rule = forecast_b(fb).to_numpy()  # old 7-day rule, reported for comparison
    Xb = fb[FEATURES_B]
    fit = lambda rows: lgb.LGBMRegressor(random_state=0, verbose=-1, **(params or {})).fit(
        Xb[rows], ratio[rows], sample_weight=base[rows] ** 2)
    pred = lambda m, rows: np.clip(base[rows] * m.predict(Xb[rows]), 0, None)
    pb, b_rows, train_rmse, per_fold = np.full(len(fb), np.nan), np.zeros(len(fb), bool), [], {}
    for name, trn, val in folds(fb.date):
        t, v = trn & ok, val & known
        m = fit(t)
        pb[val] = pred(m, val)  # all validation rows: Task C needs a forecast for every hour
        b_rows |= v
        train_rmse.append(rmse(yb[t], pred(m, t)))
        per_fold[name] = {"rmse_b": round(rmse(yb[v], pb[v]), 4), "rmse_b_rule": round(rmse(yb[v], rule[v]), 4)}
    return {"pb": pb, "rows": b_rows, "per_fold": per_fold, "train_rmse": float(np.mean(train_rmse)),
            "rmse": rmse(yb[b_rows], pb[b_rows]), "base": base, "rule": rule, "yb": yb, "ok": ok, "fit": fit}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--params", help="JSON {\"a\": {...}, \"b\": {...}} of LightGBM settings; defaults if absent")
    args = ap.parse_args()
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)

    params = json.loads(Path(args.params).read_text()) if args.params else {}
    fa, fb = build_features(load_folder("data/train"))
    y = fa.trip.astype(int).to_numpy()
    feats_a = FEATURES_A
    if params.get("a_loadcap"):  # A sees the target-day B forecast; train rows get out-of-fold B forecasts (6 month groups)
        shp = hour_shape(fb)
        bb, _, _, okb, rb = b_target(fb, shp)
        grp = (fb.date.dt.year * 12 + fb.date.dt.month).to_numpy() % 6
        fc = np.full(len(fb), np.nan)
        for g in range(6):
            tr, te = okb & (grp != g), grp == g
            mb = lgb.LGBMRegressor(random_state=0, verbose=-1, **params.get("b", {})).fit(
                fb[FEATURES_B][tr], rb[tr], sample_weight=bb[tr] ** 2)
            fc[te] = np.clip(bb[te] * mb.predict(fb[FEATURES_B][te]), 0, None)
        fa = add_loadcap(fa, fb, fc)
        feats_a = FEATURES_A + LOADCAP
    a = cv_a(fa, params.get("a"), feats_a)
    oof, scored, per_fold, model = a["oof"], a["scored"], a["per_fold"], a["model"]
    cut = best_cutoff(y[scored], oof[scored])
    for name, _, val in folds(fa.date):
        per_fold[name]["f1_a"] = round(f1_score(y[val], oof[val] >= cut), 4)

    shape = hour_shape(fb) if params.get("smooth_base") else None
    b = cv_b(fb, params.get("b"), shape)
    base, yb, ok, fit_b, pb, b_rows = b["base"], b["yb"], b["ok"], b["fit"], b["pb"], b["rows"]
    cb_make = lambda: CatBoostRegressor(random_seed=0, verbose=0, thread_count=-1,
                                        cat_features=[c for c in ("feeder_id", "category", "loss_band") if c in FEATURES_B])
    if params.get("b_catboost"):  # B = mean of LightGBM and CatBoost ratio models (exp_1745: 0.3417 vs 0.3471, 3/3 folds)
        _, _, known_b, _, ratio_b = b_target(fb, shape)
        Xcb = _strcat(fb[FEATURES_B])
        for name, trn, val in folds(fb.date):
            t, v = trn & ok, val & known_b
            m = cb_make().fit(Xcb[t], ratio_b[t], sample_weight=base[t] ** 2)
            pb[val] = (pb[val] + np.clip(base[val] * m.predict(Xcb[val]), 0, None)) / 2
            b["per_fold"][name]["rmse_b"] = round(rmse(yb[v], pb[v]), 4)
    for name in per_fold:
        per_fold[name].update(b["per_fold"][name])
    fallback = fb.dem_mean_all.fillna(0.5 * fb.capacity_mw).to_numpy()  # no-skill: feeder mean, no hourly shape

    c_res, margin = choose_margin(fb, pb, yb, base, shape=shape, milp=bool(params.get("milp")))

    final = lgb.LGBMClassifier(random_state=0, verbose=-1, **(params.get("a") or {})).fit(fa[feats_a], y)
    final.booster_.save_model(str(out / "model_a.txt"))
    final_b = fit_b(ok)
    final_b.booster_.save_model(str(out / "model_b.txt"))
    extra_b = {}
    if params.get("b_catboost"):
        cb_make().fit(Xcb[ok], ratio_b[ok], sample_weight=base[ok] ** 2).save_model(str(out / "model_b_cb.cbm"))
        extra_b = {"model_b_cb": "model_b_cb.cbm"}
    (out / "bundle.json").write_text(json.dumps({"features": feats_a, "threshold": cut, "margin": margin,
                                                 "features_b": FEATURES_B, "model_b": "model_b.txt",
                                                 **({"shape": shape, "k": SMOOTH_K} if shape else {}), "planner": c_res["planner"], **extra_b}))

    rate = y[scored].mean()
    metrics = {
        "smoke": False, "split": "3 season folds, 7-day gaps",
        "cv": {"auc_a": round(roc_auc_score(y[scored], oof[scored]), 4),
               "f1_a": round(f1_score(y[scored], oof[scored] >= cut), 4),
               "rmse_b": round(rmse(yb[b_rows], pb[b_rows]), 4),
               "r2_b": round(r2_score(yb[b_rows], pb[b_rows]), 4),
               "rmse_b_rule": round(rmse(yb[b_rows], b["rule"][b_rows]), 4)},
        "per_fold": per_fold,
        "train": {"auc_a": round(a["train_auc"], 4), "rmse_b": round(b["train_rmse"], 4)},
        "b_importance": dict(sorted(zip(FEATURES_B, final_b.booster_.feature_importance("gain").round().tolist()),
                                    key=lambda kv: -kv[1])[:8]),
        "no_skill": {"auc_a": 0.5, "f1_a_all_trip": round(2 * rate / (1 + rate), 4),
                     "rmse_b_feeder_mean": round(rmse(fb.demand[b_rows], fallback[b_rows]), 4),
                     "r2_b_feeder_mean": round(r2_score(fb.demand[b_rows], fallback[b_rows]), 4)},
        "threshold": round(cut, 4), "margin_c": margin, "c": c_res, "b_model": "LightGBM on demand / 7-day same-hour mean, weight base^2",
        "a_model": "LightGBM",
        "params": {"a": params.get("a", "default"), "b": params.get("b", "default")},
        "model_kb": round(sum((out / f).stat().st_size for f in ("model_a.txt", "model_b.txt", *extra_b.values())) / 1024),
        "rows": {"a_train": len(fa), "b_scored": int(b_rows.sum())},
    }

    t_pred = time.monotonic()
    table = predict_folder("data/test", out)
    metrics["seconds_predict"] = round(time.monotonic() - t_pred, 1)
    for t, frame in zip("abc", submissions(table)):
        frame.to_csv(out / f"task_{t}.csv", index=False)
    metrics["test"] = {"flag_rate_a": round(float(table.drop_duplicates("row_id_a").trip_flag.mean()), 4),
                       "shed_share_c": round(float(table.shed.mean()), 4)}
    metrics["seconds"] = round(time.monotonic() - START, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
