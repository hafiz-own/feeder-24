"""M0 (validation vs test), M2 (Task B errors, weather realism), M3 (Task A errors). Writes outputs/audit/m023.json."""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import OUT, ROOT, load

sys.path.insert(0, str(ROOT / "src"))
from fit import b_target, best_cutoff, rmse  # noqa: E402
from pipeline import FEATURES_A, FEATURES_B, WEATHER, folds, forecast_b  # noqa: E402

c = load()
fa, fb, te_fa, te_fb, table, bundle = c["fa"], c["fb"], c["te_fa"], c["te_fb"], c["table"], c["bundle"]
CUT = bundle["threshold"]
res = {"m0": {}, "m2": {}, "m3": {}}
y = fa.trip.astype(int).to_numpy()
va = fa[fa.fold != ""]
vb = fb[fb.scored]
r3 = lambda x: round(float(x), 4)


def save():
    (OUT / "m023.json").write_text(json.dumps(res, indent=2, default=str))


import os
RESUME = os.environ.get("RESUME") == "1"
if RESUME:
    res = json.loads((OUT / "m023.json").read_text())
# ================= M0 =================
def adversarial(train_rows, test_rows, feats, n=60000):
    tr = train_rows[feats].sample(min(n, len(train_rows)), random_state=0)
    X = pd.concat([tr, test_rows[feats]], ignore_index=True)
    for col in X.columns:
        if isinstance(X[col].dtype, pd.CategoricalDtype):
            X[col] = X[col].cat.codes
    lab = np.r_[np.zeros(len(tr)), np.ones(len(test_rows))]
    m = lgb.LGBMClassifier(random_state=0, verbose=-1, n_estimators=200)
    p = cross_val_predict(m, X, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    imp = m.fit(X, lab).booster_.feature_importance("gain")
    top = sorted(zip(feats, imp.round()), key=lambda kv: -kv[1])[:6]
    return {"auc": r3(roc_auc_score(lab, p)), "top_features": [(k, float(v)) for k, v in top]}


va_jo = va[va.date.dt.month.isin([7, 8, 9, 10])]
vb_jo = fb[(fb.fold != "") & fb.date.dt.month.isin([7, 8, 9, 10])]
nowx = [f for f in FEATURES_A if f not in WEATHER + ["temp_max"]]
if not RESUME:
  res["m0"]["adversarial_a_all_val"] = adversarial(va, te_fa, FEATURES_A)
  res["m0"]["adversarial_a_juloct_val"] = adversarial(va_jo, te_fa, FEATURES_A)
  res["m0"]["adversarial_b_juloct_val"] = adversarial(vb_jo, te_fb, FEATURES_B)
  res["m0"]["adversarial_a_juloct_no_weather"] = adversarial(va_jo, te_fa, nowx)
print("adversarial", json.dumps(res["m0"]), flush=True)

like = lambda d: (d.date.dt.dayofweek < 5) & d.date.dt.month.isin([7, 8, 9, 10])
la, lb_ = like(va), like(vb)
res["m0"]["testlike_scores"] = {
    "a_auc_all": r3(roc_auc_score(va.trip, va.oof)), "a_auc_testlike": r3(roc_auc_score(va.trip[la], va.oof[la])),
    "a_f1_all": r3(f1_score(va.trip, va.oof >= CUT)), "a_f1_testlike": r3(f1_score(va.trip[la], va.oof[la] >= CUT)),
    "a_rows_testlike": int(la.sum()),
    "b_rmse_all": r3(rmse(vb.demand, vb.pb)), "b_rmse_testlike": r3(rmse(vb.demand[lb_], vb.pb[lb_])),
    "b_rows_testlike": int(lb_.sum())}
te_base = forecast_b(te_fb).to_numpy()
tb = table.copy()
res["m0"]["prediction_drift"] = {
    "a_mean_prob_val": r3(va.oof.mean()), "a_mean_prob_val_testlike": r3(va.oof[la].mean()),
    "a_mean_prob_test": r3(tb.drop_duplicates("row_id_a").trip_prob.mean()),
    "a_trip_rate_val": r3(va.trip.mean()), "a_trip_rate_val_testlike": r3(va.trip[la].mean()),
    "a_flag_rate_val": r3((va.oof >= CUT).mean()), "a_flag_rate_test": r3(tb.drop_duplicates("row_id_a").trip_flag.mean()),
    "b_ratio_val_mean": r3((vb.pb / vb.base).mean()),
    "b_ratio_test_mean": r3((tb.demand_mw.to_numpy() / np.maximum(forecast_b(tb).to_numpy(), 1e-6)).mean())}
nan_rate = lambda d, feats: d[feats].isna().mean().round(3)
na = pd.DataFrame({"train_a": nan_rate(fa, FEATURES_A), "test_a": nan_rate(te_fa, FEATURES_A)})
nb = pd.DataFrame({"train_b": nan_rate(fb, FEATURES_B), "test_b": nan_rate(te_fb, FEATURES_B)})
res["m0"]["nan_rate_diff_over_0.05"] = {
    **na[(na.train_a - na.test_a).abs() > 0.05].to_dict("index"), **nb[(nb.train_b - nb.test_b).abs() > 0.05].to_dict("index")}
num = [f for f in FEATURES_B if pd.api.types.is_numeric_dtype(fb[f])]
rng = pd.DataFrame({"val_juloct_mean": vb_jo[num].mean(), "test_mean": te_fb[num].mean(),
                    "val_juloct_std": vb_jo[num].std()})
rng["z"] = ((rng.test_mean - rng.val_juloct_mean) / rng.val_juloct_std).round(2)
res["m0"]["b_feature_shift_z"] = rng[rng.z.abs() > 0.3].round(3).to_dict("index")
print("m0 done", json.dumps(res["m0"]["testlike_scores"]), json.dumps(res["m0"]["prediction_drift"]), flush=True)
save()

# ================= M2: Task B =================
e = vb.assign(err=vb.pb - vb.demand, se=(vb.pb - vb.demand) ** 2)
tot = e.se.sum()


def breakdown(col, bins=None):
    k = pd.cut(e[col], bins) if bins is not None else e[col]
    g = e.groupby(k, observed=True).agg(rows=("se", "size"), rmse=("se", lambda s: np.sqrt(s.mean())),
                                        bias=("err", "mean"), se_share=("se", lambda s: s.sum() / tot))
    return g.round(4).astype(object).to_dict("index")


for col, bins in [("hour", None), ("dow", None), ("fold", None), ("category", None),
                  ("dem_n_h", [-1, 2, 4, 6, 7]), ("capacity_mw", [0, 3, 5, 8, 20]), ("is_holiday", None)]:
    res["m2"][f"by_{col}"] = {str(k): v for k, v in breakdown(col, bins).items()}
fe = e.groupby("feeder_id", observed=True).agg(rmse=("se", lambda s: np.sqrt(s.mean())), se_share=("se", lambda s: s.sum() / tot),
                                               bias=("err", "mean"))
res["m2"]["worst_feeders"] = fe.sort_values("se_share", ascending=False).head(10).round(4).to_dict("index")
de = e.groupby("date").agg(rmse=("se", lambda s: np.sqrt(s.mean())), se_share=("se", lambda s: s.sum() / tot))
res["m2"]["worst_days"] = {str(k.date()): v for k, v in de.sort_values("se_share", ascending=False).head(10).round(4).to_dict("index").items()}
fall = e.dem_mean_h.isna()
res["m2"]["fallback_base_rows"] = {"share_rows": r3(fall.mean()), "se_share": r3(e.se[fall].sum() / tot),
                                   "base_below_min_share": r3((e.base < 0.05).mean())}
res["m2"]["bias_overall"] = r3(e.err.mean())
res["m2"]["bias_peak_18_23"] = r3(e.err[e.hour.between(18, 23)].mean())
print("m2 breakdown done", flush=True)
save()


# weather realism: models trained as now, validation day-D weather replaced
WX = WEATHER + ["temp_max", "temp_delta"]


def shifted_weather(frame, keycols):
    lk = frame.groupby(["date"] + keycols)[WX].first()
    prev = lk.copy()
    prev.index = prev.index.set_levels(prev.index.levels[0] + pd.Timedelta(days=1), level=0)
    j = frame[["date"] + keycols].join(prev, on=["date"] + keycols)
    return j[WX].fillna(frame[WX])


def noisy_weather(frame, seed=0):
    g = np.random.default_rng(seed)
    out = frame[WX].copy()
    day = frame.date.factorize()[0]
    for col, sd in [("temp_c", 1.5), ("temp_max", 1.5), ("temp_delta", 1.5), ("humidity", 8), ("wind_kmh", 4),
                    ("cloud_pct", 15)]:
        shock = g.normal(0, sd, day.max() + 1)[day]  # one error per day, like a forecast that is off all day
        out[col] = out[col] + shock
    return out


base, yb, known, ok, ratio = b_target(fb)
Xb = fb[FEATURES_B]
Xb_shift = Xb.copy()
Xb_shift[WX] = shifted_weather(fb, ["hour"]).to_numpy()
Xb_noise = Xb.copy()
Xb_noise[WX] = noisy_weather(fb).to_numpy()
wb = {"observed": [], "d_minus_1": [], "noise": [], "no_weather_model": []}
rows_all = np.zeros(len(fb), bool)
preds = {k: np.full(len(fb), np.nan) for k in wb}
nowb = [f for f in FEATURES_B if f not in WX]
for name, trn, val in folds(fb.date):
    t, v = trn & ok, val & known
    m = lgb.LGBMRegressor(random_state=0, verbose=-1).fit(Xb[t], ratio[t], sample_weight=base[t] ** 2)
    m2 = lgb.LGBMRegressor(random_state=0, verbose=-1).fit(Xb.loc[t, nowb], ratio[t], sample_weight=base[t] ** 2)
    for k, X in [("observed", Xb), ("d_minus_1", Xb_shift), ("noise", Xb_noise)]:
        preds[k][v] = np.clip(base[v] * m.predict(X[v]), 0, None)
    preds["no_weather_model"][v] = np.clip(base[v] * m2.predict(Xb.loc[v, nowb]), 0, None)
    rows_all |= v
res["m2"]["weather_realism_rmse"] = {k: r3(rmse(yb[rows_all], p[rows_all])) for k, p in preds.items()}
print("B weather", res["m2"]["weather_realism_rmse"], flush=True)
save()

# ================= M3: Task A =================
per = {}
for name in sorted(set(va.fold)):
    g = va[va.fold == name]
    per[name] = {"auc": r3(roc_auc_score(g.trip, g.oof)), "f1_pooled_cut": r3(f1_score(g.trip, g.oof >= CUT)),
                 "best_cut": r3(best_cutoff(g.trip, g.oof)),
                 "f1_own_cut": r3(f1_score(g.trip, g.oof >= best_cutoff(g.trip, g.oof))),
                 "mean_prob": r3(g.oof.mean()), "trip_rate": r3(g.trip.mean())}
res["m3"]["per_fold"] = per
jo = va.date.dt.month.isin([7, 8, 9, 10])
cut_jo = best_cutoff(va.trip[jo], va.oof[jo])
res["m3"]["cutoff_juloct"] = {"cut": r3(cut_jo), "f1_juloct_with_pooled_cut": r3(f1_score(va.trip[jo], va.oof[jo] >= CUT)),
                              "f1_juloct_with_juloct_cut": r3(f1_score(va.trip[jo], va.oof[jo] >= cut_jo)),
                              "f1_may_jun_with_juloct_cut": r3(f1_score(va.trip[~jo], va.oof[~jo] >= cut_jo))}
# cut-off stability: choose on two folds, apply on the third
cross = {}
for name in sorted(set(va.fold)):
    other = va[va.fold != name]
    k = best_cutoff(other.trip, other.oof)
    g = va[va.fold == name]
    cross[name] = {"cut_from_others": r3(k), "f1": r3(f1_score(g.trip, g.oof >= k)),
                   "f1_best_possible": per[name]["f1_own_cut"]}
res["m3"]["cutoff_leave_one_fold_out"] = cross
res["m3"]["by_block"] = va.groupby("block").apply(lambda g: {"auc": r3(roc_auc_score(g.trip, g.oof)),
                                                             "rate": r3(g.trip.mean()), "mean_prob": r3(g.oof.mean())}).to_dict()
fr = va.groupby("feeder_id", observed=True).agg(rate=("trip", "mean"), prob=("oof", "mean"), n=("trip", "size"))
fr["under"] = fr.rate - fr.prob
res["m3"]["most_underrated_feeders"] = fr.sort_values("under", ascending=False).head(8).round(4).to_dict("index")

# permutation importance on fold models + weather realism for A
Xa = fa[FEATURES_A]
Xa_shift = Xa.copy()
WXa = [w for w in WX if w in FEATURES_A]
lk = fa.groupby(["date", "block"])[WXa].first()
prev = lk.copy()
prev.index = prev.index.set_levels(prev.index.levels[0] + pd.Timedelta(days=1), level=0)
Xa_shift[WXa] = fa[["date", "block"]].join(prev, on=["date", "block"])[WXa].fillna(fa[WXa]).to_numpy()
Xa_noise = Xa.copy()
nw = noisy_weather(fa.assign(temp_delta=0.0))
Xa_noise[WXa] = nw[WXa].to_numpy()
perm = {f: [] for f in FEATURES_A}
pa = {k: np.full(len(fa), np.nan) for k in ("observed", "d_minus_1", "noise")}
g0 = np.random.default_rng(0)
for name, trn, val in folds(fa.date):
    m = lgb.LGBMClassifier(random_state=0, verbose=-1, **c["params"]["a"]).fit(Xa[trn], y[trn])
    for k, X in [("observed", Xa), ("d_minus_1", Xa_shift), ("noise", Xa_noise)]:
        pa[k][val] = m.predict_proba(X[val])[:, 1]
    base_auc = roc_auc_score(y[val], pa["observed"][val])
    for f in FEATURES_A:
        Xp = Xa[val].copy()
        Xp[f] = pd.Series(Xp[f].to_numpy()[g0.permutation(len(Xp))], index=Xp.index).astype(Xa[f].dtype)
        perm[f].append(base_auc - roc_auc_score(y[val], m.predict_proba(Xp)[:, 1]))
sc = fa.fold.to_numpy() != ""
res["m3"]["weather_realism_auc"] = {k: r3(roc_auc_score(y[sc], p[sc])) for k, p in pa.items()}
res["m3"]["permutation_auc_drop"] = dict(sorted({f: r3(np.mean(v)) for f, v in perm.items()}.items(), key=lambda kv: -kv[1]))
print("A", json.dumps(res["m3"]["weather_realism_auc"]), flush=True)
save()
print("done")
