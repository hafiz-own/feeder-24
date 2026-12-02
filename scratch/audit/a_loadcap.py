"""A + target-day forecast load/capacity (research rank 2). OOF B forecast for every train row (6 month groups)."""
import json, sys
import lightgbm as lgb
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import load, log
import fit
from fit import b_target, best_cutoff
from pipeline import FEATURES_A, FEATURES_B, hour_shape
from sklearn.metrics import f1_score, roc_auc_score

c = load(); fa, fb = c["fa"], c["fb"]
params = json.load(open("outputs/runs/params_v2.json"))
shape = hour_shape(fb)
base, yb, known, ok, ratio = b_target(fb, shape)
grp = (fb.date.dt.year * 12 + fb.date.dt.month).to_numpy() % 6
pred = np.full(len(fb), np.nan)
X = fb[FEATURES_B]
for g in range(6):
    tr, te = ok & (grp != g), grp == g
    m = lgb.LGBMRegressor(random_state=0, verbose=-1, **params["b"]).fit(X[tr], ratio[tr], sample_weight=base[tr] ** 2)
    pred[te] = np.clip(base[te] * m.predict(X[te]), 0, None)
log("OOF B forecasts done")
f = fb.assign(fc=pred, sb=base)
key = ["feeder_id", "date", "block"]
agg = f.groupby(key, observed=True).agg(fc_mean=("fc", "mean"), fc_max=("fc", "max"), sb_mean=("sb", "mean"), sb_max=("sb", "max"),
                                        cap=("capacity_mw", "first"), lcmax=("loadcap_max", "first")).reset_index()
for p in ("fc", "sb"):
    agg[f"{p}_cap_mean"] = agg[f"{p}_mean"] / agg.cap
    agg[f"{p}_cap_max"] = agg[f"{p}_max"] / agg.cap
    agg[f"{p}_vs_7dmax"] = agg[f"{p}_max"] / (agg.lcmax * agg.cap)
fa2 = fa.merge(agg.drop(columns=["cap", "lcmax"]), on=key, how="left")
assert len(fa2) == len(fa)
y = fa2.trip.astype(int).to_numpy()
cause = None
for label, feats in [("base", FEATURES_A),
                     ("+ smoothed-base load/cap", FEATURES_A + ["sb_cap_mean", "sb_cap_max", "sb_vs_7dmax"]),
                     ("+ B-forecast load/cap", FEATURES_A + ["fc_cap_mean", "fc_cap_max", "fc_vs_7dmax"])]:
    fit.FEATURES_A = feats
    a = fit.cv_a(fa2, params["a"])
    sc = a["scored"]; cut = best_cutoff(y[sc], a["oof"][sc])
    log(f"{label}: AUC {a['auc']:.4f} F1 {f1_score(y[sc], a['oof'][sc] >= cut):.4f} train {a['train_auc']:.4f} folds {[v['auc_a'] for v in a['per_fold'].values()]}")
