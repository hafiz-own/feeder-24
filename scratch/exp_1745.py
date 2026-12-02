"""17:30 experiments vs a_loadcap_v1 (same rows, same season folds). Keep rules fixed before the run:
B: pooled RMSE <= 0.3436 and better than tuned LightGBM on >= 2 of 3 folds.  A: AUC >= 0.7960 and F1 >= 0.3339."""
import json, sys, time
import lightgbm as lgb, numpy as np, pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, roc_auc_score
sys.path.insert(0, "src")
from feeder import load_folder
from fit import b_target, best_cutoff, rmse
from pipeline import FEATURES_A, FEATURES_B, LOADCAP, add_loadcap, build_features, folds, hour_shape

OUT = "outputs/runs/exp_1745/exp.json"
P = json.load(open("outputs/runs/params_v4.json"))
fa, fb = build_features(load_folder("data/train"))
res = {"a": {}, "b": {}}
def save(): json.dump(res, open(OUT, "w"), indent=2)
def strcat(X):
    X = X.copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype): X[c] = X[c].astype(str)
    return X
CATS = ["feeder_id", "category", "loss_band"]

# B on the smoothed base
shp = hour_shape(fb)
base, yb, known, ok, ratio = b_target(fb, shp)
fl = np.full(len(fb), "", object)
for n, _, v in folds(fb.date): fl[v] = n
def cvb(make, X):
    pb, rows = np.full(len(fb), np.nan), np.zeros(len(fb), bool)
    for n, trn, val in folds(fb.date):
        t, v = trn & ok, val & known
        m = make().fit(X[t], ratio[t], sample_weight=base[t] ** 2)
        pb[val] = np.clip(base[val] * m.predict(X[val]), 0, None); rows |= v
    return pb, rows
def score_b(p, rows):
    return {"rmse": round(rmse(yb[rows], p[rows]), 4),
            "per_fold": {f: round(rmse(yb[rows & (fl == f)], p[rows & (fl == f)]), 4) for f in sorted(set(fl) - {""})}}
Xb = fb[FEATURES_B]
lg = lambda s=0: (lambda: lgb.LGBMRegressor(random_state=s, verbose=-1, **P["b"]))
t0 = time.monotonic(); p_lgb, rows = cvb(lg(0), Xb); res["b"]["lgbm_tuned"] = score_b(p_lgb, rows); print(res["b"], flush=True)
p_bag = np.mean([p_lgb] + [cvb(lg(s), Xb)[0] for s in range(1, 5)], axis=0)
res["b"]["lgbm_bag5"] = score_b(p_bag, rows); save(); print("B bag5", res["b"]["lgbm_bag5"], time.monotonic() - t0, flush=True)
p_cb, _ = cvb(lambda: CatBoostRegressor(random_seed=0, verbose=0, thread_count=-1, cat_features=[c for c in CATS if c in FEATURES_B]), strcat(Xb))
res["b"]["catboost"] = score_b(p_cb, rows); res["b"]["mean_cb_lgbm"] = score_b((p_cb + p_lgb) / 2, rows)
res["b"]["mean_cb_bag5"] = score_b((p_cb + p_bag) / 2, rows); save(); print("B cb", res["b"], time.monotonic() - t0, flush=True)

# A with LOADCAP features, built as fit.py main does
grp = (fb.date.dt.year * 12 + fb.date.dt.month).to_numpy() % 6
fc = np.full(len(fb), np.nan)
for g in range(6):
    tr, te = ok & (grp != g), grp == g
    mb = lgb.LGBMRegressor(random_state=0, verbose=-1, **P["b"]).fit(Xb[tr], ratio[tr], sample_weight=base[tr] ** 2)
    fc[te] = np.clip(base[te] * mb.predict(Xb[te]), 0, None)
fa = add_loadcap(fa, fb, fc); feats = FEATURES_A + LOADCAP
y = fa.trip.astype(int).to_numpy()
def cva(make, X):
    oof, sc = np.full(len(fa), np.nan), np.zeros(len(fa), bool)
    for n, trn, val in folds(fa.date):
        oof[val] = make().fit(X[trn], y[trn]).predict_proba(X[val])[:, 1]; sc |= val
    return oof, sc
def score_a(p, sc):
    cut = best_cutoff(y[sc], p[sc])
    return {"auc": round(roc_auc_score(y[sc], p[sc]), 4), "f1": round(f1_score(y[sc], p[sc] >= cut), 4), "cut": round(cut, 4)}
la = lambda s=0: (lambda: lgb.LGBMClassifier(random_state=s, verbose=-1, **P["a"]))
o_lgb, sc = cva(la(0), fa[feats]); res["a"]["lgbm_tuned"] = score_a(o_lgb, sc)
o_bag = np.mean([o_lgb] + [cva(la(s), fa[feats])[0] for s in range(1, 5)], axis=0); res["a"]["lgbm_bag5"] = score_a(o_bag, sc)
save(); print("A", res["a"], flush=True)
o_cb, _ = cva(lambda: CatBoostClassifier(random_seed=0, verbose=0, thread_count=-1, cat_features=[c for c in CATS if c in feats]), strcat(fa[feats]))
res["a"]["catboost"] = score_a(o_cb, sc); res["a"]["mean_cb_lgbm"] = score_a((o_cb + o_lgb) / 2, sc)
res["a"]["mean_cb_bag5"] = score_a((o_cb + o_bag) / 2, sc)
save(); print("A", res["a"], "done", time.monotonic() - t0, flush=True)
