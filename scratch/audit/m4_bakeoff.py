"""M4: model family bake-off on the same season folds and features. Writes outputs/audit/m4.json."""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import f1_score, roc_auc_score

from common import OUT, ROOT, load

sys.path.insert(0, str(ROOT / "src"))
from fit import b_target, best_cutoff, rmse  # noqa: E402
from pipeline import FEATURES_A, FEATURES_B, folds  # noqa: E402

c = load()
fa, fb = c["fa"], c["fb"]
summary = json.loads((ROOT / "outputs/runs/tune_v1/summary.json").read_text())
CATS = ["feeder_id", "category", "loss_band"]


def cat_frame(X):
    X = X.copy()
    for col in X.columns:
        if isinstance(X[col].dtype, pd.CategoricalDtype):
            X[col] = X[col].astype(str)
    return X


MODELS_A = {
    "lgbm_default": lambda: lgb.LGBMClassifier(random_state=0, verbose=-1),
    "lgbm_tuned": lambda: lgb.LGBMClassifier(random_state=0, verbose=-1, **c["params"]["a"]),
    "catboost": lambda: CatBoostClassifier(random_seed=0, verbose=0, thread_count=-1,
                                           cat_features=[x for x in CATS if x in FEATURES_A]),
    "xgboost": lambda: xgb.XGBClassifier(random_state=0, tree_method="hist", enable_categorical=True, n_jobs=-1),
}
MODELS_B = {
    "lgbm_default": lambda: lgb.LGBMRegressor(random_state=0, verbose=-1),
    "lgbm_tuned": lambda: lgb.LGBMRegressor(random_state=0, verbose=-1, **summary["b"]["best_params"]),
    "catboost": lambda: CatBoostRegressor(random_seed=0, verbose=0, thread_count=-1,
                                          cat_features=[x for x in CATS if x in FEATURES_B]),
    "xgboost": lambda: xgb.XGBRegressor(random_state=0, tree_method="hist", enable_categorical=True, n_jobs=-1),
}
needs_str = {"catboost"}

res = {"a": {}, "b": {}}
oofs_a, oofs_b = {}, {}

# A
y = fa.trip.astype(int).to_numpy()
for name, make in MODELS_A.items():
    t0 = time.monotonic()
    X = cat_frame(fa[FEATURES_A]) if name in needs_str else fa[FEATURES_A]
    oof, scored, per, tr = np.full(len(fa), np.nan), np.zeros(len(fa), bool), {}, []
    for fname, trn, val in folds(fa.date):
        m = make().fit(X[trn], y[trn])
        oof[val] = m.predict_proba(X[val])[:, 1]
        scored |= val
        tr.append(roc_auc_score(y[trn], m.predict_proba(X[trn])[:, 1]))
        per[fname] = round(roc_auc_score(y[val], oof[val]), 4)
    oofs_a[name] = oof
    cut = best_cutoff(y[scored], oof[scored])
    res["a"][name] = {"cv_auc": round(roc_auc_score(y[scored], oof[scored]), 4),
                      "cv_f1": round(f1_score(y[scored], oof[scored] >= cut), 4),
                      "train_auc": round(float(np.mean(tr)), 4), "per_fold": per,
                      "seconds": round(time.monotonic() - t0, 1)}
    print("A", name, res["a"][name], flush=True)
scored = fa.fold.to_numpy() != ""
rank = lambda p: pd.Series(p).rank(pct=True).to_numpy()  # rank-average: blends probabilities on equal footing
for combo in [("lgbm_tuned", "catboost"), ("lgbm_tuned", "xgboost"), ("lgbm_tuned", "catboost", "xgboost")]:
    p = np.mean([rank(oofs_a[k]) for k in combo], axis=0)
    p_mean = np.mean([oofs_a[k] for k in combo], axis=0)
    cut = best_cutoff(y[scored], p_mean[scored])
    res["a"]["blend_" + "+".join(combo)] = {
        "cv_auc_rank": round(roc_auc_score(y[scored], p[scored]), 4),
        "cv_auc_mean": round(roc_auc_score(y[scored], p_mean[scored]), 4),
        "cv_f1_mean": round(f1_score(y[scored], p_mean[scored] >= cut), 4),
        "per_fold": {f: round(roc_auc_score(y[fa.fold == f], p_mean[fa.fold == f]), 4) for f in sorted(set(fa.fold) - {""})}}
    print("A blend", combo, res["a"]["blend_" + "+".join(combo)], flush=True)
(OUT / "m4.json").write_text(json.dumps(res, indent=2))

# B
base, yb, known, ok, ratio = b_target(fb)
for name, make in {**MODELS_B, "lgbm_direct_mw": None}.items():
    t0 = time.monotonic()
    feats = FEATURES_B + (["base_feat"] if name == "lgbm_direct_mw" else [])
    X = fb.assign(base_feat=base)[feats]
    X = cat_frame(X) if name in needs_str else X
    pb, rows, per, tr = np.full(len(fb), np.nan), np.zeros(len(fb), bool), {}, []
    for fname, trn, val in folds(fb.date):
        t, v = trn & ok, val & known
        if name == "lgbm_direct_mw":  # MW target directly, base as a feature, no weighting
            m = lgb.LGBMRegressor(random_state=0, verbose=-1).fit(X[t], yb[t])
            pred = lambda rr: np.clip(m.predict(X[rr]), 0, None)
        else:
            m = make().fit(X[t], ratio[t], sample_weight=base[t] ** 2)
            pred = lambda rr: np.clip(base[rr] * m.predict(X[rr]), 0, None)
        pb[val] = pred(val)
        rows |= v
        tr.append(rmse(yb[t], pred(t)))
        per[fname] = round(rmse(yb[v], pb[v]), 4)
    oofs_b[name] = pb
    res["b"][name] = {"cv_rmse": round(rmse(yb[rows], pb[rows]), 4), "train_rmse": round(float(np.mean(tr)), 4),
                      "per_fold": per, "seconds": round(time.monotonic() - t0, 1)}
    print("B", name, res["b"][name], flush=True)
    (OUT / "m4.json").write_text(json.dumps(res, indent=2))
rows = fb.scored.to_numpy()
best = sorted([k for k in res["b"]], key=lambda k: res["b"][k]["cv_rmse"])
for combo in [tuple(best[:2]), tuple(best[:3]), ("lgbm_default", "catboost")]:
    p = np.mean([oofs_b[k] for k in combo], axis=0)
    res["b"]["blend_" + "+".join(combo)] = {
        "cv_rmse": round(rmse(yb[rows], p[rows]), 4),
        "per_fold": {f: round(rmse(yb[rows & (fb.fold == f).to_numpy()], p[rows & (fb.fold == f).to_numpy()]), 4)
                     for f in sorted(set(fb.fold) - {""})}}
    print("B blend", combo, res["b"]["blend_" + "+".join(combo)], flush=True)
np.save(OUT / "m4_oof_b.npy", np.vstack([oofs_b[k] for k in best]))
(OUT / "m4_oof_b_names.json").write_text(json.dumps(best))
(OUT / "m4.json").write_text(json.dumps(res, indent=2))
print("done")
