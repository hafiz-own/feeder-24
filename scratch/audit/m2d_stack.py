"""M2d: do finding 2 (smoothed base k=5) and finding 3 (blend) stack? LightGBM default / tuned / direct-MW on the smoothed base."""
import json, sys
import lightgbm as lgb
import numpy as np
from common import ROOT, load, log
sys.path.insert(0, str(ROOT / "src"))
from fit import rmse  # noqa: E402
from pipeline import FEATURES_B, MIN_BASE, folds  # noqa: E402

fb = load()["fb"]
tuned = json.loads((ROOT / "outputs/runs/tune_v1/summary.json").read_text())["b"]["best_params"]
yb, known = fb.demand.to_numpy(), fb.demand.notna().to_numpy()
full = fb.dem_n_h == 7
shape = (fb[full].dem_mean_h / fb[full].dem_mean_all).groupby([fb[full].category, fb[full].hour], observed=True).mean()
alt = fb.dem_mean_all * shape.reindex(list(zip(fb.category, fb.hour))).to_numpy()
n, K = fb.dem_n_h.fillna(0), 5
base = ((n * fb.dem_mean_h.fillna(0) + K * alt.fillna(fb.dem_mean_all)) / (n + K)).fillna(fb.dem_mean_all).fillna(0.5 * fb.capacity_mw).to_numpy()
ok = known & (base >= MIN_BASE)
ratio = np.clip(np.where(ok, yb / np.where(ok, base, 1), 1), 0, 3)
X = fb[FEATURES_B].assign(base_feat=base)
P, rows = {}, np.zeros(len(fb), bool)
for label in ["default", "tuned", "direct"]:
    p = np.full(len(fb), np.nan)
    for name, trn, val in folds(fb.date):
        t, v = trn & ok, val & known
        if label == "direct":
            m = lgb.LGBMRegressor(random_state=0, verbose=-1).fit(X[t], yb[t])
            p[val] = np.clip(m.predict(X[val]), 0, None)
        else:
            m = lgb.LGBMRegressor(random_state=0, verbose=-1, **(tuned if label == "tuned" else {})).fit(
                X.loc[t, FEATURES_B], ratio[t], sample_weight=base[t] ** 2)
            p[val] = np.clip(base[val] * m.predict(X.loc[val, FEATURES_B]), 0, None)
        rows |= v
    P[label] = p
    log(f"smoothed base, {label}: {rmse(yb[rows], p[rows]):.4f}")
fl = lambda p: {f: round(rmse(yb[rows & (fb.date.between(*d)).to_numpy()], p[rows & (fb.date.between(*d)).to_numpy()]), 4)
                for f, d in {"ja": ("2025-07-01", "2025-08-31"), "so": ("2025-09-01", "2025-10-31"), "mj": ("2026-05-01", "2026-06-30")}.items()}
for combo in [("tuned", "direct"), ("default", "tuned", "direct")]:
    p = np.mean([P[k] for k in combo], axis=0)
    log(f"blend {combo}: {rmse(yb[rows], p[rows]):.4f} {fl(p)}")
