"""M2b: estimate of finding 2. Shrink the 7-day same-hour mean towards feeder mean x typical hour shape when few clean days."""
import sys
import lightgbm as lgb
import numpy as np
from common import ROOT, load, log
sys.path.insert(0, str(ROOT / "src"))
from fit import rmse  # noqa: E402
from pipeline import FEATURES_B, MIN_BASE, folds  # noqa: E402

fb = load()["fb"]
yb, known = fb.demand.to_numpy(), fb.demand.notna().to_numpy()
full = fb.dem_n_h == 7
shape = (fb[full].dem_mean_h / fb[full].dem_mean_all).groupby([fb[full].category, fb[full].hour], observed=True).mean()
alt = fb.dem_mean_all * shape.reindex(list(zip(fb.category, fb.hour))).to_numpy()  # shortcut: shape from all train rows (history-only inputs)
log(f"shape table {shape.shape}, alt NaN {alt.isna().mean():.4f}")
for k in [5, 8, 14, 30]:
    n = fb.dem_n_h.fillna(0)
    base = ((n * fb.dem_mean_h.fillna(0) + k * alt.fillna(fb.dem_mean_all)) / (n + k).replace(0, np.nan)) if k else fb.dem_mean_h
    base = base.fillna(fb.dem_mean_all).fillna(0.5 * fb.capacity_mw).to_numpy()
    ok = known & (base >= MIN_BASE)
    ratio = np.clip(np.where(ok, yb / np.where(ok, base, 1), 1), 0, 3)
    X = fb[FEATURES_B]
    pb, rows, per = np.full(len(fb), np.nan), np.zeros(len(fb), bool), {}
    for name, trn, val in folds(fb.date):
        t, v = trn & ok, val & known
        m = lgb.LGBMRegressor(random_state=0, verbose=-1).fit(X[t], ratio[t], sample_weight=base[t] ** 2)
        pb[val] = np.clip(base[val] * m.predict(X[val]), 0, None)
        rows |= v
        per[name] = round(rmse(yb[v], pb[v]), 4)
    low = rows & (fb.dem_n_h <= 4).to_numpy()
    log(f"k={k}: rule-base rmse {rmse(yb[rows], base[rows]):.4f} | model rmse {rmse(yb[rows], pb[rows]):.4f} {per} | low-coverage rows {rmse(yb[low], pb[low]):.4f}")
