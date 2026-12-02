"""Step 4 sanity: B CV on weekdays only (test days are all weekdays), and without day-D weather."""
import sys; sys.path.insert(0, "src")
import lightgbm as lgb, numpy as np
from feeder import load_folder
from pipeline import FEATURES_B, MIN_BASE, WEATHER, build_features, folds, forecast_b
_, fb = build_features(load_folder("data/train"))
base, yb = forecast_b(fb).to_numpy(), fb.demand.to_numpy()
known = fb.demand.notna().to_numpy(); ok = known & (base >= MIN_BASE)
ratio = np.clip(np.where(ok, yb / np.where(ok, base, 1), 1), 0, 3)
wkday = (fb.dow < 5).to_numpy()
for label, feats in [("all features", FEATURES_B),
                     ("no day-D weather", [f for f in FEATURES_B if f not in WEATHER + ["temp_max", "temp_delta"]])]:
    pb = np.full(len(fb), np.nan); rows = np.zeros(len(fb), bool)
    for _, trn, val in folds(fb.date):
        t, v = trn & ok, val & known
        m = lgb.LGBMRegressor(random_state=0, verbose=-1).fit(fb.loc[t, feats], ratio[t], sample_weight=base[t] ** 2)
        pb[v] = np.clip(base[v] * m.predict(fb.loc[v, feats]), 0, None); rows |= v
    r = lambda s: np.sqrt(np.mean((yb[s] - pb[s]) ** 2)); q = lambda s: np.sqrt(np.mean((yb[s] - base[s]) ** 2))
    print(f"{label:18s} all days: model {r(rows):.4f} rule {q(rows):.4f} | weekdays: model {r(rows & wkday):.4f} rule {q(rows & wkday):.4f}")
