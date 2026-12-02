"""M2c: estimate of finding 4. Train B with day-level noise on day-D weather; score on noisy validation weather."""
import sys
import lightgbm as lgb
import numpy as np
from common import ROOT, load, log
sys.path.insert(0, str(ROOT / "src"))
from fit import b_target, rmse  # noqa: E402
from pipeline import FEATURES_B, folds  # noqa: E402

fb = load()["fb"]
base, yb, known, ok, ratio = b_target(fb)
SD = {"temp_c": 1.5, "temp_max": 1.5, "temp_delta": 1.5, "humidity": 8, "wind_kmh": 4, "cloud_pct": 15}
day = fb.date.factorize()[0]


def noisy(seed, scale=1.0):
    X = fb[FEATURES_B].copy()
    g = np.random.default_rng(seed)
    for col, sd in SD.items():
        X[col] = X[col] + g.normal(0, sd * scale, day.max() + 1)[day]
    return X


X_obs, X_eval = fb[FEATURES_B], noisy(99)  # eval noise seed differs from any training noise
for label, X_tr in [("train observed", X_obs), ("train noisy x1", noisy(1)), ("train noisy x0.5", noisy(2, 0.5))]:
    p_obs, p_noise, rows = np.full(len(fb), np.nan), np.full(len(fb), np.nan), np.zeros(len(fb), bool)
    for name, trn, val in folds(fb.date):
        t, v = trn & ok, val & known
        m = lgb.LGBMRegressor(random_state=0, verbose=-1).fit(X_tr[t], ratio[t], sample_weight=base[t] ** 2)
        p_obs[v] = np.clip(base[v] * m.predict(X_obs[v]), 0, None)
        p_noise[v] = np.clip(base[v] * m.predict(X_eval[v]), 0, None)
        rows |= v
    log(f"{label}: rmse on observed weather {rmse(yb[rows], p_obs[rows]):.4f} | on noisy weather {rmse(yb[rows], p_noise[rows]):.4f}")
