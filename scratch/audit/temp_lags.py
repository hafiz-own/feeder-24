"""B with hourly temperature features (research rank 1): temp at hour, lags 1-3 h, 3h rolling, day min, day range."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import load, log
import fit
from feeder import load_folder
from pipeline import FEATURES_B, hour_shape

c = load(); fb = c["fb"]
w = load_folder("data/train")["weather"].sort_values("ts")
w = w.assign(date=w.ts.dt.normalize(), hour=w.ts.dt.hour)
w["t_h"] = w.temp_c
for k in (1, 2, 3):
    w[f"t_lag{k}"] = w.temp_c.shift(k)
w["t_roll3"] = w.temp_c.rolling(3, min_periods=1).mean()
day = w.groupby("date").temp_c.agg(t_min="min", t_maxd="max")
w = w.join(day, on="date"); w["t_range"] = w.t_maxd - w.t_min
w["cdh"] = (w.temp_c - 24).clip(lower=0)  # cooling degree-hours
NEW = ["t_h", "t_lag1", "t_lag2", "t_lag3", "t_roll3", "t_min", "t_range", "cdh"]
fb = fb.join(w.set_index(["date", "hour"])[NEW], on=["date", "hour"])
log(f"joined, NaN share {fb[NEW].isna().mean().max():.4f}")
params = json.load(open("outputs/runs/params_v2.json"))
shape = hour_shape(fb)
for label, feats in [("base", FEATURES_B), ("+hourly temp", FEATURES_B + NEW)]:
    fit.FEATURES_B = feats
    b = fit.cv_b(fb, params["b"], shape)
    log(f"{label}: rmse {b['rmse']:.4f} folds {[v['rmse_b'] for v in b['per_fold'].values()]}")
