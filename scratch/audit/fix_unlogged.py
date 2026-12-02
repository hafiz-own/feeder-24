"""Keep check for the unlogged-shed fix: old vs new pipeline, B scored on rows that are demand in BOTH."""
import json, sys
import numpy as np
sys.path.insert(0, "src")
import feeder
from fit import cv_a, cv_b, rmse
from pipeline import build_features, folds, hour_shape

params = json.load(open("outputs/runs/params_v2.json"))
res = {}
for flag in (False, True):
    feeder.UNLOGGED_AS_OFF = flag
    fa, fb = build_features(feeder.load_folder("data/train"))
    shape = hour_shape(fb)
    b = cv_b(fb, params["b"], shape)
    a = cv_a(fa, params["a"])
    res[flag] = dict(fb=fb[["feeder_id", "date", "hour"]].assign(pb=b["pb"], y=fb.demand.to_numpy()), auc=a["auc"],
                     rmse_own=b["rmse"], pickups=int(fb.demand.isna().sum()))
    print(f"UNLOGGED_AS_OFF={flag}: A auc {a['auc']:.4f}  B rmse own rows {b['rmse']:.4f}", flush=True)
old, new = res[False]["fb"], res[True]["fb"]
j = old.merge(new, on=["feeder_id", "date", "hour"], suffixes=("_o", "_n"))
from pipeline import FOLDS
import pandas as pd
common = j.y_o.notna() & j.y_n.notna() & j.pb_o.notna() & j.pb_n.notna()
print("common rows", int(common.sum()), "| old-only demand rows (now pick-up)", int((j.y_o.notna() & j.y_n.isna()).sum()))
c = j[common]
print(f"B on common rows: old {rmse(c.y_o, c.pb_o):.4f}  new {rmse(c.y_o, c.pb_n):.4f}")
for name, (lo, hi) in FOLDS.items():
    f = c[c.date.between(pd.Timestamp(lo), pd.Timestamp(hi))]
    print(f"  {name}: old {rmse(f.y_o, f.pb_o):.4f}  new {rmse(f.y_o, f.pb_n):.4f}")
