"""M5: pipeline parity on data/test: time zones, row mapping, cleaning rates, weak-history feeders. outputs/audit/m5.json."""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import OUT, ROOT, RUN, load

sys.path.insert(0, str(ROOT / "src"))
from pipeline import forecast_b  # noqa: E402

c = load()
test, table, te_fb, bundle = c["test"], c["table"], c["te_fb"], c["bundle"]
res = {}

# 1. time zones: supply shape vs forecast shape, weather peak hour history vs target day
fc = table.groupby(["window_id", "grid_station", "hour"]).demand_mw.sum()
sup = test["supply"].set_index(["window_id", "grid_station", "hour"]).available_mw
both = pd.concat({"fc": fc, "sup": sup}, axis=1).dropna()
corr = {}
for lag in range(-3, 4):
    s = both.groupby(level=[0, 1]).sup.shift(lag)
    ok = s.notna()
    corr[lag] = round(float(np.corrcoef(both.fc[ok], s[ok])[0, 1]), 4)
res["supply_vs_forecast_corr_by_shift_h"] = corr
prof = both.groupby(level="hour").mean()
res["peak_hour"] = {"forecast": int(prof.fc.idxmax()), "supply": int(prof.sup.idxmax())}
w = test["weather"].assign(hour=lambda x: x.ts.dt.hour)
src = w.source if "source" in w else pd.Series("?", index=w.index)
res["weather_temp_peak_hour"] = {k: int(g.groupby("hour").temp_c.mean().idxmax()) for k, g in w.groupby(src)}
tr_w = c["test"]  # placeholder to keep names short
h = test["hourly"].assign(hour=lambda x: x.ts.dt.hour)
res["test_history_load_peak_hour"] = int(h.groupby("hour").load_clean.mean().idxmax())

# 2. row mapping spot check: recompute B and A for 10 random rows straight from the booster
rb = test["rows_b"].set_index("row_id")
sub_b = pd.read_csv(RUN / "task_b.csv").set_index("row_id")
sub_c = pd.read_csv(RUN / "task_c.csv").set_index("row_id")
mb = lgb.Booster(model_file=str(RUN / bundle["model_b"]))
g = np.random.default_rng(0)
checks = []
for rid in g.choice(rb.index, 10, replace=False):
    r = rb.loc[rid]
    f = te_fb[(te_fb.window_id == r.window_id) & (te_fb.feeder_id.astype(str) == str(r.feeder_id)) &
              (te_fb.date == pd.Timestamp(r.date)) & (te_fb.hour == r.hour)]
    assert len(f) == 1, (rid, len(f))
    pred = max(float(forecast_b(f).iloc[0] * mb.predict(f[bundle["features_b"]])[0]), 0)
    t = table[table.row_id_b == rid].iloc[0]
    checks.append({"row_id": int(rid), "csv": float(sub_b.loc[rid].demand_mw), "recomputed": round(pred, 6),
                   "shed_csv": int(sub_c.loc[rid].shed), "shed_table": int(t.shed)})
res["row_spot_check"] = checks
res["row_spot_check_ok"] = all(abs(x["csv"] - x["recomputed"]) < 1e-4 and x["shed_csv"] == x["shed_table"] for x in checks)

# 3. cleaning rates test vs train
flags = ["gap", "link_drop", "stuck", "spike"]
tr_h = pickle_h = None
trh = c["fb"]  # train flags are not in the cache at hour level; compare via bad_hours per feeder-day
res["bad_hours_per_feeder_day"] = {"train_7d_sum_mean": round(float(c["fb"].bad_hours.mean()), 3),
                                   "test_7d_sum_mean": round(float(te_fb.bad_hours.mean()), 3)}
res["test_flag_rates_by_window"] = h.groupby("window_id")[flags].mean().round(4).mean().to_dict()

# 4. weak history on test
res["test_dem_n_h_dist"] = te_fb.dem_n_h.value_counts(normalize=True).sort_index().round(4).to_dict()
res["train_val_dem_n_h_dist"] = c["fb"][c["fb"].fold != ""].dem_n_h.value_counts(normalize=True).sort_index().round(4).to_dict()
res["test_base_fallback_share"] = round(float(te_fb.dem_mean_h.isna().mean()), 4)
for fid in ["F12", "F40"]:
    t = table[table.feeder_id == fid]
    res[f"{fid}_test"] = {"mean_demand_mw": round(float(t.demand_mw.mean()), 3), "shed_share": round(float(t.shed.mean()), 3),
                          "mean_trip_prob": round(float(t.trip_prob.mean()), 3)}
res["shed_share_by_window"] = table.groupby("window_id").shed.mean().round(3).to_dict()
res["shed_by_hour"] = table.groupby("hour").shed.mean().round(3).to_dict()
(OUT / "m5.json").write_text(json.dumps(res, indent=2, default=str))
print(json.dumps(res, indent=1, default=str))
