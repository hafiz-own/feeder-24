"""M0b: test forecast weather vs observed weather (same windows, and train Jul-Oct). outputs/audit/m0_weather.json"""
import json
import pandas as pd
from common import OUT, load
c = load()
W = ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
te = c["test"]["weather"].assign(date=lambda x: x.ts.dt.normalize(), hour=lambda x: x.ts.dt.hour)
from feeder import load_folder
tr = load_folder("data/train")["weather"].assign(date=lambda x: x.ts.dt.normalize(), hour=lambda x: x.ts.dt.hour)
tr = tr[tr.date.dt.month.isin([7, 8, 9, 10])]
res = {}
fc, ob = te[te.source == "forecast"], te[te.source == "observed"]
stat = lambda d: pd.DataFrame({"mean": d[W].mean(), "std_hourly": d[W].std(),
                               "within_day_std": d.groupby(["date"] + (["window_id"] if "window_id" in d else []))[W].std().mean(),
                               "daily_max_mean": d.groupby(["date"] + (["window_id"] if "window_id" in d else []))[W].max().mean()}).round(3)
res["test_forecast"] = stat(fc).to_dict("index")
res["test_observed_history"] = stat(ob).to_dict("index")
res["train_observed_juloct"] = stat(tr).to_dict("index")
# per window: forecast day mean minus mean of last observed day, vs train day-to-day change
d_fc = fc.groupby("window_id")[W].mean()
last = ob[ob.date == ob.groupby("window_id").date.transform("max")].groupby("window_id")[W].mean()
res["forecast_minus_last_observed_day_mean"] = (d_fc - last).mean().round(3).to_dict()
res["forecast_minus_last_observed_day_absmean"] = (d_fc - last).abs().mean().round(3).to_dict()
trd = tr.groupby("date")[W].mean()
res["train_day_to_day_absmean"] = trd.diff().abs().mean().round(3).to_dict()
# hourly shape: forecast vs observed by hour
res["hourly_temp"] = pd.DataFrame({"fc": fc.groupby("hour").temp_c.mean(), "obs_hist": ob.groupby("hour").temp_c.mean(),
                                   "train_juloct": tr.groupby("hour").temp_c.mean()}).round(2).to_dict("index")
res["value_rounding"] = {s: {w: int(d[w].nunique()) for w in W} for s, d in [("fc", fc), ("obs", ob)]}
(OUT / "m0_weather.json").write_text(json.dumps(res, indent=1, default=str))
for k in ["test_forecast", "test_observed_history", "train_observed_juloct"]:
    print(k); print(pd.DataFrame(res[k]).T.to_string())
for k in ["forecast_minus_last_observed_day_mean", "forecast_minus_last_observed_day_absmean", "train_day_to_day_absmean", "value_rounding"]:
    print(k, res[k])
print(pd.DataFrame(res["hourly_temp"]).T.iloc[::3].to_string())
