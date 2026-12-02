import sys; sys.path.insert(0, 'src')
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
h = pd.read_parquet('outputs/clean/hourly.parquet')
raw = pd.read_csv('data/train/meter_readings.csv'); raw['ts'] = pd.to_datetime(raw.ts) + pd.Timedelta(hours=5)
# kW boundary check: clean-hour readings far below normal near each switch
for fid in ['F04','F05','F13','F15','F24','F26','F33']:
    g = h[h.feeder_id == fid]; sw = g[g.kw_fixed & (g.load > 0)].ts.max()
    near = g[(g.ts - sw).abs() <= pd.Timedelta(hours=24)]
    med = g.demand.median()
    print(fid, 'switch', sw, 'demand hours within 24h of switch below 0.1x median:', int((near.demand < .1*med).sum()))
fig, ax = plt.subplots(3, 2, figsize=(15, 11))
r = raw[raw.feeder_id=='F04'].sort_values('ts'); ax[0,0].plot(r.ts, r.load, lw=.3); ax[0,0].set_yscale('log'); ax[0,0].set_title('F04 BEFORE: raw load (log scale)')
c = h[h.feeder_id=='F04']; ax[0,1].plot(c.ts, c.load_clean, lw=.3); ax[0,1].set_title('F04 AFTER: kW fixed, bad readings removed (MW)')
for fid, a in [('F15', ax[1,0])]:
    c = h[h.feeder_id==fid].set_index('ts')['2026-01-14':'2026-01-28']; a.plot(c.index, c.load_clean); a.set_title(f'{fid} around its kW to MW switch (after cleaning, MW)')
c = h[h.feeder_id=='F02'].set_index('ts')['2025-07-10':'2025-07-14']
ax[1,1].plot(c.index, c.load, color='lightgray', lw=3, label='meter load'); ax[1,1].plot(c.index, c.demand, marker='.', label='demand target (clean hours only)')
ax[1,1].fill_between(c.index, 0, c.off_frac*c.load.max(), color='r', alpha=.2, label='outage share'); ax[1,1].scatter(c.index[c.pickup], c.load[c.pickup], color='orange', zorder=5, label='pick-up hour (excluded)'); ax[1,1].legend(fontsize=8); ax[1,1].set_title('F02: load vs demand target')
s = h[h.stuck]; e = s.iloc[len(s)//2]; c = h[(h.feeder_id==e.feeder_id)&((h.ts-e.ts).abs()<=pd.Timedelta(hours=48))].set_index('ts')
ax[2,0].plot(c.index, c.load, color='lightgray', lw=3, label='meter load'); ax[2,0].plot(c.index, c.load_clean, label='after cleaning'); ax[2,0].legend(); ax[2,0].set_title(f'{e.feeder_id}: frozen meter removed (flat line)')
d = h[h.feeder_id.isin(['F12','F40'])].pivot_table(index='ts', columns='feeder_id', values='demand').resample('D').mean()['2025-12-01':'2026-04-30']; d.plot(ax=ax[2,1]); ax[2,1].set_title('F12 and F40 daily mean demand (load transfer 1 Feb 2026)')
plt.tight_layout(); plt.savefig('outputs/eda/clean_check.png', dpi=80)
