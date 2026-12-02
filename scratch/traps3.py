import pandas as pd, numpy as np
D='data/'
f=pd.read_csv(D+'feeders.csv').set_index('feeder_id'); print('F12,F15,F40 station', f.loc[['F12','F15','F40'],'grid_station'].to_dict())
l=pd.read_csv(D+'train/task_a_labels.csv')
print('complaints by block, trip=0/1', l.groupby(['block','trip']).complaints_24h.mean().round(2).unstack().to_dict())
l['dt']=pd.to_datetime(l.date); l=l.sort_values(['feeder_id','dt','block'])
b0=l[l.block==0].set_index(['feeder_id','dt']).complaints_24h; dt=l.groupby(['feeder_id','dt']).trip.max(); pt=dt.groupby(level=0).shift()
x=pd.DataFrame({'b0':b0,'trip':dt,'prev':pt}).dropna(); print('block0 complaints corr: day trip', x.b0.corr(x.trip).round(3), 'prev-day trip', x.b0.corr(x.prev).round(3), 'mean b0', x.b0.mean().round(2))
from sklearn.metrics import roc_auc_score as auc
print('AUC of complaints alone on train trip', round(auc(l.trip,l.complaints_24h),3))
# test
tm=pd.read_csv(D+'test/meter_readings.csv'); tm['ts']=pd.to_datetime(tm.ts)+pd.Timedelta(hours=5)
ta=pd.read_csv(D+'test/task_a_rows.csv'); tb=pd.read_csv(D+'test/task_b_rows.csv')
tgt=ta.groupby('window_id').date.first(); hist=tm.groupby('window_id').ts.agg(['min','max'])
print(pd.concat([tgt,hist],axis=1).to_string())
print('test big loads', (tm.load>200).sum(), 'feeders', tm[tm.load>200].feeder_id.unique().tolist(), 'dups', tm.duplicated().sum())
w=pd.read_csv(D+'test/weather.csv'); w['d']=w.ts_local.str[:10]; w=w.merge(tgt.rename('tgt'),left_on='window_id',right_index=True)
print('weather source on target day', w[w.d==w.tgt].source.value_counts().to_dict(), 'before', w[w.d<w.tgt].source.value_counts().to_dict(), 'after', (w.d>w.tgt).sum())
for k in ['temp_c','humidity','wind_kmh','rain_mm','cloud_pct']: print(k, 'tgt',w[w.d==w.tgt][k].mean().round(2), 'hist',w[w.d<w.tgt][k].mean().round(2))
for name,col in [('shedding_log','date'),('trip_log','trip_time')]:
    x=pd.read_csv(D+f'test/{name}.csv'); dd=pd.to_datetime(x[col],dayfirst=(name=='shedding_log')).dt.strftime('%Y-%m-%d'); x=x.assign(d=dd).merge(tgt.rename('tgt'),left_on='window_id',right_index=True); print(name,'rows on/after target', (x.d>=x.tgt).sum(), 'of', len(x))
ss=pd.read_csv(D+'test/station_supply.csv'); print('supply rows/window', ss.groupby('window_id').size().unique(), 'dates==tgt', (ss.date==ss.window_id.map(tgt)).all())
# supply vs recent demand level: compare to station sum of last-day load same hour
tm['load']=np.where(tm.load>200,tm.load/1000,tm.load); tm=tm.drop_duplicates(); tm['gs']=tm.feeder_id.map(f.grid_station); tm['h']=tm.ts.dt.hour
st=tm.groupby(['window_id','gs','h']).load.sum()/7  # avg daily
st=st.rename('hist').reset_index().merge(ss,left_on=['window_id','gs','h'],right_on=['window_id','grid_station','hour'])
print('supply/hist station load ratio', (st.available_mw/st['hist']).describe().round(2).to_dict())
print('test windows weekday', pd.to_datetime(tgt).dt.day_name().tolist())
