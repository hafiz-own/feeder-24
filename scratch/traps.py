import pandas as pd, numpy as np
D='data/'
f=pd.read_csv(D+'feeders.csv'); print(f.groupby('grid_station').size().to_dict()); print(f.category.value_counts().to_dict(), 'critical',f.critical.sum(), 'prio',f.priority_weight.value_counts().to_dict()); print('commissioned>2025:',f[f.commissioned>'2025'][['feeder_id','grid_station','commissioned']].to_dict('records'))
m=pd.read_csv(D+'train/meter_readings.csv'); m['ts']=pd.to_datetime(m.ts)
print('meter ids', sorted(m.feeder_id.unique())[:5], m.feeder_id.nunique(), 'odd ids', [x for x in m.feeder_id.unique() if not (len(x)==3 and x[0]=='F')])
print('ts range', m.ts.min(), m.ts.max(), 'minutes!=0', (m.ts.dt.minute!=0).sum())
print('dups exact', m.duplicated().sum(), 'dup key', m.duplicated(['feeder_id','ts']).sum())
print('load desc', m.load.describe().round(2).to_dict()); print('nan load',m.load.isna().sum(),'zero',(m.load==0).sum(),'neg',(m.load<0).sum())
print('voltage desc', m.voltage_kv.describe().round(2).to_dict())
# expected rows
exp=40*len(pd.date_range('2025-03-01','2026-07-01',freq='h',inclusive='left')); print('rows',len(m),'expected',exp)
# per-feeder monthly median load, look for scale jumps
m['mo']=m.ts.dt.to_period('M')
p=m.groupby(['feeder_id','mo']).load.median().unstack()
r=(p.max(1)/p.min(1)).sort_values(ascending=False); print('max/min monthly median ratio top:', r.head(8).round(1).to_dict())
fc=f.set_index('feeder_id').capacity_mw; q=m.groupby('feeder_id').load.quantile(.99); print('p99/capacity top', (q/fc).sort_values(ascending=False).head(6).round(2).to_dict())
# stuck values: runs of identical load >=6
m=m.sort_values(['feeder_id','ts']); g=(m.load!=m.groupby('feeder_id').load.shift()).cumsum(); rl=m.groupby(g).load.transform('size'); print('rows in stuck runs>=6:', (rl>=6).sum())
# UTC check: hour-of-day profile of mean load (UTC); peak hour
print('mean load by UTC hour', m.groupby(m.ts.dt.hour).load.mean().round(2).idxmax(), m.groupby(m.ts.dt.hour).load.mean().round(2).idxmin())
# shedding: dates
s=pd.read_csv(D+'train/shedding_log.csv'); print('shed type', s.type.value_counts().to_dict(), 'feeder ids odd', [x for x in s.feeder_id.unique() if not (len(x)==3 and x[0]=='F')][:10])
print('date samples', s.date.sample(8,random_state=1).tolist(), 'time samples', s.start_time.sample(6,random_state=1).tolist(), s.end_time.sample(6,random_state=2).tolist())
print('date formats', s.date.str.replace(r'\d','9',regex=True).value_counts().to_dict())
print('time formats', pd.concat([s.start_time,s.end_time]).str.replace(r'\d','9',regex=True).value_counts().to_dict())
print('shed dups', s.duplicated().sum(), 'end<start', (s.end_time<s.start_time).sum())
t=pd.read_csv(D+'train/trip_log.csv'); print('trip cause', t.cause.value_counts(dropna=False).to_dict()); print('trip fmt', t.trip_time.str.replace(r'\d','9',regex=True).value_counts().to_dict(), 'ids odd',[x for x in t.feeder_id.unique() if not (len(x)==3 and x[0]=='F')][:10], 'dups',t.duplicated().sum())
t['a']=pd.to_datetime(t.trip_time,errors='coerce'); t['b']=pd.to_datetime(t.restored_time,errors='coerce'); dur=(t.b-t.a).dt.total_seconds()/3600; print('trip dur h', dur.describe().round(2).to_dict(), 'neg',(dur<0).sum())
l=pd.read_csv(D+'train/task_a_labels.csv'); print('labels rate', l.trip.mean().round(4), 'by block', l.groupby('block').trip.mean().round(3).to_dict(), 'dates', l.date.min(), l.date.max(), 'rows/feeder-day', len(l)/l.groupby(['feeder_id','date']).ngroups)
# check labels match trip_log
t['date']=t.a.dt.strftime('%Y-%m-%d'); t['block']=t.a.dt.hour//6; tt=t.groupby(['feeder_id','date','block']).size().rename('n').reset_index(); j=l.merge(tt,how='left'); print('label vs triplog: label1&log0',((j.trip==1)&j.n.isna()).sum(),'label0&log1',((j.trip==0)&j.n.notna()).sum())
w=pd.read_csv(D+'train/weather.csv'); print('weather source',w.source.value_counts().to_dict(),'range',w.ts_local.min(),w.ts_local.max(),'dups',w.ts_local.duplicated().sum(), 'nan',w.isna().sum().to_dict())
print('complaints vs trip', l.groupby('trip').complaints_24h.describe().round(2).to_string())
