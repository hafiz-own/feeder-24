import pandas as pd, numpy as np
D='data/'
f=pd.read_csv(D+'feeders.csv').set_index('feeder_id')
m=pd.read_csv(D+'train/meter_readings.csv').drop_duplicates(); m['ts']=pd.to_datetime(m.ts)+pd.Timedelta(hours=5)
m=m.sort_values(['feeder_id','ts'])
big=m.load>200
for fid,g in m[big].groupby('feeder_id'): print('kW period',fid,g.ts.min(),g.ts.max(),len(g), 'nonbig inside', ((m.feeder_id==fid)&(m.ts.between(g.ts.min(),g.ts.max()))&~big&(m.load>0)).sum())
# dup rows identical?
raw=pd.read_csv(D+'train/meter_readings.csv'); d=raw[raw.duplicated(['feeder_id','ts'],keep=False)]; print('dup key groups with differing load', (d.groupby(['feeder_id','ts']).load.nunique()>1).sum())
# zeros vs voltage and trips/shedding
m['load']=np.where(big,m.load/1000,m.load)
print('zero load & volt0', ((m.load==0)&(m.voltage_kv==0)).sum(), 'zero load volt>0', ((m.load==0)&(m.voltage_kv>0)).sum(), 'volt0 load>0', ((m.load>0)&(m.voltage_kv==0)).sum())
# build outage hour flags from trip log and shedding
t=pd.read_csv(D+'train/trip_log.csv'); t['a']=pd.to_datetime(t.trip_time); t['b']=pd.to_datetime(t.restored_time)
s=pd.read_csv(D+'train/shedding_log.csv'); s['d']=pd.to_datetime(s.date,format='%d/%m/%Y'); s['a']=s.d+pd.to_timedelta(s.start_time+':00'); s['b']=s.d+pd.to_timedelta(s.end_time+':00'); s.loc[s.b<=s.a,'b']+=pd.Timedelta(days=1)
print('shed dur h', ((s.b-s.a).dt.total_seconds()/3600).value_counts().sort_index().to_dict(), 'start minute', s.a.dt.minute.value_counts().to_dict())
s=s.sort_values(['feeder_id','a']); ov=(s.a<s.groupby('feeder_id').b.shift()).sum(); print('shed overlaps', ov)
def frac(ev):  # fraction of each meter hour [ts, ts+1h) covered by events
    rows=[]
    for r in ev.itertuples():
        h=r.a.floor('h')
        while h<r.b:
            cov=(min(r.b,h+pd.Timedelta(hours=1))-max(r.a,h)).total_seconds()/3600; rows.append((r.feeder_id,h,cov)); h+=pd.Timedelta(hours=1)
    return pd.DataFrame(rows,columns=['feeder_id','ts','cov']).groupby(['feeder_id','ts'])['cov'].sum().clip(upper=1)
m=m.set_index(['feeder_id','ts']); m['shed']=frac(s); m['trip']=frac(t); m=m.fillna({'shed':0,'trip':0}).reset_index()
m['off']=(m.shed+m.trip).clip(upper=1)
m['rel']=m.load/m.groupby(['feeder_id',m.ts.dt.hour]).load.transform('median')
print('rel load by off fraction', m.groupby(pd.cut(m.off,[-.01,0,.25,.5,.75,.99,1])).rel.median().round(2).to_dict())
print('zero load explained by full off', ((m.load==0)&(m.off>=.99)).sum(), 'of', (m.load==0).sum())
# pick-up: first hour after outage
m['prev_off']=m.groupby('feeder_id').off.shift(); print('rel load first full hour after off', m[(m.off==0)&(m.prev_off>=.99)].rel.median().round(3), 'normal', m[(m.off==0)&(m.prev_off==0)].rel.median().round(3))
# station change / rearrangement: correlation of F40 with GS2 feeders around 2026-02
p=m.pivot_table(index='ts',columns='feeder_id',values='load'); dd=p['2026-01-01':'2026-03-31'].resample('D').mean()
ch=(dd['2026-02-08':'2026-02-28'].mean()/dd['2026-01-08':'2026-01-28'].mean()).sort_values(); print('Feb/Jan daily mean ratio lowest', ch.head(4).round(2).to_dict(), 'F40 first reading', m[(m.feeder_id=='F40')&(m.load>0)].ts.min())
# other level shifts: monthly median ratio after scale fix
mo=m.groupby(['feeder_id',m.ts.dt.to_period('M')]).load.median().unstack(); jump=(mo/mo.shift(axis=1)).stack(); print('monthly jumps >1.6 or <0.6', jump[(jump>1.6)|(jump<.6)].round(2).to_dict())
# complaints: per feeder-day same across blocks?
l=pd.read_csv(D+'train/task_a_labels.csv'); print('complaints unique per feeder-day', l.groupby(['feeder_id','date']).complaints_24h.nunique().value_counts().to_dict())
l['dt']=pd.to_datetime(l.date); l=l.sort_values(['feeder_id','dt','block'])
day=l.groupby(['feeder_id','dt']).agg(c=('complaints_24h','first'),trip=('trip','max')).reset_index(); day['prev_trip']=day.groupby('feeder_id').trip.shift()
print('corr c~same-day trip', day.c.corr(day.trip).round(3), 'c~prev-day trip', day.c.corr(day.prev_trip).round(3))
ta=pd.read_csv(D+'test/task_a_rows.csv'); print('complaints train mean/std', l.complaints_24h.mean().round(2), l.complaints_24h.std().round(2), '| train no-trip day', day[day.trip==0].c.mean().round(2), '| test', ta.complaints_24h.mean().round(2), ta.complaints_24h.std().round(2), 'test unique per feeder-day', ta.groupby(['window_id','feeder_id']).complaints_24h.nunique().max())
# by month train complaints (season)
print('train complaints by month', l.groupby(l.dt.dt.month).complaints_24h.mean().round(2).to_dict())
print('train trip rate by month', l.groupby(l.dt.dt.month).trip.mean().round(3).to_dict())
m[['feeder_id','ts','load','voltage_kv','shed','trip','off']].to_parquet('scratch/meter_flags.parquet')
