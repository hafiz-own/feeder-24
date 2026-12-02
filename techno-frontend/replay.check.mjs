// node replay.check.mjs   (backend running): UI replay cost must equal src/pipeline.py's for every station-day
import assert from 'node:assert'
import { evaluateStationDayReplay as ev } from './src/utils/replayEngine.ts'
const res = await fetch('http://localhost:8000/api/infer-path', { method: 'POST', body: '{"folder_path":"data/test"}' })
const d = await res.json()
let tightest = null
for (const e of d.expected_cost) {
  const same = (r) => r.window_id === e.window_id && r.grid_station === e.grid_station
  const r = ev(d.feeders.filter((f) => f.grid_station === e.grid_station), d.task_b.filter(same), d.station_supply.filter(same))
  assert(Math.abs(r.total_cost - e.total) < 0.11, `${e.window_id} ${e.grid_station}: ui ${r.total_cost} py ${e.total}`)
  const off = d.task_b.filter((x) => same(x) && x.shed).length
  if (!tightest || off > tightest.off) tightest = { ...e, off, overload_hours: r.overload_hours.length }
}
console.log('ok', d.expected_cost.length, 'station-days; most shed:', tightest)
