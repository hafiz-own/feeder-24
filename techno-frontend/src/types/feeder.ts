export type FeederCategory = 'Residential' | 'Commercial' | 'Industrial' | 'Mixed'

export interface FeederMeta {
  feeder_id: string
  grid_station: string
  category: FeederCategory
  critical: 0 | 1
  rated_capacity_mw: number
  transformer_age_yrs: number
  loss_band: string
  priority_weight: number
  commissioning_date: string
}

export interface TaskARow {
  row_id: string
  window_id: number
  target_date: string
  feeder_id: string
  grid_station: string
  block: 0 | 1 | 2 | 3 // 0: 00-06, 1: 06-12, 2: 12-18, 3: 18-24
  complaints_24h: number
  trip_prob: number
  trip_flag: 0 | 1
}

export interface TaskBRow {
  row_id: string
  window_id: number
  target_date: string
  feeder_id: string
  grid_station: string
  hour: number // 0..23 PKT
  demand_mw: number
  shed: 0 | 1
}

export interface StationSupplyHour {
  window_id: number
  target_date: string
  grid_station: string
  hour: number
  available_mw: number
  temp_c: number | null
  humidity_pct: number | null
}

export interface ModelMetrics {
  task_a_roc_auc: number
  task_a_f1: number
  task_a_cutoff: number
  task_b_rmse_mw: number
  task_b_r2: number
  inference_time_ms: number
  model_size_mb: number
  model_name: string
}

export interface InferenceResponse {
  mode: 'live-backend'
  run_id: string
  timestamp: string
  windows: Array<{
    window_id: number
    target_date: string
    is_ramadan: boolean
    is_holiday: boolean
  }>
  stations: string[]
  feeders: FeederMeta[]
  task_a: TaskARow[]
  task_b: TaskBRow[]
  station_supply: StationSupplyHour[]
  csv: { a: string; b: string; c: string }
  metrics: ModelMetrics
}

export interface ReplayHourBreakdown {
  hour: number
  available_mw: number
  base_demand_mw: number
  pickup_extra_mw: number
  served_demand_mw: number
  overload_tripped: boolean
  unserved_cost: number
  critical_penalty: number
  daily_limit_penalty: number
  consecutive_penalty: number
  total_cost: number
}

export interface StationDayReplaySummary {
  total_cost: number
  unserved_cost: number
  critical_penalty: number
  daily_limit_penalty: number
  consecutive_penalty: number
  overload_hours: number[]
  pickup_hours_count: number
  shed_feeder_hours: number
  hourly: ReplayHourBreakdown[]
}
