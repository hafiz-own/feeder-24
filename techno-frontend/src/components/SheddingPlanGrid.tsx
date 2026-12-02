import { Lock, RotateCcw, ShieldCheck, ZapOff } from 'lucide-react'
import type { FeederMeta, StationDayReplaySummary, TaskBRow } from '../types/feeder'

interface SheddingPlanGridProps {
  feeders: FeederMeta[]
  rows: TaskBRow[]
  replay: StationDayReplaySummary
  hasManualEdits: boolean
  onToggleShed: (rowId: string) => void
  onResetEdits: () => void
}

export function SheddingPlanGrid({
  feeders,
  rows,
  replay,
  hasManualEdits,
  onToggleShed,
  onResetEdits,
}: SheddingPlanGridProps) {
  const rowMap = new Map<string, TaskBRow>()
  for (const r of rows) {
    rowMap.set(`${r.feeder_id}-${r.hour}`, r)
  }

  return (
    <div className="rounded-2xl bg-[var(--theme-bg-card)] border border-[var(--theme-border)] p-5 md:p-6 space-y-6 shadow-sm">
      {/* Header & Cost Summary */}
      <div className="flex flex-wrap items-center justify-end gap-4">
        <div className="flex flex-wrap items-center gap-3">
          {hasManualEdits && (
            <button
              onClick={onResetEdits}
              data-cursor="RESET"
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-full bg-[#14171D] border border-[#E8FF3B]/40 text-[#E8FF3B] font-mono-tech text-[11px] uppercase hover:bg-[#E8FF3B]/10 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset to Model Plan
            </button>
          )}
          <div className="badge-neon-black px-4 py-2 rounded-xl border border-[#E8FF3B]/40 font-mono-tech shadow-sm">
            <span className="text-[10px] text-[#8B8F99] block">EXPECTED COST (ON FORECAST)</span>
            <span className="text-lg font-bold text-[#E8FF3B]">{replay.total_cost.toFixed(1)}</span>
          </div>
        </div>
      </div>

      {/* 6 Replay Rules Live Telemetry Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 font-mono-tech text-xs">
        <div className="p-3 rounded-xl bg-[#14171D] border border-[#F4F3EE]/8">
          <div className="text-[10px] text-[#8B8F99]">R1: UNSERVED COST</div>
          <div className="text-base font-bold text-[#F4F3EE] mt-0.5">{replay.unserved_cost.toFixed(1)}</div>
        </div>
        <div className="p-3 rounded-xl bg-[#14171D] border border-[#F4F3EE]/8">
          <div className="text-[10px] text-[#8B8F99]">R2: OVERLOAD TRIPS</div>
          <div
            className={`text-base font-bold mt-0.5 ${
              replay.overload_hours.length > 0 ? 'text-[#FF3B30]' : 'text-[#10B981]'
            }`}
          >
            {replay.overload_hours.length} hrs
          </div>
        </div>
        <div className="p-3 rounded-xl bg-[#14171D] border border-[#F4F3EE]/8">
          <div className="text-[10px] text-[#8B8F99]">R3: PICK-UP EVENTS</div>
          <div className="badge-neon-black inline-block px-2 py-0.5 mt-0.5 rounded text-base font-bold text-[#00F0FF] border border-[#00F0FF]/30">
            {replay.pickup_hours_count}
          </div>
        </div>
        <div className="p-3 rounded-xl bg-[#14171D] border border-[#F4F3EE]/8">
          <div className="text-[10px] text-[#8B8F99]">R4: CRITICAL PENALTY</div>
          <div
            className={`text-base font-bold mt-0.5 ${
              replay.critical_penalty > 0 ? 'text-[#FF3B30]' : 'text-[#10B981]'
            }`}
          >
            {replay.critical_penalty}
          </div>
        </div>
        <div className="p-3 rounded-xl bg-[#14171D] border border-[#F4F3EE]/8">
          <div className="text-[10px] text-[#8B8F99]">R5: DAILY &gt;6H PEN</div>
          <div
            className={`text-base font-bold mt-0.5 ${
              replay.daily_limit_penalty > 0 ? 'text-[#FF3B30]' : 'text-[#10B981]'
            }`}
          >
            {replay.daily_limit_penalty}
          </div>
        </div>
        <div className="p-3 rounded-xl bg-[#14171D] border border-[#F4F3EE]/8">
          <div className="text-[10px] text-[#8B8F99]">R6: CONSEC &gt;2H PEN</div>
          <div
            className={`text-base font-bold mt-0.5 ${
              replay.consecutive_penalty > 0 ? 'text-[#FF3B30]' : 'text-[#10B981]'
            }`}
          >
            {replay.consecutive_penalty}
          </div>
        </div>
      </div>

      {/* 24-Hour Feeder Shedding Matrix */}
      <div className="overflow-x-auto pb-2">
        <div className="min-w-[860px] space-y-1.5">
          {/* Hour Headers */}
          <div className="grid grid-cols-[180px_repeat(24,minmax(0,1fr))_68px] gap-1 items-center font-mono-tech text-[10px] text-[#8B8F99] pb-1">
            <div>FEEDER / WEIGHT</div>
            {Array.from({ length: 24 }, (_, h) => (
              <div key={h} className="text-center">
                {String(h).padStart(2, '0')}
              </div>
            ))}
            <div className="text-right">OFF HRS</div>
          </div>

          {feeders.map((f) => {
            let offCount = 0
            for (let h = 0; h < 24; h++) {
              if (rowMap.get(`${f.feeder_id}-${h}`)?.shed === 1) offCount++
            }
            const exceedsDaily = offCount > 6

            return (
              <div
                key={f.feeder_id}
                className="grid grid-cols-[180px_repeat(24,minmax(0,1fr))_68px] gap-1 items-center py-1 border-t border-[#F4F3EE]/6"
              >
                <div className="pr-2 flex items-center justify-between font-mono-tech text-xs">
                  <div className="flex items-center gap-1.5">
                    <span className="font-semibold text-[#F4F3EE]">{f.feeder_id}</span>
                    {f.critical === 1 && <Lock className="w-3 h-3 text-[#00F0FF]" />}
                  </div>
                  <span className="text-[10px] text-[#8B8F99]">w={f.priority_weight}</span>
                </div>

                {Array.from({ length: 24 }, (_, h) => {
                  const row = rowMap.get(`${f.feeder_id}-${h}`)
                  const isShed = row?.shed === 1
                  const isOverload = replay.hourly[h]?.overload_tripped
                  const prevShed = h > 0 && rowMap.get(`${f.feeder_id}-${h - 1}`)?.shed === 1
                  const isPickup = !isShed && prevShed && f.critical === 0

                  return (
                    <button
                      key={h}
                      type="button"
                      disabled={!row || f.critical === 1}
                      onClick={() => row && onToggleShed(row.row_id)}
                      title={`${f.feeder_id} @ ${String(h).padStart(2, '0')}:00 — Demand: ${row?.demand_mw.toFixed(2)} MW | ${
                        f.critical === 1 ? 'CRITICAL LOCKED' : isShed ? 'SHED (1)' : 'ON (0)'
                      }`}
                      data-cursor={f.critical === 1 ? 'LOCK' : 'TOGGLE'}
                      className={`matrix-cell-btn h-8 rounded text-[9px] font-mono-tech flex items-center justify-center transition-all ${
                        f.critical === 1
                          ? isOverload
                            ? 'bg-[#FF3B30]/35 border border-[#FF3B30] text-black dark:text-[#FF3B30] cursor-not-allowed'
                            : 'bg-[#00F0FF]/12 border border-[#00F0FF]/30 text-black dark:text-[#00F0FF] cursor-not-allowed'
                          : isShed
                            ? 'bg-[#FF3B30]/80 text-black dark:text-[#F4F3EE] font-bold hover:bg-[#FF3B30] cursor-pointer'
                            : isOverload
                              ? 'bg-[#FF3B30]/25 border border-[#FF3B30]/60 text-black dark:text-[#FF3B30] cursor-pointer'
                              : isPickup
                                ? 'bg-[#E8FF3B]/20 border border-[#E8FF3B]/50 text-black dark:text-[#E8FF3B] cursor-pointer'
                                : 'bg-[#14171D] border border-[#F4F3EE]/8 text-black dark:text-[#8B8F99] hover:border-[#F4F3EE]/30 cursor-pointer'
                      }`}
                    >
                      {f.critical === 1 ? 'CR' : isShed ? 'OFF' : isPickup ? 'PK' : '·'}
                    </button>
                  )
                })}

                <div
                  className={`text-right font-mono-tech text-xs font-semibold ${
                    exceedsDaily ? 'text-[#FF3B30]' : 'text-[#8B8F99]'
                  }`}
                >
                  {offCount}/6h
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-5 pt-2 border-t border-[#F4F3EE]/10 font-mono-tech text-[11px] text-[#8B8F99]">
        <span className="flex items-center gap-2">
          <span className="w-3 h-3 rounded bg-[#FF3B30]/80 inline-block" /> <ZapOff className="w-3 h-3" /> SHED (1)
        </span>
        <span className="flex items-center gap-2">
          <span className="w-3 h-3 rounded bg-[#E8FF3B]/25 border border-[#E8FF3B]/60 inline-block" /> PK: PICK-UP SURGE
          (+12%·k)
        </span>
        <span className="flex items-center gap-2">
          <span className="w-3 h-3 rounded bg-[#00F0FF]/15 border border-[#00F0FF]/40 inline-block" />{' '}
          <ShieldCheck className="w-3 h-3 text-[#00F0FF]" /> CRITICAL LOCKED (R4)
        </span>
      </div>
    </div>
  )
}
