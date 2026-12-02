import { AlertTriangle, ShieldAlert } from 'lucide-react'
import type { FeederMeta, TaskARow } from '../types/feeder'

interface TripRiskMatrixProps {
  feeders: FeederMeta[]
  rows: TaskARow[]
  cutoff: number
}

const BLOCK_LABELS = ['00:00–06:00', '06:00–12:00', '12:00–18:00', '18:00–24:00']

export function TripRiskMatrix({ feeders, rows, cutoff }: TripRiskMatrixProps) {
  const rowLookup = new Map<string, TaskARow>()
  for (const r of rows) {
    rowLookup.set(`${r.feeder_id}-${r.block}`, r)
  }

  const flaggedCount = rows.filter((r) => r.trip_flag === 1).length

  return (
    <div className="rounded-2xl bg-[var(--theme-bg-card)] border border-[var(--theme-border)] p-5 md:p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-end gap-4 mb-5">
        {/* Live Threshold Tuner */}
        <div className="badge-neon-black flex items-center gap-4 px-4 py-2.5 rounded-xl border border-[#F4F3EE]/15 shadow-sm">
          <div>
            <div className="font-mono-tech text-[10px] text-[#8B8F99] uppercase">CUT-OFF (FIXED, CHOSEN ON CV)</div>
            <div className="font-mono-tech text-sm font-bold text-[#E8FF3B]">
              {cutoff.toFixed(4)} <span className="text-[11px] text-[#8B8F99] font-normal">({flaggedCount} flags)</span>
            </div>
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-[#F4F3EE]/12 font-mono-tech text-[11px] text-[#8B8F99] uppercase">
              <th className="py-3 pr-4">Feeder</th>
              <th className="py-3 px-3">Specs</th>
              <th className="py-3 px-3">Complaints (24h)</th>
              {BLOCK_LABELS.map((lbl, idx) => (
                <th key={lbl} className="py-3 px-2 text-center">
                  B{idx} ({lbl})
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-[#F4F3EE]/8 font-mono-tech text-xs">
            {feeders.map((f) => {
              const b0 = rowLookup.get(`${f.feeder_id}-0`)
              const complaints = b0?.complaints_24h ?? 0
              return (
                <tr key={f.feeder_id}>
                  <td className="py-3 pr-4">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-[#F4F3EE]">{f.feeder_id}</span>
                      {f.critical === 1 && (
                        <span className="badge-neon-black px-1.5 py-0.5 rounded text-[#00F0FF] border border-[#00F0FF]/40 text-[9px] font-bold uppercase">
                          CRIT
                        </span>
                      )}
                    </div>
                    <div className="text-[10px] text-[#8B8F99]">{f.category}</div>
                  </td>
                  <td className="py-3 px-3 text-[11px] text-[#8B8F99]">
                    <div>{f.transformer_age_yrs}y xfmr · {f.loss_band} loss</div>
                    <div>Cap {f.rated_capacity_mw} MW · Wt {f.priority_weight}</div>
                  </td>
                  <td className="py-3 px-3">
                    <span
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] ${
                        complaints >= 5
                          ? 'bg-[#FF3B30]/15 text-[#FF3B30]'
                          : 'bg-[#14171D] text-[#F4F3EE]'
                      }`}
                    >
                      {complaints >= 5 && <AlertTriangle className="w-3 h-3" />}
                      {complaints}
                    </span>
                  </td>
                  {[0, 1, 2, 3].map((b) => {
                    const row = rowLookup.get(`${f.feeder_id}-${b}`)
                    const prob = row?.trip_prob ?? 0
                    const flagged = row?.trip_flag === 1
                    return (
                      <td key={b} className="py-2.5 px-2 text-center">
                        <div
                          className={`inline-flex flex-col items-center justify-center w-24 py-1.5 rounded-lg border bg-transparent transition-colors ${
                            flagged
                              ? 'border-[#FF3B30] shadow-[0_0_8px_rgba(255,59,48,0.2)]'
                              : prob >= cutoff * 0.75
                                ? 'border-[#EAB308] dark:border-[#E8FF3B] shadow-[0_0_8px_rgba(234,179,8,0.2)]'
                                : 'border-slate-400/60 dark:border-slate-500/50'
                          }`}
                        >
                          <span className="font-bold text-[var(--theme-text-primary)]">{(prob * 100).toFixed(1)}%</span>
                          <span className="text-[9px] uppercase tracking-wider flex items-center gap-1 text-[var(--theme-text-secondary)]">
                            {flagged ? (
                              <>
                                <ShieldAlert className="w-2.5 h-2.5 text-[#FF3B30]" /> TRIP=1
                              </>
                            ) : (
                              'TRIP=0'
                            )}
                          </span>
                        </div>
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
