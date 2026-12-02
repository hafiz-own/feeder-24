import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'
import type { ReplayHourBreakdown, StationSupplyHour } from '../types/feeder'

interface DemandForecastChartProps {
  hourly: ReplayHourBreakdown[]
  supply: StationSupplyHour[]
  station: string
  targetDate: string
}

export function DemandForecastChart({ hourly, supply, station, targetDate }: DemandForecastChartProps) {
  const [hoverHour, setHoverHour] = useState<number | null>(null)
  const demandPathRef = useRef<SVGPathElement>(null)
  const servedPathRef = useRef<SVGPathElement>(null)

  const width = 920
  const height = 280
  const padL = 46
  const padR = 20
  const padT = 22
  const padB = 34
  const plotW = width - padL - padR
  const plotH = height - padT - padB

  const maxMw = Math.max(
    45,
    ...hourly.map((h) => Math.max(h.available_mw, h.base_demand_mw + h.pickup_extra_mw, h.served_demand_mw)),
  ) * 1.08

  const xFor = (hr: number) => padL + (hr / 23) * plotW
  const yFor = (mw: number) => padT + plotH - (mw / maxMw) * plotH

  const buildPath = (pts: Array<[number, number]>) =>
    pts.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ')

  const availPath = buildPath(hourly.map((h) => [xFor(h.hour), yFor(h.available_mw)]))
  const basePath = buildPath(hourly.map((h) => [xFor(h.hour), yFor(h.base_demand_mw)]))
  const servedPath = buildPath(hourly.map((h) => [xFor(h.hour), yFor(h.served_demand_mw)]))

  useEffect(() => {
    const paths = [demandPathRef.current, servedPathRef.current].filter(Boolean) as SVGPathElement[]
    for (const p of paths) {
      const len = p.getTotalLength()
      gsap.fromTo(
        p,
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 0.9, ease: 'power3.out' },
      )
    }
  }, [station, targetDate, hourly])

  const active = hoverHour !== null ? hourly[hoverHour] : null
  const activeWeather = hoverHour !== null ? supply.find((s) => s.hour === hoverHour) : null

  return (
    <div className="rounded-2xl bg-[var(--theme-bg-card)] border border-[var(--theme-border)] p-5 md:p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
        <div>
          <h3 className="font-display text-xl md:text-2xl font-bold uppercase">
            {station} — {targetDate}
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono-tech text-[11px]">
          <span className="badge-neon-black px-2.5 py-1 rounded-md text-[#00F0FF] border border-[#00F0FF]/30 font-semibold shadow-sm">
            AVAILABLE MW
          </span>
          <span className="badge-neon-black px-2.5 py-1 rounded-md text-[#8B8F99] border border-[#8B8F99]/30 font-semibold shadow-sm">
            UNSHED DEMAND
          </span>
          <span className="badge-neon-black px-2.5 py-1 rounded-md text-[#E8FF3B] border border-[#E8FF3B]/30 font-semibold shadow-sm">
            SERVED + PICKUP
          </span>
        </div>
      </div>

      {/* Interactive SVG Telemetry Chart */}
      <div className="relative w-full overflow-x-auto">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[640px] h-auto select-none">
          {/* Y-axis gridlines */}
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const val = maxMw * t
            const y = yFor(val)
            return (
              <g key={t}>
                <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="rgba(244,243,238,0.08)" strokeWidth="1" />
                <text x={padL - 8} y={y + 4} textAnchor="end" fill="#8B8F99" fontSize="10" fontFamily="JetBrains Mono">
                  {val.toFixed(0)}
                </text>
              </g>
            )
          })}

          {/* X-axis hour ticks */}
          {[0, 3, 6, 9, 12, 15, 18, 21, 23].map((hr) => (
            <text
              key={hr}
              x={xFor(hr)}
              y={height - 10}
              textAnchor="middle"
              fill="#8B8F99"
              fontSize="10"
              fontFamily="JetBrains Mono"
            >
              {String(hr).padStart(2, '0')}:00
            </text>
          ))}

          {/* Overload highlight bars */}
          {hourly.map((h) =>
            h.overload_tripped ? (
              <rect
                key={`ov-${h.hour}`}
                x={xFor(h.hour) - 10}
                y={padT}
                width={20}
                height={plotH}
                fill="rgba(255, 59, 48, 0.16)"
              />
            ) : null,
          )}

          {/* Available Capacity Envelope */}
          <path d={availPath} fill="none" stroke="#00F0FF" strokeWidth="2" strokeDasharray="6 4" />

          {/* Base Demand (what feeders ask for) */}
          <path ref={demandPathRef} d={basePath} fill="none" stroke="#8B8F99" strokeWidth="1.8" opacity="0.7" />

          {/* Served Demand after Shedding + Pick-up */}
          <path ref={servedPathRef} d={servedPath} fill="none" stroke="#E8FF3B" strokeWidth="2.6" />

          {/* Hover vertical guide */}
          {active && (
            <line
              x1={xFor(active.hour)}
              y1={padT}
              x2={xFor(active.hour)}
              y2={padT + plotH}
              stroke="#E8FF3B"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
          )}

          {/* Interactive hit zones per hour */}
          {hourly.map((h) => (
            <rect
              key={`hit-${h.hour}`}
              x={xFor(h.hour) - plotW / 48}
              y={padT}
              width={plotW / 24}
              height={plotH}
              fill="transparent"
              onMouseEnter={() => setHoverHour(h.hour)}
              onMouseLeave={() => setHoverHour(null)}
              className="cursor-crosshair"
            />
          ))}
        </svg>
      </div>

      {/* Telemetry Readout Bar */}
      <div className="mt-4 pt-4 border-t border-[#F4F3EE]/10 grid grid-cols-2 sm:grid-cols-6 gap-3 font-mono-tech text-xs">
        <div>
          <span className="text-[#8B8F99] block text-[10px]">HOUR (PKT)</span>
          <span className="text-[#F4F3EE] font-semibold">
            {active ? `${String(active.hour).padStart(2, '0')}:00` : 'HOVER CHART'}
          </span>
        </div>
        <div>
          <span className="text-[#8B8F99] block text-[10px]">AVAILABLE</span>
          <span className="badge-neon-black inline-block px-2 py-0.5 mt-0.5 rounded text-[#00F0FF] font-semibold border border-[#00F0FF]/25">
            {active ? `${active.available_mw.toFixed(2)} MW` : '—'}
          </span>
        </div>
        <div>
          <span className="text-[#8B8F99] block text-[10px]">ASKED DEMAND</span>
          <span className="text-[#F4F3EE] font-semibold">
            {active ? `${active.base_demand_mw.toFixed(2)} MW` : '—'}
          </span>
        </div>
        <div>
          <span className="text-[#8B8F99] block text-[10px]">PICK-UP SURGE</span>
          <span className="badge-neon-black inline-block px-2 py-0.5 mt-0.5 rounded text-[#E8FF3B] font-semibold border border-[#E8FF3B]/25">
            {active ? `+${active.pickup_extra_mw.toFixed(2)} MW` : '—'}
          </span>
        </div>
        <div>
          <span className="text-[#8B8F99] block text-[10px]">WEATHER</span>
          <span className="text-[#F4F3EE]">
            {activeWeather ? `${activeWeather.temp_c}°C / ${activeWeather.humidity_pct}%` : '—'}
          </span>
        </div>
        <div>
          <span className="text-[#8B8F99] block text-[10px]">BREAKER STATUS</span>
          <span className={active?.overload_tripped ? 'text-[#FF3B30] font-bold' : 'text-[#10B981] font-semibold'}>
            {active ? (active.overload_tripped ? 'OVERLOAD TRIP' : 'NOMINAL') : '—'}
          </span>
        </div>
      </div>
    </div>
  )
}
