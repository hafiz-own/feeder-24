import { useEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import { Activity, ArrowDownRight, Zap } from 'lucide-react'
import { MagneticButton } from './MagneticButton'
import { PowerGridBackdrop } from './PowerGridBackdrop'

gsap.registerPlugin(ScrollTrigger)

interface HeroTelemetryProps {
  theme?: 'dark' | 'light'
  onJumpToConsole: () => void
  onOpenIngest: () => void
}

export function HeroTelemetry({ theme = 'dark', onJumpToConsole, onOpenIngest }: HeroTelemetryProps) {
  const sectionRef = useRef<HTMLElement>(null)
  const titleRef = useRef<HTMLHeadingElement>(null)
  const tickerRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const ctx = gsap.context(() => {
      // Initial staggered kinetic reveal
      gsap.from('.hero-reveal', {
        yPercent: 115,
        opacity: 0,
        duration: 1.0,
        stagger: 0.08,
        ease: 'power4.out',
        delay: 0.1,
      })

      gsap.from('.hero-fade', {
        y: 26,
        opacity: 0,
        duration: 0.85,
        stagger: 0.09,
        ease: 'power3.out',
        delay: 0.35,
      })

      // ScrollTrigger: scale & fade hero title as user scrolls into control room
      if (titleRef.current && sectionRef.current) {
        gsap.to(titleRef.current, {
          scale: 0.9,
          opacity: 0.3,
          y: -36,
          scrollTrigger: {
            trigger: sectionRef.current,
            start: 'top top',
            end: 'bottom top',
            scrub: true,
          },
        })
      }

      // ScrollTrigger: horizontal kinetic marquee scrub
      if (tickerRef.current && sectionRef.current) {
        gsap.to(tickerRef.current, {
          xPercent: -18,
          scrollTrigger: {
            trigger: sectionRef.current,
            start: 'top top',
            end: 'bottom top',
            scrub: 0.6,
          },
        })
      }
    }, sectionRef)

    return () => ctx.revert()
  }, [])

  return (
    <section
      ref={sectionRef}
      className="relative min-h-[88vh] flex flex-col justify-between pt-24 pb-10 px-5 md:px-10 border-b border-[#F4F3EE]/10 overflow-hidden"
    >
      {/* Pure CSS + SVG + GSAP Animated Dusk Transmission Towers & Power Lines */}
      <PowerGridBackdrop theme={theme} />

      {/* Ambient radial voltage glow */}
      <div className="pointer-events-none absolute -top-32 right-[-10%] z-0 w-[540px] h-[540px] rounded-full bg-[#E8FF3B]/10 blur-[130px]" />
      <div className="pointer-events-none absolute bottom-0 left-[-8%] z-0 w-[420px] h-[420px] rounded-full bg-[#00F0FF]/10 blur-[120px]" />

      {/* Main Editorial Hero */}
      <div className="relative z-10 max-w-4xl my-auto py-12 space-y-6">
        <h1
          ref={titleRef}
          className={`font-display text-5xl sm:text-7xl xl:text-[5.8rem] font-extrabold leading-[0.94] uppercase ${
            theme === 'light' ? 'text-slate-900 drop-shadow-sm' : 'text-[#F4F3EE]/85 drop-shadow-[0_2px_18px_rgba(7,8,10,0.65)]'
          }`}
        >
          <span className="char-mask block">
            <span className="hero-reveal inline-block">FEEDER</span>
            <span className={`hero-reveal inline-block ml-3 ${theme === 'light' ? 'text-emerald-700' : 'text-[#E8FF3B]/90'}`}>-24</span>
          </span>
          <span className="char-mask block">
            <span className={`hero-reveal inline-block ${theme === 'light' ? 'text-slate-800' : 'text-[#F4F3EE]/75'}`}>AUTONOMOUS</span>
          </span>
          <span className="char-mask block">
            <span className={`hero-reveal inline-block text-transparent bg-clip-text ${
              theme === 'light'
                ? 'bg-gradient-to-r from-sky-600 via-slate-900 to-emerald-700'
                : 'bg-gradient-to-r from-[#00F0FF]/90 via-[#F4F3EE]/80 to-[#E8FF3B]/90'
            }`}>
              GRID DISPATCH
            </span>
          </span>
        </h1>

        <div className="hero-fade max-w-xl">
          <p className={`text-base sm:text-lg leading-relaxed ${
            theme === 'light'
              ? 'p-4 sm:p-5 rounded-2xl backdrop-blur-xs border bg-white/35 border-slate-200/40 text-slate-800 shadow-sm'
              : 'text-[#F4F3EE]/85 drop-shadow-[0_1px_12px_rgba(7,8,10,0.85)]'
          }`}>
            Evening control-room engine for Lahore Distribution Company. Runs trained ML models on{' '}
            <code className={`font-mono-tech text-sm px-1.5 py-0.5 rounded ${
              theme === 'light' ? 'text-slate-900 bg-white/80 border border-slate-300' : 'text-[#E8FF3B] bg-[#14171D]/80 border border-[#E8FF3B]/30'
            }`}>data/test</code>{' '}
            windows to forecast hourly feeder demand, score 6-hour trip risk, and synthesize minimum-cost load-shedding
            schedules.
          </p>
        </div>

        <div className="hero-fade flex flex-wrap items-center gap-4 pt-2">
          <MagneticButton
            onClick={onOpenIngest}
            cursorLabel="LOAD"
            className={`group relative inline-flex items-center gap-3 px-7 py-4 font-semibold text-sm uppercase tracking-wider rounded-full transition-colors cursor-pointer ${
              theme === 'light'
                ? 'bg-slate-900 text-white hover:bg-slate-800 shadow-lg'
                : 'bg-[#E8FF3B] text-[#07080A] hover:bg-[#f2ff75]'
            }`}
          >
            <Zap className="w-4 h-4 fill-current" />
            <span>Load Test Folder &amp; Run Models</span>
            <ArrowDownRight className="w-4 h-4 transition-transform group-hover:translate-x-0.5 group-hover:translate-y-0.5" />
          </MagneticButton>

          <MagneticButton
            onClick={onJumpToConsole}
            cursorLabel="OPEN"
            className={`inline-flex items-center gap-3 px-6 py-4 font-mono-tech text-xs uppercase tracking-widest rounded-full transition-colors cursor-pointer ${
              theme === 'light'
                ? 'bg-white/90 text-slate-800 border border-slate-300 hover:border-slate-500 shadow-sm'
                : 'bg-[#14171D]/85 backdrop-blur-md text-[#F4F3EE] border border-[#F4F3EE]/15 hover:border-[#00F0FF]/60'
            }`}
          >
            <Activity className={`w-4 h-4 ${theme === 'light' ? 'text-sky-600' : 'text-[#00F0FF]'}`} />
            <span>Inspect Control Room</span>
          </MagneticButton>
        </div>
      </div>

      {/* Scroll-scrubbed horizontal kinetic ticker */}
      <div className={`relative z-10 overflow-hidden border-t pt-5 ${
        theme === 'light' ? 'border-slate-300' : 'border-[#F4F3EE]/15'
      }`}>
        <div
          ref={tickerRef}
          className={`flex items-center gap-12 whitespace-nowrap font-display text-sm sm:text-base md:text-lg font-bold tracking-[0.2em] uppercase ${
            theme === 'light' ? 'text-slate-900' : 'text-[#F4F3EE]/85'
          }`}
        >
          <span>11 KV AUTONOMOUS DISPATCH</span>
          <span className={theme === 'light' ? 'text-emerald-700' : 'text-[#E8FF3B]'}>40 FEEDERS · 5 GRID STATIONS</span>
          <span>HOURLY LOAD FORECASTING</span>
          <span>6-HOUR TRIP RISK SCORING</span>
          <span>MINIMUM-COST SHEDDING ENGINE</span>
          <span>LAHORE DISTRIBUTION COMPANY</span>
        </div>
      </div>
    </section>
  )
}
