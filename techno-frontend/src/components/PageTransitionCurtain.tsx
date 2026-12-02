import { useEffect, useRef } from 'react'
import gsap from 'gsap'

interface PageTransitionCurtainProps {
  active: boolean
  label?: string
}

export function PageTransitionCurtain({ active, label = 'DISPATCHING TELEMETRY' }: PageTransitionCurtainProps) {
  const layer1Ref = useRef<HTMLDivElement>(null)
  const layer2Ref = useRef<HTMLDivElement>(null)
  const textRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const l1 = layer1Ref.current
    const l2 = layer2Ref.current
    const txt = textRef.current
    if (!l1 || !l2 || !txt) return

    if (active) {
      const tl = gsap.timeline()
      tl.set([l1, l2], { display: 'flex' })
        .fromTo(
          l1,
          { clipPath: 'polygon(0% 100%, 100% 100%, 100% 100%, 0% 100%)' },
          { clipPath: 'polygon(0% 0%, 100% 0%, 100% 100%, 0% 100%)', duration: 0.45, ease: 'power4.inOut' },
        )
        .fromTo(
          l2,
          { clipPath: 'polygon(0% 100%, 100% 100%, 100% 100%, 0% 100%)' },
          { clipPath: 'polygon(0% 0%, 100% 0%, 100% 100%, 0% 100%)', duration: 0.45, ease: 'power4.inOut' },
          '-=0.32',
        )
        .fromTo(txt, { opacity: 0, y: 18 }, { opacity: 1, y: 0, duration: 0.25, ease: 'power3.out' }, '-=0.15')
    } else {
      const tl = gsap.timeline()
      tl.to(txt, { opacity: 0, y: -12, duration: 0.2, ease: 'power2.in' })
        .to(
          l2,
          { clipPath: 'polygon(0% 0%, 100% 0%, 100% 0%, 0% 0%)', duration: 0.45, ease: 'power4.inOut' },
          '-=0.05',
        )
        .to(
          l1,
          { clipPath: 'polygon(0% 0%, 100% 0%, 100% 0%, 0% 0%)', duration: 0.45, ease: 'power4.inOut' },
          '-=0.32',
        )
        .set([l1, l2], { display: 'none' })
    }
  }, [active])

  return (
    <>
      <div
        ref={layer1Ref}
        style={{ display: 'none' }}
        className="fixed inset-0 z-[80] bg-[#E8FF3B] pointer-events-none"
      />
      <div
        ref={layer2Ref}
        style={{ display: 'none' }}
        className="fixed inset-0 z-[81] bg-[#07080A] border-y border-[#E8FF3B]/30 items-center justify-center pointer-events-none"
      >
        <div ref={textRef} className="flex flex-col items-center gap-3">
          <div className="flex items-center gap-3">
            <span className="w-2.5 h-2.5 rounded-full bg-[#E8FF3B] animate-ping" />
            <span className="font-mono-tech text-xs tracking-[0.35em] text-[#E8FF3B] uppercase">{label}</span>
          </div>
          <div className="w-48 h-[1px] bg-[#F4F3EE]/15 overflow-hidden">
            <div className="h-full w-1/2 bg-[#00F0FF] animate-pulse" />
          </div>
        </div>
      </div>
    </>
  )
}
