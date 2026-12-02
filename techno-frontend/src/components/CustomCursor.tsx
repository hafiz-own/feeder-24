import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'

export function CustomCursor() {
  const ringRef = useRef<HTMLDivElement>(null)
  const dotRef = useRef<HTMLDivElement>(null)
  const [label, setLabel] = useState<string>('')
  const [enabled, setEnabled] = useState(false)

  useEffect(() => {
    // Only enable on fine pointer devices
    if (window.matchMedia('(pointer: coarse)').matches) return
    setEnabled(true)

    const ring = ringRef.current
    const dot = dotRef.current
    if (!ring || !dot) return

    const xRing = gsap.quickTo(ring, 'x', { duration: 0.35, ease: 'power3.out' })
    const yRing = gsap.quickTo(ring, 'y', { duration: 0.35, ease: 'power3.out' })
    const xDot = gsap.quickTo(dot, 'x', { duration: 0.1, ease: 'power3.out' })
    const yDot = gsap.quickTo(dot, 'y', { duration: 0.1, ease: 'power3.out' })

    const onMove = (e: MouseEvent) => {
      xRing(e.clientX)
      yRing(e.clientY)
      xDot(e.clientX)
      yDot(e.clientY)

      const target = (e.target as HTMLElement | null)?.closest('[data-cursor]') as HTMLElement | null
      if (target) {
        const mode = target.getAttribute('data-cursor') || ''
        setLabel(mode)
        gsap.to(ring, {
          scale: mode ? 2.1 : 1.4,
          borderColor: '#E8FF3B',
          duration: 0.25,
          ease: 'power2.out',
        })
      } else {
        setLabel('')
        gsap.to(ring, {
          scale: 1,
          borderColor: 'rgba(244, 243, 238, 0.35)',
          duration: 0.25,
          ease: 'power2.out',
        })
      }
    }

    window.addEventListener('mousemove', onMove, { passive: true })
    return () => window.removeEventListener('mousemove', onMove)
  }, [])

  if (!enabled) return null

  return (
    <>
      <div
        ref={ringRef}
        className="pointer-events-none fixed top-0 left-0 z-[100] -translate-x-1/2 -translate-y-1/2 flex items-center justify-center w-9 h-9 rounded-full border border-[#F4F3EE]/35 mix-blend-difference"
      >
        {label && (
          <span className="font-mono-tech text-[7px] uppercase tracking-widest text-[#E8FF3B] font-semibold">
            {label}
          </span>
        )}
      </div>
      <div
        ref={dotRef}
        className="pointer-events-none fixed top-0 left-0 z-[100] -translate-x-1/2 -translate-y-1/2 w-1.5 h-1.5 rounded-full bg-[#E8FF3B]"
      />
    </>
  )
}
