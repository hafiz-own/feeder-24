import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'
import { PylonLogo } from './PylonLogo'

interface PreloaderProps {
  onComplete: () => void
}

export function Preloader({ onComplete }: PreloaderProps) {
  const rootRef = useRef<HTMLDivElement>(null)
  const accentLayerRef = useRef<HTMLDivElement>(null)
  const contentRef = useRef<HTMLDivElement>(null)
  const [progress, setProgress] = useState(0)

  useEffect(() => {
    const counter = { val: 0 }

    const tl = gsap.timeline({
      onComplete: () => {
        onComplete()
      },
    })

    // Smoothly animate progress 1 -> 100
    tl.to(counter, {
      val: 100,
      duration: 1.6,
      ease: 'power2.inOut',
      onUpdate: () => {
        setProgress(Math.max(1, Math.round(counter.val)))
      },
    })
      // Fade out inner preloader content
      .to(contentRef.current, {
        scale: 0.95,
        opacity: 0,
        duration: 0.35,
        ease: 'power3.in',
      })
      // Dual-layer clip-path curtain wipe upward
      .to(
        rootRef.current,
        {
          clipPath: 'polygon(0% 0%, 100% 0%, 100% 0%, 0% 0%)',
          duration: 0.65,
          ease: 'power4.inOut',
        },
        '-=0.1',
      )
      .to(
        accentLayerRef.current,
        {
          clipPath: 'polygon(0% 0%, 100% 0%, 100% 0%, 0% 0%)',
          duration: 0.6,
          ease: 'power4.inOut',
        },
        '-=0.48',
      )
      .set([rootRef.current, accentLayerRef.current], { display: 'none' })

    return () => {
      tl.kill()
    }
  }, [onComplete])

  return (
    <>
      <div
        ref={accentLayerRef}
        style={{ clipPath: 'polygon(0% 0%, 100% 0%, 100% 100%, 0% 100%)' }}
        className="fixed inset-0 z-[94] bg-[#E8FF3B] pointer-events-none"
      />
      <div
        ref={rootRef}
        style={{ clipPath: 'polygon(0% 0%, 100% 0%, 100% 100%, 0% 100%)' }}
        className="fixed inset-0 z-[95] bg-[#07080A] flex items-center justify-center select-none pointer-events-none"
      >
        <div
          ref={contentRef}
          className="flex flex-col sm:flex-row items-center justify-center gap-6 sm:gap-10"
        >
          {/* Logo in center */}
          <PylonLogo className="w-16 h-16 sm:w-20 sm:h-20 text-white" />

          {/* 1% to 100% counter in center */}
          <div className="font-display text-6xl sm:text-8xl font-extrabold tracking-tighter text-[#F4F3EE] flex items-baseline">
            <span>{progress}</span>
            <span className="text-[#E8FF3B] ml-1">%</span>
          </div>
        </div>
      </div>
    </>
  )
}
