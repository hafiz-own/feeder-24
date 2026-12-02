import { useEffect, useRef } from 'react'
import gsap from 'gsap'

interface PowerGridBackdropProps {
  theme?: 'dark' | 'light'
}

export function PowerGridBackdrop({ theme = 'dark' }: PowerGridBackdropProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const isLight = theme === 'light'

  useEffect(() => {
    const ctx = gsap.context(() => {
      // Subtle electricity pulse traveling along overhead transmission wires
      gsap.to('.wire-pulse', {
        strokeDashoffset: -180,
        duration: 3.4,
        repeat: -1,
        ease: 'none',
        stagger: 0.4,
      })

      // Gentle atmospheric sway on distant horizon glow
      gsap.to('.dusk-glow', {
        opacity: 0.72,
        duration: 4,
        repeat: -1,
        yoyo: true,
        ease: 'sine.inOut',
      })
    }, containerRef)

    return () => ctx.revert()
  }, [])

  return (
    <div ref={containerRef} className="pointer-events-none absolute inset-0 z-0 overflow-hidden select-none">
      {/* Sky Gradient */}
      <div
        className="absolute inset-0 transition-opacity duration-500"
        style={{
          background: isLight
            ? 'linear-gradient(180deg, #dbeafe 0%, #ede9fe 40%, #fed7aa 75%, #fdba74 88%, #f6f8fb 100%)'
            : 'linear-gradient(180deg, #090E1A 0%, #162235 38%, #343746 65%, #7C6552 84%, #1A1615 95%, #07080A 100%)',
        }}
      />

      {/* Horizon Glow */}
      <div
        className="dusk-glow absolute inset-x-0 bottom-[6%] h-56 opacity-50 blur-3xl"
        style={{
          background: isLight
            ? 'radial-gradient(ellipse at 55% 80%, rgba(249, 115, 22, 0.35), transparent 70%)'
            : 'radial-gradient(ellipse at 55% 80%, rgba(232, 184, 109, 0.45), transparent 70%)',
        }}
      />

      {/* Vector Lattice Towers, 11 kV Poles & Animated Power Lines */}
      <svg
        viewBox="0 0 1440 760"
        preserveAspectRatio="xMidYMax slice"
        className={`absolute inset-0 w-full h-full ${isLight ? 'opacity-85' : 'opacity-90'}`}
      >
        <defs>
          <filter id="wireGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="2.5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Overhead Sweeping Power Lines (Background Layer) */}
        <g stroke={isLight ? '#1e293b' : '#080A0E'} strokeWidth="1.2" fill="none" opacity={isLight ? '0.65' : '0.78'}>
          <path d="M -40 180 Q 320 310 690 135 T 1480 40" />
          <path d="M -40 230 Q 320 360 690 195 T 1480 95" />
          <path d="M -40 285 Q 340 420 700 250 T 1480 155" />
          <path d="M -40 460 Q 250 530 510 470 T 1140 390 T 1480 350" />
          <path d="M -40 500 Q 250 565 510 505 T 1140 425 T 1480 390" />
        </g>

        {/* Animated Electric Current Pulses on Main Lines */}
        <g fill="none" strokeLinecap="round" filter="url(#wireGlow)" opacity={isLight ? '0.85' : '0.65'}>
          <path
            d="M -40 180 Q 320 310 690 135 T 1480 40"
            stroke={isLight ? '#ea580c' : '#E8FF3B'}
            strokeWidth="1.8"
            strokeDasharray="14 166"
            className="wire-pulse"
          />
          <path
            d="M -40 230 Q 320 360 690 195 T 1480 95"
            stroke={isLight ? '#0284c7' : '#00F0FF'}
            strokeWidth="1.6"
            strokeDasharray="12 168"
            className="wire-pulse"
          />
          <path
            d="M -40 460 Q 250 530 510 470 T 1140 390 T 1480 350"
            stroke={isLight ? '#16a34a' : '#E8FF3B'}
            strokeWidth="1.6"
            strokeDasharray="10 170"
            className="wire-pulse"
          />
        </g>

        {/* Distant Lattice Transmission Tower 1 (Left) */}
        <g transform="translate(210, 430) scale(0.75)" stroke={isLight ? '#0f172a' : '#090B0F'} strokeWidth="2.2" fill="none">
          <path d="M 40 0 L 12 360 M 40 0 L 68 360" />
          <path d="M 10 60 L 70 60 M 2 110 L 78 110 M 0 165 L 80 165" strokeWidth="2.8" />
          <path d="M 28 80 L 52 110 M 52 80 L 28 110 M 24 135 L 56 165 M 56 135 L 24 165 M 20 190 L 60 240 M 60 190 L 20 240 M 16 240 L 64 310 M 64 240 L 16 310" />
        </g>

        {/* Distant Lattice Transmission Tower 2 (Mid-Left) */}
        <g transform="translate(460, 390) scale(0.88)" stroke={isLight ? '#0f172a' : '#090B0F'} strokeWidth="2.4" fill="none">
          <path d="M 45 0 L 10 390 M 45 0 L 80 390" />
          <path d="M 8 68 L 82 68 M 0 124 L 90 124 M -4 184 L 94 184" strokeWidth="3" />
          <path d="M 30 85 L 60 124 M 60 85 L 30 124 M 24 148 L 66 184 M 66 148 L 24 184 M 20 205 L 70 265 M 70 205 L 20 265 M 14 265 L 76 340 M 76 265 L 14 340" />
        </g>

        {/* Distant Lattice Transmission Tower 3 (Center-Right) */}
        <g transform="translate(760, 375) scale(0.92)" stroke={isLight ? '#0f172a' : '#090B0F'} strokeWidth="2.4" fill="none">
          <path d="M 45 0 L 10 400 M 45 0 L 80 400" />
          <path d="M 8 68 L 82 68 M 0 124 L 90 124 M -4 184 L 94 184" strokeWidth="3" />
          <path d="M 30 85 L 60 124 M 60 85 L 30 124 M 24 148 L 66 184 M 66 148 L 24 184 M 20 205 L 70 265 M 70 205 L 20 265" />
        </g>

        {/* Distant Lattice Transmission Tower 4 (Right) */}
        <g transform="translate(1080, 345) scale(1.0)" stroke={isLight ? '#0f172a' : '#090B0F'} strokeWidth="2.6" fill="none">
          <path d="M 50 0 L 12 430 M 50 0 L 88 430" />
          <path d="M 6 70 L 94 70 M -4 130 L 104 130 M -8 196 L 108 196" strokeWidth="3.2" />
          <path d="M 32 90 L 68 130 M 68 90 L 32 130 M 26 155 L 74 196 M 74 155 L 26 196 M 20 220 L 80 285 M 80 220 L 20 285 M 16 285 L 84 370 M 84 285 L 16 370" />
        </g>

        {/* Left 11 kV Distribution Pole */}
        <g transform="translate(95, 535)" fill={isLight ? '#0f172a' : '#07090C'}>
          <rect x="28" y="0" width="8" height="230" />
          <rect x="0" y="14" width="64" height="5" rx="1" />
          <circle cx="6" cy="11" r="3" />
          <circle cx="32" cy="11" r="3" />
          <circle cx="58" cy="11" r="3" />
        </g>

        {/* Foreground Tall 11 kV Distribution Pole (Center-Hero) */}
        <g transform="translate(650, 75)" fill={isLight ? '#0f172a' : '#07090C'}>
          <polygon points="34,40 46,40 54,700 26,700" />
          <g transform="rotate(20, 40, 62)">
            <rect x="-42" y="54" width="164" height="10" rx="2" />
            <rect x="-32" y="42" width="7" height="14" rx="2" />
            <rect x="36" y="42" width="7" height="14" rx="2" />
            <rect x="104" y="42" width="7" height="14" rx="2" />
          </g>
          <g transform="rotate(16, 40, 175)">
            <rect x="-34" y="168" width="148" height="9" rx="2" />
            <rect x="-24" y="157" width="6" height="13" rx="2" />
            <rect x="37" y="157" width="6" height="13" rx="2" />
            <rect x="96" y="157" width="6" height="13" rx="2" />
          </g>
        </g>

        {/* Ground Silhouette */}
        <path
          d="M 0 715 Q 180 695 360 712 T 720 706 T 1080 698 T 1440 708 L 1440 760 L 0 760 Z"
          fill={isLight ? '#cbd5e1' : '#07080A'}
        />
      </svg>

      {/* Subtle bottom fade into control room */}
      <div
        className={`absolute inset-x-0 bottom-0 h-32 ${
          isLight
            ? 'bg-gradient-to-t from-[#f6f8fb] to-transparent'
            : 'bg-gradient-to-t from-[#07080A] to-transparent'
        }`}
      />
    </div>
  )
}
