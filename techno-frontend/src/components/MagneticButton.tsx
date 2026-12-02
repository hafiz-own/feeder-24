import { useRef, type ReactNode } from 'react'
import gsap from 'gsap'

interface MagneticButtonProps {
  children: ReactNode
  onClick?: () => void
  className?: string
  cursorLabel?: string
  disabled?: boolean
  type?: 'button' | 'submit'
}

export function MagneticButton({
  children,
  onClick,
  className = '',
  cursorLabel = 'ACT',
  disabled = false,
  type = 'button',
}: MagneticButtonProps) {
  const btnRef = useRef<HTMLButtonElement>(null)

  const handleMouseMove = (e: React.MouseEvent<HTMLButtonElement>) => {
    if (disabled || !btnRef.current) return
    const rect = btnRef.current.getBoundingClientRect()
    const x = e.clientX - rect.left - rect.width / 2
    const y = e.clientY - rect.top - rect.height / 2
    gsap.to(btnRef.current, {
      x: x * 0.28,
      y: y * 0.28,
      duration: 0.35,
      ease: 'power3.out',
    })
  }

  const handleMouseLeave = () => {
    if (!btnRef.current) return
    gsap.to(btnRef.current, {
      x: 0,
      y: 0,
      duration: 0.65,
      ease: 'elastic.out(1, 0.35)',
    })
  }

  return (
    <button
      ref={btnRef}
      type={type}
      disabled={disabled}
      onClick={onClick}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      data-cursor={cursorLabel}
      className={className}
    >
      {children}
    </button>
  )
}
