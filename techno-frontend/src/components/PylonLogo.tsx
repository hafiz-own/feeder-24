interface PylonLogoProps {
  className?: string
}

export function PylonLogo({ className = 'w-8 h-8 text-[#F4F3EE]' }: PylonLogoProps) {
  return (
    <svg viewBox="0 0 64 64" className={className} fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M32 6L28 12H36L32 6Z" stroke="currentColor" strokeWidth="2.8" strokeLinejoin="round" />
      <path d="M28 12L20 56M36 12L44 56" stroke="currentColor" strokeWidth="2.8" strokeLinecap="round" />
      <path
        d="M15 21V17L26 13H38L49 17V21M15 17H49"
        stroke="currentColor"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M12 30V25L25 21H39L52 25V30M12 25H52"
        stroke="currentColor"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M15 39V34L24 30H40L49 34V39M15 34H49"
        stroke="currentColor"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M24 34L40 42M40 34L24 42M22.5 42L41.5 50M41.5 42L22.5 50M21 50L43 56M43 50L21 56M20 56H44"
        stroke="currentColor"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
    </svg>
  )
}
