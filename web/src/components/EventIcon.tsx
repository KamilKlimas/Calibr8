import type { ReactNode } from 'react'
import type { EventType } from '../api/report'

const GLYPHS: Readonly<Record<EventType, ReactNode>> = {
  KILL: (
    <>
      <circle cx="8" cy="8" r="5" />
      <path d="M8 1v3.5M8 11.5V15M1 8h3.5M11.5 8H15" />
      <circle cx="8" cy="8" r="1" fill="currentColor" stroke="none" />
    </>
  ),
  DEATH_NO_ACTOR: (
    <>
      <path d="M8 2C4.7 2 2.5 4.3 2.5 7.2c0 1.8.9 3.2 2 4V14h7v-2.8c1.1-.8 2-2.2 2-4C13.5 4.3 11.3 2 8 2Z" />
      <circle cx="5.8" cy="7.5" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="10.2" cy="7.5" r="1.2" fill="currentColor" stroke="none" />
      <path d="M6.5 12v2M9.5 12v2" strokeWidth="1" />
    </>
  ),
  PLANT: (
    <>
      <rect x="2.5" y="5.5" width="11" height="8" rx="1" />
      <rect x="4.5" y="7.5" width="4" height="2.5" strokeWidth="1" />
      <circle cx="11" cy="8.75" r="0.9" fill="currentColor" stroke="none" />
      <path d="M11 5.5V3a1 1 0 0 1 1-1h1.5" />
    </>
  ),
  DEFUSE: (
    <>
      <circle cx="4.5" cy="12" r="2" />
      <circle cx="11.5" cy="12" r="2" />
      <path d="M5.8 10.5 11.5 2M10.2 10.5 4.5 2" />
    </>
  ),
  EXPLODE: (
    <>
      <path d="M15 8 10.96 9.22 12.95 12.95 9.22 10.96 8 15 6.78 10.96 3.05 12.95 5.04 9.22 1 8 5.04 6.78 3.05 3.05 6.78 5.04 8 1 9.22 5.04 12.95 3.05 10.96 6.78Z" />
      <circle cx="8" cy="8" r="1.25" fill="currentColor" stroke="none" />
    </>
  ),
}

export function EventIcon({ type }: { type: EventType }) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {GLYPHS[type]}
    </svg>
  )
}
