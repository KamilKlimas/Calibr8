import type { AnimationEvent } from 'react'
import logo from '../assets/logo/calibr8-orange.svg'
import './Intro.css'

const EXIT_ANIMATION = 'intro-exit'

export function Intro({ onDone }: { onDone: () => void }) {
  function handleAnimationEnd(event: AnimationEvent<HTMLDivElement>) {
    if (event.target === event.currentTarget && event.animationName === EXIT_ANIMATION) {
      onDone()
    }
  }

  return (
    <div className="intro" aria-hidden="true" onAnimationEnd={handleAnimationEnd}>
      <div className="intro-panel">
        <div className="intro-brand">
          <img className="intro-logo" src={logo} alt="" />
          <span className="intro-name">Calibr8</span>
        </div>
        <p className="intro-tagline">Every round has a turning point.</p>
      </div>
    </div>
  )
}
