import type { GameName } from '../api/report'
import pickGame from '../assets/guide/01-pick-game.png'
import bringMatch from '../assets/guide/02-bring-match.png'
import readCurve from '../assets/guide/03-read-curve.png'
import findSwings from '../assets/guide/04-find-swings.png'
import checkModel from '../assets/guide/05-check-model.png'
import comeBack from '../assets/guide/06-come-back.png'
import { GAME_LABELS, GAME_LOGOS, GAMES } from '../games'
import './HomeGuide.css'

type HomeGuideProps = {
  onStart: (game: GameName) => void
}

type Shot = { src: string; alt: string; width: number; height: number }

type Step = { title: string; body: string; shot: Shot }

const STEPS: readonly Step[] = [
  {
    title: 'Pick a game',
    body: 'Choose CS2 or Valorant in the top bar. Each game opens with a showcase match, so you can look around before bringing your own.',
    shot: {
      src: pickGame,
      alt: 'The top bar with the Calibr8 logo and the Guide, CS2 and Valorant buttons',
      width: 860,
      height: 82,
    },
  },
  {
    title: 'Bring a match',
    body: 'For CS2, upload a .dem demo. For Valorant, paste a match id, or search by Riot ID (name#tag, EU accounts) and pick one of the recent matches. The server parses the match and scores every moment of every round; this takes a short while.',
    shot: {
      src: bringMatch,
      alt: 'The CS2 upload form with a chosen demo file and the Analyze button',
      width: 860,
      height: 89,
    },
  },
  {
    title: 'Read the curve',
    body: 'Pick a round. The line is the chance that the chosen team wins it, moment by moment. Above 50% they are favored. Switch the team to see the same round from the other side.',
    shot: {
      src: readCurve,
      alt: 'A win-probability curve for one team across a round, with a dashed line at 50%',
      width: 764,
      height: 375,
    },
  },
  {
    title: 'Find the swings',
    body: 'Kills, plants and defuses sit on the curve as markers. Δp is how far each one moved the chance. Events past the highlight threshold land in Highlights. Δp is association, not cause.',
    shot: {
      src: findSwings,
      alt: 'The curve with a kill tooltip showing its Δp, next to the Highlights list',
      width: 1120,
      height: 395,
    },
  },
  {
    title: 'Check the model',
    body: 'The note under each round tells which model fold scored the match and how far its probabilities typically were from reality on matches it never saw.',
    shot: {
      src: checkModel,
      alt: 'The open note about the model fold, its calibration and what Δp means',
      width: 553,
      height: 249,
    },
  },
  {
    title: 'Come back later',
    body: 'Analyzed matches are saved in this browser. Reopen them from the side panel or from Already analyzed.',
    shot: {
      src: comeBack,
      alt: 'The side panel listing a saved CS2 match',
      width: 280,
      height: 165,
    },
  },
]

const GAME_INPUTS: Record<GameName, string> = {
  cs2: 'Upload a .dem demo',
  valorant: 'Paste a match id or search by Riot ID',
}

const REACHED_RATIO = 0.75

function scrollToMarker(marker: HTMLElement) {
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  marker.scrollIntoView({ block: 'center', behavior: reducedMotion ? 'auto' : 'smooth' })
}

function mountTimeline(timeline: HTMLDivElement | null) {
  if (!timeline) return
  const markers = [...timeline.querySelectorAll<HTMLElement>('.home-step-marker')]
  const first = markers.at(0)
  const last = markers.at(-1)
  if (!first || !last) return

  function centerOf(marker: HTMLElement) {
    const step = marker.parentElement
    return (step?.offsetTop ?? 0) + marker.offsetTop + marker.offsetHeight / 2
  }

  function measure() {
    timeline!.style.setProperty('--rail-top', `${centerOf(first!)}px`)
    timeline!.style.setProperty('--rail-length', `${centerOf(last!) - centerOf(first!)}px`)
  }

  const resizes = new ResizeObserver(measure)
  resizes.observe(timeline)
  const crossings = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const step = entry.target.parentElement
        if (step) step.dataset.reached = String(entry.intersectionRatio < REACHED_RATIO)
      }
    },
    { rootMargin: '-50% 0px 10000% 0px', threshold: REACHED_RATIO },
  )
  for (const marker of markers) crossings.observe(marker)

  return () => {
    resizes.disconnect()
    crossings.disconnect()
  }
}

export function HomeGuide({ onStart }: HomeGuideProps) {
  return (
    <main className="home">
      <section className="home-hero">
        <p className="home-kicker">Win probability for tactical shooters</p>
        <h2 className="home-title">Who is winning the round, moment by moment</h2>
        <p className="home-lead">
          Calibr8 reads a CS2 or Valorant match and draws, for every round, a calibrated chance
          that each team wins it. Calibrated means: when it says 70%, teams in that state won
          about 7 rounds in 10. It sees only players alive, equipment value, the objective and the
          clock.
        </p>
        <span className="home-scroll" aria-hidden="true">
          Scroll for the guide
        </span>
      </section>
      <div className="home-timeline" ref={mountTimeline}>
        <div className="home-rail" aria-hidden="true">
          <span className="home-rail-fill" />
          <span className="home-rail-dot" />
        </div>
        <ol className="home-steps">
          {STEPS.map((step, index) => (
            <li key={step.title} className="home-step">
              <button
                type="button"
                className="home-step-marker"
                aria-label={`Go to step ${index + 1}: ${step.title}`}
                onClick={(event) => scrollToMarker(event.currentTarget)}
              >
                {index + 1}
              </button>
              <div className="home-step-text">
                <span className="home-step-number" aria-hidden="true">
                  {String(index + 1).padStart(2, '0')}
                </span>
                <h3>{step.title}</h3>
                <p>{step.body}</p>
              </div>
              <figure className="home-shot">
                <img
                  src={step.shot.src}
                  alt={step.shot.alt}
                  width={step.shot.width}
                  height={step.shot.height}
                  loading="lazy"
                  decoding="async"
                />
              </figure>
            </li>
          ))}
        </ol>
      </div>
      <section className="home-start" aria-labelledby="home-start-heading">
        <p className="home-kicker">Ready</p>
        <h2 id="home-start-heading">Pick your game</h2>
        <div className="home-games">
          {GAMES.map((game) => (
            <button
              key={game}
              type="button"
              className="home-game"
              data-card={game}
              onClick={() => onStart(game)}
            >
              <img className="home-game-logo" src={GAME_LOGOS[game]} alt="" />
              <span className="home-game-body">
                <span className="home-game-name">{GAME_LABELS[game]}</span>
                <span className="home-game-input">{GAME_INPUTS[game]}</span>
              </span>
              <svg className="home-game-go" viewBox="0 0 24 24" aria-hidden="true">
                <path
                  d="M5 12h13m-5-6 6 6-6 6"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.5"
                  strokeLinecap="square"
                />
              </svg>
            </button>
          ))}
        </div>
      </section>
    </main>
  )
}
