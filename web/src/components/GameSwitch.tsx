import { flushSync } from 'react-dom'
import type { GameName } from '../api/report'
import { GAME_LABELS, GAMES } from '../games'
import './GameSwitch.css'

type GameSwitchProps = {
  game: GameName
  onChange: (game: GameName) => void
}

function wipeTo(direction: 'left' | 'right', update: () => void) {
  if (
    !('startViewTransition' in document) ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  ) {
    update()
    return
  }
  const root = document.documentElement
  root.dataset.gameWipe = direction
  const transition = document.startViewTransition(() => {
    flushSync(update)
  })
  void transition.finished.finally(() => {
    delete root.dataset.gameWipe
  })
}

export function GameSwitch({ game, onChange }: GameSwitchProps) {
  function select(option: GameName) {
    if (option === game) {
      onChange(option)
      return
    }
    const direction = GAMES.indexOf(option) > GAMES.indexOf(game) ? 'right' : 'left'
    wipeTo(direction, () => onChange(option))
  }

  return (
    <div className="toggle-group game-switch">
      {GAMES.map((option) => (
        <button key={option} aria-pressed={option === game} onClick={() => select(option)}>
          {GAME_LABELS[option]}
        </button>
      ))}
    </div>
  )
}
