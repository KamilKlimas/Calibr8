import type { GameName } from '../api/report'
import { GAME_LABELS, GAMES } from '../games'

type GameSwitchProps = {
  game: GameName
  onChange: (game: GameName) => void
}

export function GameSwitch({ game, onChange }: GameSwitchProps) {
  return (
    <div className="toggle-group game-switch">
      {GAMES.map((option) => (
        <button key={option} aria-pressed={option === game} onClick={() => onChange(option)}>
          {GAME_LABELS[option]}
        </button>
      ))}
    </div>
  )
}
