import type { Round } from '../api/report'
import './RoundList.css'

type RoundListProps = {
  rounds: readonly Round[]
  selectedRoundId: number | null
  onSelect: (idRound: number) => void
}

export function RoundList({ rounds, selectedRoundId, onSelect }: RoundListProps) {
  return (
    <ul className="round-list">
      {rounds.map((round) => (
        <li key={round.id_round}>
          <button
            aria-pressed={round.id_round === selectedRoundId}
            onClick={() => onSelect(round.id_round)}
          >
            {round.id_round}
          </button>
        </li>
      ))}
    </ul>
  )
}
