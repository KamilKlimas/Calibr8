import type { Report, Round } from '../api/report'
import { teamSlot, teamsOfRound, winnerOf } from '../teams'
import './RoundList.css'

type RoundListProps = {
  teams: Report['teams']
  rounds: readonly Round[]
  selectedRoundId: number | null
  onSelect: (idRound: number) => void
}

export function RoundList({ teams, rounds, selectedRoundId, onSelect }: RoundListProps) {
  return (
    <ul className="round-list">
      {rounds.map((round, index) => {
        const winner = winnerOf(teamsOfRound(teams, round), round)
        const sidesSwitched =
          index > 0 && round.attacking_team_id !== rounds[index - 1].attacking_team_id
        return (
          <li
            key={round.id_round}
            data-team={teamSlot(teams, winner)}
            data-sides-switched={sidesSwitched || undefined}
          >
            <button
              aria-label={`Round ${round.id_round}, ${winner.name} won`}
              aria-pressed={round.id_round === selectedRoundId}
              onClick={() => onSelect(round.id_round)}
            >
              {round.id_round}
            </button>
          </li>
        )
      })}
    </ul>
  )
}
