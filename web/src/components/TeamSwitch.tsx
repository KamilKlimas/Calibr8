import { useId } from 'react'
import type { Team } from '../api/report'
import './TeamSwitch.css'

type TeamSwitchProps = {
  teams: readonly [Team, Team]
  perspective: Team
  onChange: (team: Team) => void
}

export function TeamSwitch({ teams, perspective, onChange }: TeamSwitchProps) {
  const labelId = useId()
  return (
    <div className="toggle-group team-switch" role="group" aria-labelledby={labelId}>
      <span className="field-label" id={labelId}>
        Chances shown for
      </span>
      {teams.map((team) => (
        <button
          key={team.team_id}
          aria-pressed={team.team_id === perspective.team_id}
          onClick={() => onChange(team)}
        >
          {team.name}
        </button>
      ))}
    </div>
  )
}
