import type { Team } from '../api/report'

type TeamSwitchProps = {
  teams: readonly [Team, Team]
  perspective: Team
  onChange: (team: Team) => void
}

export function TeamSwitch({ teams, perspective, onChange }: TeamSwitchProps) {
  return (
    <div className="toggle-group team-switch">
      Perspective:{' '}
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
