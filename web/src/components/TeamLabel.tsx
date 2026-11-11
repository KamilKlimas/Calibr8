import type { Report, Team } from '../api/report'
import { teamSlot } from '../teams'
import './TeamLabel.css'

type TeamLabelProps = {
  teams: Report['teams']
  team: Team
}

export function TeamLabel({ teams, team }: TeamLabelProps) {
  return (
    <span className="team-label" data-team={teamSlot(teams, team)}>
      {team.name}
    </span>
  )
}
