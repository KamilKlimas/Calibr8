import type { Report, Round, Side, Team, TeamFrame } from './api/report'

export type RoundTeams = Readonly<Record<Side, Team>>

export function teamsOfRound(teams: Report['teams'], round: Round): RoundTeams {
  const attackers = teams.find((team) => team.team_id === round.attacking_team_id)
  const defenders = teams.find((team) => team.team_id !== round.attacking_team_id)
  if (attackers === undefined || defenders === undefined) {
    throw new Error(
      `Round ${round.id_round} attacking team ${round.attacking_team_id} is not one of the two teams.`,
    )
  }
  return { ATTACKERS: attackers, DEFENDERS: defenders }
}

export function valueFor(frame: TeamFrame, team: Team): number {
  const value = frame[team.team_id]
  if (value === undefined) {
    throw new Error(`The report gives no value for team ${team.team_id}.`)
  }
  return value
}
