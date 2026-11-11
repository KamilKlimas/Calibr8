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

export type TeamSlot = 'a' | 'b'

export function teamSlot(teams: Report['teams'], team: Team): TeamSlot {
  return team.team_id === teams[0].team_id ? 'a' : 'b'
}

export function winnerOf(roundTeams: RoundTeams, round: Round): Team {
  return round.attackers_won ? roundTeams.ATTACKERS : roundTeams.DEFENDERS
}

export function valueFor(frame: TeamFrame, team: Team): number {
  const value = frame[team.team_id]
  if (value === undefined) {
    throw new Error(`The report gives no value for team ${team.team_id}.`)
  }
  return value
}
