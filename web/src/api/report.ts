export type GameName = 'cs2' | 'valorant'

export type Routing = 'out_of_fold' | 'fixed_fold'

export type EventType = 'PLANT' | 'DEFUSE' | 'EXPLODE' | 'KILL' | 'DEATH_NO_ACTOR'

export type Side = 'ATTACKERS' | 'DEFENDERS'

export type Calibration = {
  readonly brier: number
  readonly logloss: number
  readonly reliability: number
  readonly rms_gap: number
  readonly n_rows: number
}

export type ModelProvenance = {
  readonly fold: number
  readonly routing: Routing
  readonly temperature: number
  readonly calibration: Calibration
}

export type HighlightThreshold = {
  readonly value: number
  readonly quantile: number
}

export type TeamFrame = { readonly [teamId: string]: number }

export type Team = {
  readonly team_id: string
  readonly name: string
}

export type Player = {
  readonly name: string
  readonly team_id: string
}

export type CurvePoint = {
  readonly r_step_idx: number
  readonly t_ms: number
  readonly p: number
  readonly p_by_team: TeamFrame
}

export type ReportEvent = {
  readonly event_id: number
  readonly r_step_idx: number
  readonly t_ms: number
  readonly event_type: EventType
  readonly actor_id: string | null
  readonly victim_id: string | null
  readonly actor_side: Side | null
  readonly delta_p: number
  readonly wpa: number | null
  readonly delta_p_by_team: TeamFrame
}

export type Round = {
  readonly id_round: number
  readonly attacking_team_id: string
  readonly attackers_won: boolean
  readonly curve: readonly CurvePoint[]
  readonly events: readonly ReportEvent[]
  readonly highlights: readonly number[]
}

export type Report = {
  readonly schema_version: 1
  readonly game: GameName
  readonly model: ModelProvenance
  readonly highlight_threshold: HighlightThreshold
  readonly teams: readonly [Team, Team]
  readonly players: { readonly [playerId: string]: Player }
  readonly rounds: readonly Round[]
}
