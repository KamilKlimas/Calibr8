import type { Report, ReportEvent, Team } from '../api/report'
import { EVENT_LABELS } from '../eventLabels'
import { formatPoints } from '../format'
import { teamSlot, valueFor } from '../teams'
import { EventIcon } from './EventIcon'
import './EventTooltip.css'

type EventTooltipProps = {
  events: readonly ReportEvent[]
  reportTeams: Report['teams']
  players: Report['players']
  perspective: Team
  x: number
  y: number
  align: 'start' | 'end'
}

type PlayerNameProps = {
  playerId: string
  reportTeams: Report['teams']
  players: Report['players']
}

function PlayerName({ playerId, reportTeams, players }: PlayerNameProps) {
  const player = players[playerId]
  if (player === undefined) {
    throw new Error(`Player ${playerId} is not listed in the report.`)
  }
  const team = reportTeams.find((candidate) => candidate.team_id === player.team_id)
  if (team === undefined) {
    throw new Error(`Player ${playerId} belongs to team ${player.team_id}, not one of the two.`)
  }
  return (
    <span className="tooltip-player" data-team={teamSlot(reportTeams, team)}>
      {player.name}
    </span>
  )
}

export function EventTooltip({
  events,
  reportTeams,
  players,
  perspective,
  x,
  y,
  align,
}: EventTooltipProps) {
  return (
    <div className="event-tooltip" data-align={align} style={{ left: x, top: y }}>
      {events.map((event) => {
        const delta = valueFor(event.delta_p_by_team, perspective)
        return (
          <div key={event.event_id} className="tooltip-event">
            <p className="tooltip-head">
              <EventIcon type={event.event_type} />
              <span className="tooltip-type">{EVENT_LABELS[event.event_type]}</span>
              <span className="tooltip-time">{Math.round(event.t_ms / 1000)} s</span>
            </p>
            {(event.actor_id !== null || event.victim_id !== null) && (
              <p className="tooltip-feed">
                {event.actor_id !== null && (
                  <PlayerName playerId={event.actor_id} reportTeams={reportTeams} players={players} />
                )}
                {event.actor_id !== null && event.victim_id !== null && (
                  <svg className="tooltip-arrow" viewBox="0 0 16 8" role="img" aria-label="killed">
                    <path d="M1 4h12M10 1l3 3-3 3" />
                  </svg>
                )}
                {event.victim_id !== null && (
                  <PlayerName playerId={event.victim_id} reportTeams={reportTeams} players={players} />
                )}
              </p>
            )}
            <p className="tooltip-delta" data-sign={delta >= 0 ? 'up' : 'down'}>
              {formatPoints(delta)}
              <span className="tooltip-delta-for">for {perspective.name}</span>
            </p>
          </div>
        )
      })}
    </div>
  )
}
