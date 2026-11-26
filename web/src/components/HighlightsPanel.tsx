import { useState } from 'react'
import type { EventType, Report, ReportEvent, Round, Team } from '../api/report'
import { formatPoints } from '../format'
import { valueFor, type RoundTeams } from '../teams'
import { EventIcon } from './EventIcon'
import { TeamLabel } from './TeamLabel'
import './HighlightsPanel.css'

type Order = 'impact' | 'time'

const EVENT_LABELS: Readonly<Record<EventType, string>> = {
  KILL: 'Kill',
  DEATH_NO_ACTOR: 'Death',
  PLANT: 'Plant',
  DEFUSE: 'Defuse',
  EXPLODE: 'Explosion',
}

type HighlightsPanelProps = {
  round: Round
  teams: RoundTeams
  reportTeams: Report['teams']
  perspective: Team
  threshold: number
}

function highlightedEvents(round: Round): ReportEvent[] {
  return round.highlights.map((eventId) => {
    const event = round.events.find((candidate) => candidate.event_id === eventId)
    if (event === undefined) {
      throw new Error(`Highlight ${eventId} is not an event of round ${round.id_round}.`)
    }
    return event
  })
}

export function HighlightsPanel({
  round,
  teams,
  reportTeams,
  perspective,
  threshold,
}: HighlightsPanelProps) {
  const [order, setOrder] = useState<Order>('impact')

  const byImpact = highlightedEvents(round)
  const visible = order === 'impact' ? byImpact : byImpact.toSorted((a, b) => a.t_ms - b.t_ms)

  return (
    <section className="highlights">
      <h3>Highlights</h3>
      <p className="highlights-intro">
        Events whose Δp reached the highlight threshold of {formatPoints(threshold)}.
      </p>
      <div className="toggle-group">
        <button aria-pressed={order === 'impact'} onClick={() => setOrder('impact')}>
          By impact
        </button>
        <button aria-pressed={order === 'time'} onClick={() => setOrder('time')}>
          By time
        </button>
      </div>
      {visible.length === 0 ? (
        <p className="highlights-empty">No event in this round reached the threshold.</p>
      ) : (
        <ol className="highlight-list">
          {visible.map((event) => {
            const delta = valueFor(event.delta_p_by_team, perspective)
            return (
              <li key={event.event_id} className="highlight">
                <span
                  className="highlight-icon"
                  role="img"
                  aria-label={EVENT_LABELS[event.event_type]}
                >
                  <EventIcon type={event.event_type} />
                </span>
                <span className="highlight-body">
                  <span className="highlight-title">
                    {EVENT_LABELS[event.event_type]}
                    <span className="highlight-time">{Math.round(event.t_ms / 1000)} s</span>
                  </span>
                  {event.actor_side && (
                    <TeamLabel teams={reportTeams} team={teams[event.actor_side]} />
                  )}
                </span>
                <span className="highlight-delta" data-sign={delta >= 0 ? 'up' : 'down'}>
                  {formatPoints(delta)}
                  <span className="highlight-delta-for">for {perspective.name}</span>
                </span>
              </li>
            )
          })}
        </ol>
      )}
    </section>
  )
}
