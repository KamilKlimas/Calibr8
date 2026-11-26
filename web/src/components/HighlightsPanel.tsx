import { useState } from 'react'
import type { ReportEvent, Round, Team } from '../api/report'
import { formatPoints } from '../format'
import { valueFor, type RoundTeams } from '../teams'
import './HighlightsPanel.css'

type Order = 'impact' | 'time'

type HighlightsPanelProps = {
  round: Round
  teams: RoundTeams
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

export function HighlightsPanel({ round, teams, perspective, threshold }: HighlightsPanelProps) {
  const [order, setOrder] = useState<Order>('impact')

  const byImpact = highlightedEvents(round)
  const visible = order === 'impact' ? byImpact : byImpact.toSorted((a, b) => a.t_ms - b.t_ms)

  return (
    <section className="highlights">
      <h3>Highlights</h3>
      <p>Events whose Δp reached the highlight threshold of {formatPoints(threshold)}.</p>
      <div className="toggle-group">
        <button aria-pressed={order === 'impact'} onClick={() => setOrder('impact')}>
          By impact
        </button>
        <button aria-pressed={order === 'time'} onClick={() => setOrder('time')}>
          By time
        </button>
      </div>
      {visible.length === 0 ? (
        <p>No event in this round reached the threshold.</p>
      ) : (
        <ol>
          {visible.map((event) => (
            <li key={event.event_id}>
              {Math.round(event.t_ms / 1000)} s · {event.event_type}
              {event.actor_side ? ` · ${teams[event.actor_side].name}` : ''} · Δp for{' '}
              {perspective.name} {formatPoints(valueFor(event.delta_p_by_team, perspective))}
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}
