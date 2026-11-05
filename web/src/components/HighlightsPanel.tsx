import { useState } from 'react'
import type { ReportEvent, Round } from '../api/report'

type Order = 'impact' | 'time'

type HighlightsPanelProps = {
  round: Round
  threshold: number
}

function formatPoints(p: number) {
  const points = (p * 100).toFixed(1)
  return p > 0 ? `+${points} pp` : `${points} pp`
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

export function HighlightsPanel({ round, threshold }: HighlightsPanelProps) {
  const [order, setOrder] = useState<Order>('impact')

  const byImpact = highlightedEvents(round)
  const visible = order === 'impact' ? byImpact : byImpact.toSorted((a, b) => a.t_ms - b.t_ms)

  return (
    <section className="highlights">
      <h3>Highlights</h3>
      <p>Events whose Δp reached the highlight threshold of {formatPoints(threshold)}.</p>
      <div>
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
              {event.actor_side ? ` · ${event.actor_side}` : ''} · Δp {formatPoints(event.delta_p)}
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}
