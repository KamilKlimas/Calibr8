import { useState } from 'react'
import {
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from 'recharts'
import type { CurvePoint, ReportEvent, Round } from '../api/report'
import { formatPoints } from '../format'
import type { RoundTeams } from '../teams'

type WinProbChartProps = {
  round: Round
  teams: RoundTeams
}

type HoveredStep = {
  r_step_idx: number
  x: number
  y: number
}

const PROBABILITY_TICKS = [0, 0.25, 0.5, 0.75, 1]

function formatSeconds(ms: number) {
  return `${Math.round(ms / 1000)} s`
}

function formatPercent(p: number) {
  return `${Math.round(p * 100)}%`
}

function probabilityAt(round: Round, event: ReportEvent) {
  const point = round.curve.find((candidate) => candidate.r_step_idx === event.r_step_idx)
  if (point === undefined) {
    throw new Error(`Event ${event.event_id} points to a step outside round ${round.id_round}.`)
  }
  return point.p
}

export function WinProbChart({ round, teams }: WinProbChartProps) {
  const [hovered, setHovered] = useState<HoveredStep | null>(null)

  const hoveredEvents =
    hovered === null ? [] : round.events.filter((event) => event.r_step_idx === hovered.r_step_idx)

  return (
    <div className="win-prob-chart">
      <ResponsiveContainer width="100%" height={300}>
        <LineChart<CurvePoint> data={round.curve} accessibilityLayer={false}>
          <XAxis<CurvePoint, number>
            dataKey="t_ms"
            type="number"
            domain={[0, 'dataMax']}
            tickFormatter={formatSeconds}
          />
          <YAxis
            domain={[0, 1]}
            ticks={PROBABILITY_TICKS}
            tickFormatter={formatPercent}
            label={{
              value: `P(${teams.ATTACKERS.name} wins)`,
              angle: -90,
              position: 'insideLeft',
              style: { textAnchor: 'middle' },
            }}
          />
          <Legend />
          <ReferenceLine y={0.5} strokeDasharray="4 4" />
          <Line<CurvePoint, number>
            dataKey="p"
            name={`${teams.ATTACKERS.name} attacking vs ${teams.DEFENDERS.name} defending`}
            type="stepAfter"
            dot={false}
            isAnimationActive={false}
          />
          {round.events.map((event) => (
            <ReferenceDot
              key={event.event_id}
              x={event.t_ms}
              y={probabilityAt(round, event)}
              r={round.highlights.includes(event.event_id) ? 6 : 4}
              className={
                round.highlights.includes(event.event_id) ? 'event-dot highlighted' : 'event-dot'
              }
              onMouseEnter={(dot) => {
                if (dot.cx !== undefined && dot.cy !== undefined) {
                  setHovered({ r_step_idx: event.r_step_idx, x: dot.cx, y: dot.cy })
                }
              }}
              onMouseLeave={() => setHovered(null)}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
      {hovered !== null && (
        <div className="event-tooltip" style={{ left: hovered.x, top: hovered.y }}>
          {hoveredEvents.map((event) => (
            <p key={event.event_id}>
              {event.event_type}
              {event.actor_side ? ` · ${teams[event.actor_side].name}` : ''} · Δp for{' '}
              {teams.ATTACKERS.name} {formatPoints(event.delta_p)}
            </p>
          ))}
        </div>
      )}
    </div>
  )
}
