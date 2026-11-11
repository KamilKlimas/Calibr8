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
import type { CurvePoint, ReportEvent, Round, Team } from '../api/report'
import { formatPoints } from '../format'
import { valueFor, type RoundTeams } from '../teams'
import './WinProbChart.css'

type WinProbChartProps = {
  round: Round
  teams: RoundTeams
  perspective: Team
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

function pointOf(round: Round, event: ReportEvent) {
  const point = round.curve.find((candidate) => candidate.r_step_idx === event.r_step_idx)
  if (point === undefined) {
    throw new Error(`Event ${event.event_id} points to a step outside round ${round.id_round}.`)
  }
  return point
}

export function WinProbChart({ round, teams, perspective }: WinProbChartProps) {
  const role = perspective.team_id === round.attacking_team_id ? 'attacking' : 'defending'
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
              value: `P(${perspective.name} wins)`,
              angle: -90,
              position: 'insideLeft',
              style: { textAnchor: 'middle' },
            }}
          />
          <Legend />
          <ReferenceLine y={0.5} strokeDasharray="4 4" />
          <Line<CurvePoint, number>
            dataKey={(point: CurvePoint) => valueFor(point.p_by_team, perspective)}
            name={`${perspective.name}, ${role} this round`}
            type="stepAfter"
            dot={false}
            activeDot={false}
            isAnimationActive={false}
          />
          {round.events.map((event) => (
            <ReferenceDot
              key={event.event_id}
              x={event.t_ms}
              y={valueFor(pointOf(round, event).p_by_team, perspective)}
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
              {perspective.name} {formatPoints(valueFor(event.delta_p_by_team, perspective))}
            </p>
          ))}
        </div>
      )}
    </div>
  )
}
