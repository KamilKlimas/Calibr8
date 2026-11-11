import { useRef, useState } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  XAxis,
  YAxis,
  type DotProps,
} from 'recharts'
import type { CurvePoint, ReportEvent, Round, Team } from '../api/report'
import { formatPoints } from '../format'
import { valueFor, type RoundTeams, type TeamSlot } from '../teams'
import './WinProbChart.css'

type WinProbChartProps = {
  round: Round
  teams: RoundTeams
  perspective: Team
  perspectiveSlot: TeamSlot
  exactSteps: boolean
  onExactStepsChange: (exactSteps: boolean) => void
}

type HoveredStep = {
  r_step_idx: number
  x: number
  y: number
  align: 'start' | 'end'
}

const PROBABILITY_TICKS = [0, 0.25, 0.5, 0.75, 1]
const AXIS_TICK = { fill: 'var(--muted)', fontSize: 'var(--text-sm)' }

const HIGHLIGHT_HALF = 8
const EVENT_HALF = 5

function diamondPath(cx: number, cy: number, half: number) {
  return `M${cx} ${cy - half}l${half} ${half}l${-half} ${half}l${-half} ${-half}z`
}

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

export function WinProbChart({
  round,
  teams,
  perspective,
  perspectiveSlot,
  exactSteps,
  onExactStepsChange,
}: WinProbChartProps) {
  const role = perspective.team_id === round.attacking_team_id ? 'attacking' : 'defending'
  const [hovered, setHovered] = useState<HoveredStep | null>(null)
  const plot = useRef<HTMLDivElement>(null)

  const hoveredEvents =
    hovered === null ? [] : round.events.filter((event) => event.r_step_idx === hovered.r_step_idx)

  return (
    <div className="win-prob-chart" data-team={perspectiveSlot}>
      <div className="chart-head">
        <p className="chart-title">
          <span className="team-label">{perspective.name}</span>
          <span className="chart-role">chance to win the round, {role}</span>
        </p>
        <button
          type="button"
          role="switch"
          aria-checked={exactSteps}
          className="steps-switch"
          onClick={() => onExactStepsChange(!exactSteps)}
        >
          Exact steps
        </button>
      </div>
      <div className="chart-plot" ref={plot}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart<CurvePoint>
            data={round.curve}
            accessibilityLayer={false}
            margin={{ top: 8, right: 12, bottom: 0, left: 0 }}
          >
            <CartesianGrid vertical={false} stroke="var(--rule)" />
            <XAxis<CurvePoint, number>
              dataKey="t_ms"
              type="number"
              domain={[0, 'dataMax']}
              tickFormatter={formatSeconds}
              stroke="var(--border)"
              tickLine={false}
              tick={AXIS_TICK}
            />
            <YAxis
              domain={[0, 1]}
              ticks={PROBABILITY_TICKS}
              tickFormatter={formatPercent}
              axisLine={false}
              tickLine={false}
              tick={AXIS_TICK}
              width={40}
            />
            <ReferenceLine y={0.5} stroke="var(--muted)" strokeDasharray="4 4" />
            <Line<CurvePoint, number>
              dataKey={(point: CurvePoint) => valueFor(point.p_by_team, perspective)}
              type={exactSteps ? 'stepAfter' : 'monotoneX'}
              stroke="var(--team)"
              strokeWidth={2.5}
              strokeLinejoin="round"
              dot={false}
              activeDot={false}
              isAnimationActive={false}
            />
            {round.events
              .filter((event) => round.highlights.includes(event.event_id))
              .map((event) => (
                <ReferenceLine
                  key={event.event_id}
                  segment={[
                    { x: event.t_ms, y: 0 },
                    { x: event.t_ms, y: valueFor(pointOf(round, event).p_by_team, perspective) },
                  ]}
                  stroke="var(--team)"
                  strokeOpacity={0.5}
                  strokeDasharray="2 3"
                />
              ))}
            {round.events.map((event) => {
              const highlighted = round.highlights.includes(event.event_id)
              return (
                <ReferenceDot
                  key={event.event_id}
                  x={event.t_ms}
                  y={valueFor(pointOf(round, event).p_by_team, perspective)}
                  shape={({ cx = 0, cy = 0 }: DotProps) => (
                    <path
                      d={diamondPath(cx, cy, highlighted ? HIGHLIGHT_HALF : EVENT_HALF)}
                      fill="var(--team)"
                      stroke="var(--surface)"
                      strokeWidth={2}
                      onMouseEnter={() => {
                        const width = plot.current?.clientWidth
                        if (width !== undefined) {
                          setHovered({
                            r_step_idx: event.r_step_idx,
                            x: cx,
                            y: cy,
                            align: cx > width / 2 ? 'end' : 'start',
                          })
                        }
                      }}
                      onMouseLeave={() => setHovered(null)}
                    />
                  )}
                />
              )
            })}
          </LineChart>
        </ResponsiveContainer>
        {hovered !== null && (
          <div
            className="event-tooltip"
            data-align={hovered.align}
            style={{ left: hovered.x, top: hovered.y }}
          >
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
    </div>
  )
}
