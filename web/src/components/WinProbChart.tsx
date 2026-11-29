import { useId, useRef, useState } from 'react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  XAxis,
  YAxis,
  useXAxisScale,
  useYAxisScale,
  type DotProps,
} from 'recharts'
import type { CurvePoint, Report, ReportEvent, Round, Team } from '../api/report'
import { valueFor, type TeamSlot } from '../teams'
import { EventTooltip } from './EventTooltip'
import './WinProbChart.css'

type WinProbChartProps = {
  round: Round
  reportTeams: Report['teams']
  players: Report['players']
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

const HIGHLIGHT_RADIUS = 7
const EVENT_RADIUS = 5

function formatSeconds(ms: number) {
  return `${Math.round(ms / 1000)} s`
}

function formatPercent(p: number) {
  return `${Math.round(p * 100)}%`
}

function formatExactSeconds(ms: number) {
  return `${(ms / 1000).toFixed(1)} s`
}

function formatExactPercent(p: number) {
  return `${(p * 100).toFixed(1)}%`
}

const Y_AXIS_WIDTH = 48
const BADGE_WIDTH = 46
const BADGE_HEIGHT = 20

type AxisBadgeProps = {
  x: number
  y: number
  text: string
}

function AxisBadge({ x, y, text }: AxisBadgeProps) {
  return (
    <g className="axis-badge">
      <rect x={x} y={y} width={BADGE_WIDTH} height={BADGE_HEIGHT} rx={3} />
      <text
        x={x + BADGE_WIDTH / 2}
        y={y + BADGE_HEIGHT / 2}
        textAnchor="middle"
        dominantBaseline="central"
      >
        {text}
      </text>
    </g>
  )
}

const BAR_SPACING = 16
const BAR_WIDTH = 8

type StepBarsProps = {
  curve: readonly CurvePoint[]
  perspective: Team
  id: string
}

function StepBars({ curve, perspective, id }: StepBarsProps) {
  const x = useXAxisScale()
  const y = useYAxisScale()
  if (x === undefined || y === undefined) {
    return null
  }
  const base = y(0) ?? 0
  const endMs = curve.at(-1)?.t_ms ?? 0
  const width = (x(endMs) ?? 0) - (x(0) ?? 0)
  const count = Math.floor(width / BAR_SPACING)
  const samples = Array.from({ length: count }, (_, slot) => {
    const t_ms = ((slot + 0.5) / count) * endMs
    const step = curve.findLast((point) => point.t_ms <= t_ms) ?? curve[0]
    return { t_ms, p: valueFor(step.p_by_team, perspective) }
  })
  return (
    <g className="step-bars">
      <defs>
        <linearGradient id={`${id}-bar`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="var(--team)" stopOpacity={0} />
          <stop offset="35%" stopColor="var(--team)" stopOpacity={0.05} />
          <stop offset="100%" stopColor="var(--team)" stopOpacity={0.6} />
        </linearGradient>
      </defs>
      {samples.map((sample) => {
        const top = y(sample.p) ?? base
        return (
          <rect
            key={sample.t_ms}
            x={(x(sample.t_ms) ?? 0) - BAR_WIDTH / 2}
            y={top}
            width={BAR_WIDTH}
            height={Math.max(base - top, 0)}
            fill={`url(#${id}-bar)`}
          />
        )
      })}
    </g>
  )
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
  reportTeams,
  players,
  perspective,
  perspectiveSlot,
  exactSteps,
  onExactStepsChange,
}: WinProbChartProps) {
  const role = perspective.team_id === round.attacking_team_id ? 'attacking' : 'defending'
  const [hovered, setHovered] = useState<HoveredStep | null>(null)
  const plot = useRef<HTMLDivElement>(null)
  const fillId = useId()
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const selected = round.events.find((event) => event.event_id === selectedId)
  const selectedP =
    selected === undefined ? undefined : valueFor(pointOf(round, selected).p_by_team, perspective)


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
          <AreaChart<CurvePoint>
            data={round.curve}
            accessibilityLayer={false}
            margin={{ top: 8, right: 12, bottom: 0, left: 0 }}
          >
            <defs>
              <linearGradient id={fillId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--team)" stopOpacity={0.35} />
                <stop offset="100%" stopColor="var(--team)" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid vertical={false} stroke="var(--rule)" />
            <XAxis<CurvePoint, number>
              dataKey="t_ms"
              type="number"
              domain={[0, 'dataMax']}              tickFormatter={formatSeconds}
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
              width={Y_AXIS_WIDTH}
            />
            {exactSteps && (
              <StepBars
                curve={round.curve}
                perspective={perspective}                id={fillId}
              />
            )}
            <ReferenceLine y={0.5} stroke="var(--muted)" strokeDasharray="4 4" />
            <Area<CurvePoint, number>
              dataKey={(point: CurvePoint) => valueFor(point.p_by_team, perspective)}
              type={exactSteps ? 'stepAfter' : 'monotoneX'}
              fill={exactSteps ? 'none' : `url(#${fillId})`}
              stroke="var(--team)"
              strokeWidth={exactSteps ? 2 : 2.5}
              strokeLinejoin="round"
              dot={false}
              activeDot={false}
              isAnimationActive={false}
            />
            {selected !== undefined && selectedP !== undefined && (
              <ReferenceLine
                segment={[
                  { x: selected.t_ms, y: 0 },
                  { x: selected.t_ms, y: selectedP },
                ]}
                stroke="var(--team)"
                strokeOpacity={0.6}
                strokeDasharray="2 3"
              />
            )}
            {selected !== undefined && selectedP !== undefined && (
              <ReferenceLine
                segment={[
                  { x: 0, y: selectedP },
                  { x: selected.t_ms, y: selectedP },
                ]}
                stroke="var(--team)"
                strokeOpacity={0.6}
                strokeDasharray="2 3"
              />
            )}
            {round.events.map((event) => {
              const highlighted = round.highlights.includes(event.event_id)
              const radius = highlighted ? HIGHLIGHT_RADIUS : EVENT_RADIUS
              const toggle = () =>
                setSelectedId(event.event_id === selectedId ? null : event.event_id)
              return (
                <ReferenceDot
                  key={event.event_id}
                  x={event.t_ms}
                  y={valueFor(pointOf(round, event).p_by_team, perspective)}
                  shape={({ cx = 0, cy = 0 }: DotProps) => (
                    <g
                      className="event-point"
                      role="button"
                      tabIndex={0}
                      aria-label={event.event_type}
                      aria-pressed={event.event_id === selectedId}
                      onClick={toggle}
                      onKeyDown={(keyEvent) => {
                        if (keyEvent.key === 'Enter' || keyEvent.key === ' ') {
                          keyEvent.preventDefault()
                          toggle()
                        }
                      }}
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
                    >
                      <circle
                        cx={cx}
                        cy={cy}
                        r={radius}
                        fill="var(--surface)"
                        stroke="var(--team)"
                        strokeWidth={2}
                      />
                      <circle cx={cx} cy={cy} r={radius * 0.45} fill="var(--team)" />
                    </g>
                  )}
                />
              )
            })}
            {selected !== undefined && selectedP !== undefined && (
              <ReferenceDot
                x={0}
                y={selectedP}
                shape={({ cx = 0, cy = 0 }: DotProps) => (
                  <AxisBadge
                    x={cx - BADGE_WIDTH - 1}
                    y={cy - BADGE_HEIGHT / 2}
                    text={formatExactPercent(selectedP)}
                  />
                )}
              />
            )}
            {selected !== undefined && (
              <ReferenceDot
                x={selected.t_ms}
                y={0}
                shape={({ cx = 0, cy = 0 }: DotProps) => (
                  <AxisBadge
                    x={cx - BADGE_WIDTH / 2}
                    y={cy + 4}
                    text={formatExactSeconds(selected.t_ms)}
                  />
                )}
              />
            )}
          </AreaChart>
        </ResponsiveContainer>
        {hovered !== null && (
          <EventTooltip
            events={hoveredEvents}
            reportTeams={reportTeams}
            players={players}
            perspective={perspective}
            x={hovered.x}
            y={hovered.y}
            align={hovered.align}
          />
        )}
      </div>
    </div>
  )
}
