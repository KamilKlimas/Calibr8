import { Line, LineChart, ReferenceLine, ResponsiveContainer, XAxis, YAxis } from 'recharts'
import type { CurvePoint } from '../api/report'

type WinProbChartProps = {
  curve: readonly CurvePoint[]
}

const PROBABILITY_TICKS = [0, 0.25, 0.5, 0.75, 1]

function formatSeconds(ms: number) {
  return `${Math.round(ms / 1000)} s`
}

function formatPercent(p: number) {
  return `${Math.round(p * 100)}%`
}

export function WinProbChart({ curve }: WinProbChartProps) {
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart<CurvePoint> data={curve}>
        <XAxis<CurvePoint, number>
          dataKey="t_ms"
          type="number"
          domain={[0, 'dataMax']}
          tickFormatter={formatSeconds}
        />
        <YAxis domain={[0, 1]} ticks={PROBABILITY_TICKS} tickFormatter={formatPercent} />
        <ReferenceLine y={0.5} strokeDasharray="4 4" />
        <Line<CurvePoint, number>
          dataKey="p"
          type="stepAfter"
          dot={false}
          isAnimationActive={false}
        />
      </LineChart>
    </ResponsiveContainer>
  )
}
