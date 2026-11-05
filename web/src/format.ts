export function formatPoints(p: number) {
  const points = (p * 100).toFixed(1)
  return p > 0 ? `+${points} pp` : `${points} pp`
}

export function formatGapPoints(p: number) {
  return `${(p * 100).toFixed(1)} pp`
}
