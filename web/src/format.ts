export function formatPoints(p: number) {
  const points = (p * 100).toFixed(1)
  return p > 0 ? `+${points} pp` : `${points} pp`
}

export function formatGapPoints(p: number) {
  return `${(p * 100).toFixed(1)} pp`
}

const BYTE_UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB']

export function formatBytes(bytes: number) {
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < BYTE_UNITS.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${unit === 0 ? value : value.toFixed(1)} ${BYTE_UNITS[unit]}`
}

const DATE_TIME_FORMAT = new Intl.DateTimeFormat('en', { dateStyle: 'medium', timeStyle: 'short' })

export function formatDateTime(iso: string) {
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? 'unknown date' : DATE_TIME_FORMAT.format(date)
}
