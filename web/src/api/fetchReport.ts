import type { GameName, Report } from './report'

export class ReportRequestFailed extends Error {
  readonly status: number

  constructor(status: number) {
    super(`The report request failed with HTTP ${status}.`)
    this.name = 'ReportRequestFailed'
    this.status = status
  }
}

export async function fetchReport(
  game: GameName,
  gameId: number,
  signal: AbortSignal,
): Promise<Report> {
  const response = await fetch(`/api/games/${game}/${gameId}/report`, { signal })
  if (!response.ok) {
    throw new ReportRequestFailed(response.status)
  }
  const report: Report = await response.json()
  return report
}
