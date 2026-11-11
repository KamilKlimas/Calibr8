import type { GameName, Report } from './report'

export class ReportRequestFailed extends Error {
  readonly status: number

  constructor(status: number) {
    super(`The report did not load (HTTP ${status}). Reload the page to try again.`)
    this.name = 'ReportRequestFailed'
    this.status = status
  }
}

export async function fetchReport(game: GameName, gameId: number): Promise<Report> {
  const response = await fetch(`/api/games/${game}/${gameId}/report`)
  if (!response.ok) {
    throw new ReportRequestFailed(response.status)
  }
  const report: Report = await response.json()
  return report
}
