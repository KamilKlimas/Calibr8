import { ReportRequestFailed } from './fetchReport'
import type { Job, Report } from './report'

export class JobRequestFailed extends Error {
  readonly status: number

  constructor(status: number) {
    super(
      status === 404
        ? 'This analysis is no longer on the server: it expired or the server restarted. Start it again from the form above.'
        : `The server did not report on this analysis (HTTP ${status}). Start it again from the form above.`,
    )
    this.name = 'JobRequestFailed'
    this.status = status
  }
}

export async function fetchJob(jobId: string): Promise<Job> {
  const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`)
  if (!response.ok) {
    throw new JobRequestFailed(response.status)
  }
  const job: Job = await response.json()
  return job
}

export async function fetchJobReport(jobId: string): Promise<Report> {
  const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/report`)
  if (!response.ok) {
    throw new ReportRequestFailed(response.status)
  }
  const report: Report = await response.json()
  return report
}
