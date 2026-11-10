import { ReportRequestFailed } from './fetchReport'
import type { Job, Report } from './report'

export class JobRequestFailed extends Error {
  readonly status: number

  constructor(status: number) {
    super(
      status === 404
        ? 'This job no longer exists. It may have expired or the server restarted; upload the demo again.'
        : `The job status request failed with HTTP ${status}.`,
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
