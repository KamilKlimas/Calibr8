import type { FailureKind } from '../api/report'
import { useJob, useJobReport } from '../api/useJob'
import { AlertMessage, StatusMessage } from './Notice'
import { ReportView } from './ReportView'

const WAITING: Record<'pending' | 'running', string> = {
  pending: 'Queued: another analysis is running on the server…',
  running: 'Analyzing the game…',
}

const FAILURE_HINTS: Record<FailureKind, string> = {
  input_rejected: 'Try another demo or match id.',
  upstream_unavailable: 'Try again in a few minutes.',
  internal: 'Start the analysis again from the form above.',
}

type JobViewProps = {
  jobId: string
}

export function JobView({ jobId }: JobViewProps) {
  const job = useJob(jobId)
  const report = useJobReport(jobId, job.data?.status === 'done')

  if (job.isPending) {
    return <StatusMessage>Checking the analysis…</StatusMessage>
  }
  if (job.isError) {
    return <AlertMessage title="Analysis unavailable">{job.error.message}</AlertMessage>
  }
  if (job.data.status === 'failed') {
    return (
      <AlertMessage title="Analysis failed">
        {job.data.reason} {FAILURE_HINTS[job.data.kind]}
      </AlertMessage>
    )
  }
  if (job.data.status !== 'done') {
    return <StatusMessage>{WAITING[job.data.status]}</StatusMessage>
  }
  if (report.isPending) {
    return <StatusMessage>Loading the report…</StatusMessage>
  }
  if (report.isError) {
    return <AlertMessage title="Report unavailable">{report.error.message}</AlertMessage>
  }
  return <ReportView report={report.data} />
}
