import { useJob, useJobReport } from '../api/useJob'
import { ReportView } from './ReportView'

const WAITING: Record<'pending' | 'running', string> = {
  pending: 'Waiting for a free worker…',
  running: 'Analyzing the game…',
}

type JobViewProps = {
  jobId: string
}

export function JobView({ jobId }: JobViewProps) {
  const job = useJob(jobId)
  const report = useJobReport(jobId, job.data?.status === 'done')

  if (job.isPending) {
    return <p role="status">Checking the job…</p>
  }
  if (job.isError) {
    return <p role="alert">{job.error.message}</p>
  }
  if (job.data.status === 'failed') {
    return <p role="alert">The job failed: {job.data.reason}</p>
  }
  if (job.data.status !== 'done') {
    return <p role="status">{WAITING[job.data.status]}</p>
  }
  if (report.isPending) {
    return <p role="status">Loading the report…</p>
  }
  if (report.isError) {
    return <p role="alert">{report.error.message}</p>
  }
  return <ReportView report={report.data} />
}
