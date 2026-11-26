import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useRef, useState } from 'react'
import { useHistoryStore } from '../api/historyStoreContext'
import type { FailureKind, Report } from '../api/report'
import { requestPersistenceOnce } from '../api/storagePersistence'
import { HISTORY_LIST_KEY } from '../api/useHistoryList'
import { useJob, useJobReport } from '../api/useJob'
import { AlertMessage, StatusMessage } from './Notice'
import { ReportView } from './ReportView'
import './JobView.css'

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
  const [savedOnRetry, setSavedOnRetry] = useState(false)
  const savedStatus = useRef<HTMLParagraphElement>(null)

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
  return (
    <>
      <p
        role="status"
        tabIndex={-1}
        ref={savedStatus}
        className={savedOnRetry ? 'save-status notice notice-status' : 'save-status'}
      >
        {savedOnRetry ? 'Saved to history' : ''}
      </p>
      {!savedOnRetry && report.data.saveError ? (
        <SaveFailure
          jobId={jobId}
          report={report.data.report}
          error={report.data.saveError}
          onSaved={() => {
            setSavedOnRetry(true)
            savedStatus.current?.focus()
          }}
        />
      ) : null}
      <ReportView report={report.data.report} />
    </>
  )
}

type SaveFailureProps = {
  jobId: string
  report: Report
  error: string
  onSaved: () => void
}

function SaveFailure({ jobId, report, error, onSaved }: SaveFailureProps) {
  const store = useHistoryStore()
  const queryClient = useQueryClient()
  const retry = useMutation({
    mutationFn: () => store.save(report, new Date()),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: HISTORY_LIST_KEY })
      void requestPersistenceOnce(queryClient)
      queryClient.setQueryData(
        ['job-report', jobId],
        (data: { report: Report; saveError: string | null } | undefined) =>
          data && { ...data, saveError: null },
      )
      onSaved()
    },
  })

  return (
    <>
      <AlertMessage title="Report not saved">
        This report could not be saved to this browser&apos;s history:{' '}
        {retry.isError ? retry.error.message : error}
      </AlertMessage>
      <button type="button" disabled={retry.isPending} onClick={() => retry.mutate()}>
        {retry.isPending ? 'Saving…' : 'Retry save'}
      </button>
    </>
  )
}
