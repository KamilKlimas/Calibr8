import { useQuery } from '@tanstack/react-query'
import { fetchJob, fetchJobReport, JobRequestFailed } from './fetchJob'

const POLL_INTERVAL_MS = 1500

export function useJob(jobId: string) {
  return useQuery({
    queryKey: ['job', jobId],
    queryFn: () => fetchJob(jobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status
      if (
        query.state.error instanceof JobRequestFailed ||
        status === 'done' ||
        status === 'failed'
      ) {
        return false
      }
      return POLL_INTERVAL_MS
    },
  })
}

export function useJobReport(jobId: string, done: boolean) {
  return useQuery({
    queryKey: ['job-report', jobId],
    queryFn: () => fetchJobReport(jobId),
    enabled: done,
  })
}
