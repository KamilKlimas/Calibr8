import { useQuery, useQueryClient } from '@tanstack/react-query'
import { fetchJob, fetchJobReport, JobRequestFailed } from './fetchJob'
import { useHistoryStore } from './historyStoreContext'
import { HISTORY_LIST_KEY } from './useHistoryList'
import { saveToHistory } from './saveReport'
import { requestPersistenceOnce } from './storagePersistence'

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
  const store = useHistoryStore()
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: ['job-report', jobId],
    queryFn: async () => {
      const report = await fetchJobReport(jobId)
      const saveError = await saveToHistory(store, report)
      void queryClient.invalidateQueries({ queryKey: HISTORY_LIST_KEY })
      if (saveError === null) {
        void requestPersistenceOnce(queryClient)
      }
      return { report, saveError }
    },
    enabled: done,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  })
}
