import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { HistoryImportAbortedError, importHistory } from '../history'
import { useHistoryStore } from './historyStoreContext'
import { requestPersistenceOnce, STORAGE_STATUS_KEY } from './storagePersistence'

export const HISTORY_LIST_KEY = ['history', 'list'] as const

export function useHistoryList() {
  const store = useHistoryStore()
  return useQuery({
    queryKey: HISTORY_LIST_KEY,
    queryFn: () => store.list(),
    staleTime: 0,
    retry: false,
  })
}

export function useRemoveHistoryEntry() {
  const store = useHistoryStore()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => store.remove(id),
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: HISTORY_LIST_KEY })
      void queryClient.invalidateQueries({ queryKey: STORAGE_STATUS_KEY })
    },
  })
}

export function useOpenHistoryEntry() {
  const store = useHistoryStore()
  return useMutation({ mutationFn: (id: string) => store.get(id) })
}

export function useExportHistory() {
  const store = useHistoryStore()
  return useMutation({
    mutationFn: async () =>
      new Blob([JSON.stringify(await store.exportAll())], {
        type: 'application/json',
      }),
  })
}

export function useImportHistory() {
  const store = useHistoryStore()
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (file: File) => importHistory(store, await file.text()),
    onSettled: (summary, error) => {
      void queryClient.invalidateQueries({ queryKey: HISTORY_LIST_KEY })
      void queryClient.invalidateQueries({ queryKey: STORAGE_STATUS_KEY })
      const imported = summary?.ok
        ? summary.imported
        : error instanceof HistoryImportAbortedError
          ? error.progress.imported
          : 0
      if (imported > 0) void requestPersistenceOnce(queryClient)
    },
  })
}
