import type { QueryClient } from '@tanstack/react-query'

export const STORAGE_STATUS_KEY = ['storage', 'status'] as const

export type StorageStatus =
  | { supported: false }
  | {
      supported: true
      persisted: boolean
      usage: number | null
      quota: number | null
      persistError: string | null
      estimateError: string | null
    }

let requested = false
let persistError: string | null = null

function describe(error: unknown) {
  return error instanceof Error ? error.message : 'unknown error'
}

export async function requestPersistenceOnce(queryClient: QueryClient): Promise<void> {
  if (requested || !navigator.storage) {
    return
  }
  requested = true
  try {
    if (!(await navigator.storage.persisted())) {
      await navigator.storage.persist()
    }
    persistError = null
  } catch (error) {
    persistError = describe(error)
    requested = false
  }
  void queryClient.invalidateQueries({ queryKey: STORAGE_STATUS_KEY })
}

export async function readStorageStatus(): Promise<StorageStatus> {
  if (!navigator.storage) {
    return { supported: false }
  }
  const persisted = await navigator.storage.persisted()
  let usage: number | null = null
  let quota: number | null = null
  let estimateError: string | null = null
  try {
    const estimate = await navigator.storage.estimate()
    usage = estimate.usage ?? null
    quota = estimate.quota ?? null
  } catch (error) {
    estimateError = describe(error)
  }
  return { supported: true, persisted, usage, quota, persistError, estimateError }
}
