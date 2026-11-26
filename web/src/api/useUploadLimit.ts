import { useQuery } from '@tanstack/react-query'
import type { UploadLimit } from './report'

async function fetchUploadLimit(): Promise<UploadLimit> {
  const response = await fetch('/api/upload-limit')
  if (!response.ok) {
    throw new Error(`The upload limit request failed with HTTP ${response.status}.`)
  }
  const limit: UploadLimit = await response.json()
  return limit
}

export function useUploadLimit() {
  return useQuery({
    queryKey: ['upload-limit'],
    queryFn: fetchUploadLimit,
    staleTime: Infinity,
    gcTime: Infinity,
  })
}
