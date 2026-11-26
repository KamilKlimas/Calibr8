import { QueryClient } from '@tanstack/react-query'
import { JobRequestFailed } from './fetchJob'
import { ReportRequestFailed } from './fetchReport'
import { ModelRequestFailed } from './gameModel'

const MAX_NETWORK_RETRIES = 1

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: Infinity,
      retry: (failureCount, error) =>
        !(
          error instanceof ReportRequestFailed ||
          error instanceof JobRequestFailed ||
          error instanceof ModelRequestFailed
        ) &&
        failureCount < MAX_NETWORK_RETRIES,
    },
  },
})
