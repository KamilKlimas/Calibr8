import { QueryClient } from '@tanstack/react-query'
import { ReportRequestFailed } from './fetchReport'

const MAX_NETWORK_RETRIES = 1

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: Infinity,
      retry: (failureCount, error) =>
        !(error instanceof ReportRequestFailed) && failureCount < MAX_NETWORK_RETRIES,
    },
  },
})
