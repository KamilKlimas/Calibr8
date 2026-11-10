import { QueryClient } from '@tanstack/react-query'
import { JobRequestFailed } from './fetchJob'
import { ReportRequestFailed } from './fetchReport'

const MAX_NETWORK_RETRIES = 1

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: Infinity,
      retry: (failureCount, error) =>
        !(error instanceof ReportRequestFailed || error instanceof JobRequestFailed) &&
        failureCount < MAX_NETWORK_RETRIES,
    },
  },
})
