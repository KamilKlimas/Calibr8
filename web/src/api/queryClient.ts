import { QueryClient } from '@tanstack/react-query'
import { JobRequestFailed } from './fetchJob'
import { ReportRequestFailed } from './fetchReport'
import { RecentMatchesRefused } from './fetchRecentMatches'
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
          error instanceof ModelRequestFailed ||
          error instanceof RecentMatchesRefused
        ) &&
        failureCount < MAX_NETWORK_RETRIES,
    },
  },
})
