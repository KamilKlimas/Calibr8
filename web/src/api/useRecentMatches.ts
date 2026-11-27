import { skipToken, useQuery } from '@tanstack/react-query'
import { fetchRecentMatches } from './fetchRecentMatches'
import type { RiotId } from './riotId'

const STALE_MS = 60_000

export function useRecentMatches(riotId: RiotId | null) {
  return useQuery({
    queryKey: [
      'valorant-recent-matches',
      riotId?.name.toLowerCase(),
      riotId?.tag.toLowerCase(),
    ],
    queryFn: riotId === null ? skipToken : () => fetchRecentMatches(riotId),
    staleTime: STALE_MS,
  })
}
