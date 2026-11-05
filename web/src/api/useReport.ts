import { useQuery } from '@tanstack/react-query'
import { SHOWCASE_GAME_ID } from '../games'
import { fetchReport } from './fetchReport'
import type { GameName } from './report'

export function useReport(game: GameName) {
  const gameId = SHOWCASE_GAME_ID[game]
  return useQuery({
    queryKey: ['report', game, gameId],
    queryFn: () => fetchReport(game, gameId),
  })
}
