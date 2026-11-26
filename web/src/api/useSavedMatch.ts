import { useQueryClient } from '@tanstack/react-query'
import { historyId } from '../history'
import { useHistoryStore } from './historyStoreContext'
import { normalizeMatchId } from './matchId'
import type { Report } from './report'
import { gameModelOptions } from './gameModel'

export function useFindSavedValorantMatch() {
  const store = useHistoryStore()
  const queryClient = useQueryClient()

  return async function findSavedValorantMatch(typedId: string): Promise<Report | null> {
    const matchId = normalizeMatchId(typedId)
    if (matchId === null) {
      return null
    }
    const model = await queryClient.fetchQuery(gameModelOptions('valorant'))
    const id = historyId({ kind: 'valorant_match', match_id: matchId }, model.artifact_id)
    const stored = await store.get(id)
    return stored?.status === 'renderable' ? stored.report : null
  }
}
