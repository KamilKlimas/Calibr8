import { queryOptions } from '@tanstack/react-query'
import type { GameModel, GameName } from './report'

export class ModelRequestFailed extends Error {
  readonly status: number

  constructor(status: number) {
    super(`The server did not report its model (HTTP ${status}).`)
    this.name = 'ModelRequestFailed'
    this.status = status
  }
}

async function fetchGameModel(game: GameName): Promise<GameModel> {
  const response = await fetch(`/api/games/${game}/model`)
  if (!response.ok) {
    throw new ModelRequestFailed(response.status)
  }
  const model: GameModel = await response.json()
  return model
}

export function gameModelOptions(game: GameName) {
  return queryOptions({
    queryKey: ['game-model', game],
    queryFn: () => fetchGameModel(game),
    staleTime: 0,
  })
}
