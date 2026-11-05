import type { GameName } from './api/report'

export const GAME_LABELS: Record<GameName, string> = {
  cs2: 'CS2',
  valorant: 'Valorant',
}

export const GAMES: readonly GameName[] = ['cs2', 'valorant']

export const SHOWCASE_GAME_ID: Record<GameName, number> = {
  cs2: 12,
  valorant: 1,
}
