import type { GameName } from './api/report'
import logoOrange from './assets/logo/calibre-orange.svg'
import logoRed from './assets/logo/calibre-red.svg'

export const GAME_LABELS: Record<GameName, string> = {
  cs2: 'CS2',
  valorant: 'Valorant',
}

export const GAMES: readonly GameName[] = ['cs2', 'valorant']

export const GAME_LOGOS: Record<GameName, string> = {
  cs2: logoOrange,
  valorant: logoRed,
}

export const SHOWCASE_GAME_ID: Record<GameName, number> = {
  cs2: 12,
  valorant: 1,
}
