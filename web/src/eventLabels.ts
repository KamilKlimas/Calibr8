import type { EventType } from './api/report'

export const EVENT_LABELS: Readonly<Record<EventType, string>> = {
  KILL: 'Kill',
  DEATH_NO_ACTOR: 'Death',
  PLANT: 'Plant',
  DEFUSE: 'Defuse',
  EXPLODE: 'Explosion',
}
