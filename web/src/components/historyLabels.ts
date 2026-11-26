import type { HistoryMeta, HistorySource } from '../history'

const SHORT_SHA_LENGTH = 12

export function sourceLabel(source: HistorySource): string {
  switch (source.kind) {
    case 'cs2_demo':
      return `CS2 demo ${source.sha256.slice(0, SHORT_SHA_LENGTH)}`
    case 'valorant_match':
      return `Valorant match ${source.match_id}`
    case 'corpus':
      return `Corpus game ${source.game_id}`
  }
}

export function sourceIdLabel(source: HistorySource): string {
  switch (source.kind) {
    case 'cs2_demo':
      return `Demo SHA-256: ${source.sha256}`
    case 'valorant_match':
      return `Match id: ${source.match_id}`
    case 'corpus':
      return `Corpus game id: ${source.game_id}`
  }
}

export function matchLabel(meta: HistoryMeta): string {
  if (meta.team_names === undefined) return sourceLabel(meta.source)
  return `${meta.team_names[0]} vs ${meta.team_names[1]}`
}

export function isPreviousModel(meta: HistoryMeta, currentArtifactId: string | undefined): boolean {
  return currentArtifactId !== undefined && currentArtifactId !== meta.artifact_id
}
