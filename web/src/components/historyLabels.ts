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

export function isPreviousModel(meta: HistoryMeta, currentArtifactId: string | undefined): boolean {
  return currentArtifactId !== undefined && currentArtifactId !== meta.artifact_id
}
