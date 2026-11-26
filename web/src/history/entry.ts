import type { GameName, Report } from '../api/report'
import { HistoryUnknownSourceKindError } from './errors'
import { isRecord } from './isRecord'

export type HistorySource = Report['source']

export const SUPPORTED_SCHEMA_VERSION: Report['schema_version'] = 2

export type HistoryMeta = {
  readonly id: string
  readonly game: GameName
  readonly source: HistorySource
  readonly artifact_id: string
  readonly schema_version: number
  readonly created_at: string
  readonly saved_at: string
  readonly team_names?: readonly [string, string]
}

export type HistoryExportEntry = HistoryMeta & { readonly report: unknown }

export type HistoryExport = {
  readonly format_version: 1
  readonly entries: readonly HistoryExportEntry[]
}

export type StoredHistoryEntry =
  | {
      readonly status: 'renderable'
      readonly meta: HistoryMeta
      readonly report: Report
    }
  | { readonly status: 'unsupported_version'; readonly meta: HistoryMeta }

function unknownSourceKind(source: never): unknown {
  const value: unknown = source
  return isRecord(value) ? value.kind : undefined
}

export function historyId(source: HistorySource, artifactId: string): string {
  switch (source.kind) {
    case 'cs2_demo':
      return `${source.kind}:${source.sha256}@${artifactId}`
    case 'valorant_match':
      return `${source.kind}:${source.match_id}@${artifactId}`
    case 'corpus':
      return `${source.kind}:${source.game_id}@${artifactId}`
    default: {
      throw new HistoryUnknownSourceKindError(unknownSourceKind(source))
    }
  }
}

export function metaFromReport(report: Report, savedAt: Date): HistoryMeta {
  const artifactId = report.model.artifact_id
  return {
    id: historyId(report.source, artifactId),
    game: report.game,
    source: report.source,
    artifact_id: artifactId,
    schema_version: report.schema_version,
    created_at: report.created_at,
    saved_at: savedAt.toISOString(),
    team_names: [report.teams[0].name, report.teams[1].name],
  }
}

function sourceIdentity(source: unknown): string | undefined {
  if (!isRecord(source)) return undefined
  const s = source
  switch (s.kind) {
    case 'cs2_demo':
      return typeof s.sha256 === 'string' ? JSON.stringify([s.kind, s.sha256]) : undefined
    case 'valorant_match':
      return typeof s.match_id === 'string' ? JSON.stringify([s.kind, s.match_id]) : undefined
    case 'corpus':
      return typeof s.game_id === 'number' ? JSON.stringify([s.kind, s.game_id]) : undefined
    default:
      return undefined
  }
}

export function teamNamesFromReport(report: unknown): readonly [string, string] | undefined {
  if (!isRecord(report) || !Array.isArray(report.teams) || report.teams.length !== 2) {
    return undefined
  }
  const [first, second]: unknown[] = report.teams
  if (!isRecord(first) || !isRecord(second)) return undefined
  if (typeof first.name !== 'string' || typeof second.name !== 'string') return undefined
  return [first.name, second.name]
}

function teamNamesMatch(names: readonly [string, string], teams: unknown): boolean {
  return (
    Array.isArray(teams) &&
    teams.length === 2 &&
    teams.every((team: unknown, index) => isRecord(team) && team.name === names[index])
  )
}

export function reportMismatchedFields(meta: HistoryMeta, report: unknown): string[] {
  if (!isRecord(report)) return ['report']
  const r = report
  const model = r.model
  const mismatched: string[] = []
  if (r.game !== meta.game) mismatched.push('game')
  const reportSource = sourceIdentity(r.source)
  if (reportSource === undefined || reportSource !== sourceIdentity(meta.source)) {
    mismatched.push('source')
  }
  if (!isRecord(model) || model.artifact_id !== meta.artifact_id) {
    mismatched.push('artifact_id')
  }
  if (r.schema_version !== meta.schema_version) mismatched.push('schema_version')
  if (r.created_at !== meta.created_at) mismatched.push('created_at')
  if (meta.team_names !== undefined && !teamNamesMatch(meta.team_names, r.teams)) {
    mismatched.push('team_names')
  }
  return mismatched
}
