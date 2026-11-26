import type { GameName } from '../api/report'
import { historyId, type HistoryExportEntry, type HistorySource } from './entry'
import { isRecord } from './isRecord'

export type ImportSkip = { readonly index: number; readonly reason: string }
export type ImportDuplicate = {
  readonly index: number
  readonly firstIndex: number
}

export type ImportFileResult =
  | { readonly ok: false; readonly reason: string }
  | {
      readonly ok: true
      readonly entries: readonly {
        readonly index: number
        readonly entry: HistoryExportEntry
      }[]
      readonly skipped: readonly ImportSkip[]
      readonly duplicates: readonly ImportDuplicate[]
    }

const SHA256 = /^[0-9a-f]{64}$/
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/
const ARTIFACT_ID = /^[0-9a-f]{16}$/
const ISO_UTC = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$/

function expectedGame(source: HistorySource): GameName | undefined {
  switch (source.kind) {
    case 'cs2_demo':
      return 'cs2'
    case 'valorant_match':
      return 'valorant'
    case 'corpus':
      return undefined
  }
}

function parseSource(value: unknown): HistorySource | string {
  if (!isRecord(value)) return 'source is not an object'
  switch (value.kind) {
    case 'cs2_demo':
      return typeof value.sha256 === 'string' && SHA256.test(value.sha256)
        ? { kind: 'cs2_demo', sha256: value.sha256 }
        : 'source.sha256 is not 64 lowercase hex characters'
    case 'valorant_match':
      return typeof value.match_id === 'string' && UUID.test(value.match_id)
        ? { kind: 'valorant_match', match_id: value.match_id }
        : 'source.match_id is not a lowercase hyphenated UUID'
    case 'corpus':
      return typeof value.game_id === 'number' &&
        Number.isInteger(value.game_id) &&
        value.game_id >= 0
        ? { kind: 'corpus', game_id: value.game_id }
        : 'source.game_id is not a non-negative integer'
    default:
      return 'source.kind is unknown'
  }
}

function isIsoUtc(value: unknown): value is string {
  if (typeof value !== 'string' || !ISO_UTC.test(value)) return false
  const time = new Date(value)
  return !Number.isNaN(time.getTime()) && time.toISOString().slice(0, 19) === value.slice(0, 19)
}

function parseTeamNames(value: unknown): readonly [string, string] | undefined | string {
  if (value === undefined) return undefined
  if (
    !Array.isArray(value) ||
    value.length !== 2 ||
    typeof value[0] !== 'string' ||
    typeof value[1] !== 'string'
  ) {
    return 'team_names is not a pair of strings'
  }
  return [value[0], value[1]]
}

function parseEntry(raw: unknown): HistoryExportEntry | string {
  if (!isRecord(raw)) return 'entry is not an object'
  if (typeof raw.id !== 'string') return 'id is not a string'
  if (raw.game !== 'cs2' && raw.game !== 'valorant') return 'game is not cs2 or valorant'
  const source = parseSource(raw.source)
  if (typeof source === 'string') return source
  const required = expectedGame(source)
  if (required !== undefined && required !== raw.game) {
    return `source.kind ${source.kind} requires game ${required}`
  }
  if (typeof raw.artifact_id !== 'string' || !ARTIFACT_ID.test(raw.artifact_id)) {
    return 'artifact_id is not 16 lowercase hex characters'
  }
  if (typeof raw.schema_version !== 'number' || !Number.isInteger(raw.schema_version)) {
    return 'schema_version is not an integer'
  }
  if (!isIsoUtc(raw.created_at)) return 'created_at is not an ISO UTC timestamp ending in Z'
  if (!isIsoUtc(raw.saved_at)) return 'saved_at is not an ISO UTC timestamp ending in Z'
  const teamNames = parseTeamNames(raw.team_names)
  if (typeof teamNames === 'string') return teamNames
  if (raw.report === undefined || raw.report === null) return 'report is missing'
  const expected = historyId(source, raw.artifact_id)
  if (raw.id !== expected) return `id does not match its source and artifact_id (${expected})`
  return {
    id: raw.id,
    game: raw.game,
    source,
    artifact_id: raw.artifact_id,
    schema_version: raw.schema_version,
    created_at: raw.created_at,
    saved_at: raw.saved_at,
    ...(teamNames === undefined ? {} : { team_names: teamNames }),
    report: raw.report,
  }
}

export function parseImportFile(text: string): ImportFileResult {
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    return { ok: false, reason: 'The file is not valid JSON.' }
  }
  if (!isRecord(parsed) || parsed.format_version !== 1) {
    return {
      ok: false,
      reason: 'The file is not a history export with format_version 1.',
    }
  }
  if (!Array.isArray(parsed.entries)) {
    return { ok: false, reason: 'The file has no entries array.' }
  }
  const entries: { index: number; entry: HistoryExportEntry }[] = []
  const skipped: ImportSkip[] = []
  const duplicates: ImportDuplicate[] = []
  const firstIndexById = new Map<string, number>()
  parsed.entries.forEach((raw: unknown, index) => {
    const entry = parseEntry(raw)
    if (typeof entry === 'string') {
      skipped.push({ index, reason: entry })
      return
    }
    const firstIndex = firstIndexById.get(entry.id)
    if (firstIndex !== undefined) {
      duplicates.push({ index, firstIndex })
      return
    }
    firstIndexById.set(entry.id, index)
    entries.push({ index, entry })
  })
  return { ok: true, entries, skipped, duplicates }
}
