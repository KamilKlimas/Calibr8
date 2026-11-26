import {
  HistoryIdMismatchError,
  HistoryImportAbortedError,
  HistoryMetaMismatchError,
  HistoryMissingReportError,
} from './errors'
import { parseImportFile, type ImportDuplicate, type ImportSkip } from './importFile'
import type { HistoryStore } from './store'

export type ImportProgress = {
  readonly imported: number
  readonly skippedExisting: number
  readonly skippedInvalid: readonly ImportSkip[]
  readonly duplicates: readonly ImportDuplicate[]
}

export type ImportSummary =
  { readonly ok: false; readonly reason: string } | ({ readonly ok: true } & ImportProgress)

function isEntryValidationError(error: unknown): error is Error {
  return (
    error instanceof HistoryIdMismatchError ||
    error instanceof HistoryMetaMismatchError ||
    error instanceof HistoryMissingReportError
  )
}

export async function importHistory(store: HistoryStore, text: string): Promise<ImportSummary> {
  const parsed = parseImportFile(text)
  if (!parsed.ok) return parsed
  const existing = new Set((await store.list()).map((meta) => meta.id))
  const skippedInvalid = [...parsed.skipped]
  let imported = 0
  let skippedExisting = 0
  const progress = (): ImportProgress => ({
    imported,
    skippedExisting,
    skippedInvalid: [...skippedInvalid].sort((a, b) => a.index - b.index),
    duplicates: parsed.duplicates,
  })
  for (const { index, entry } of parsed.entries) {
    if (existing.has(entry.id)) {
      skippedExisting += 1
      continue
    }
    const { report, ...meta } = entry
    try {
      await store.saveImported(meta, report)
      existing.add(entry.id)
      imported += 1
    } catch (error) {
      if (!isEntryValidationError(error)) throw new HistoryImportAbortedError(progress(), error)
      skippedInvalid.push({ index, reason: error.message })
    }
  }
  return { ok: true, ...progress() }
}
