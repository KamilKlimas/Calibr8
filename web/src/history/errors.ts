import type { ImportProgress } from './importHistory'

export class HistoryIntegrityError extends Error {
  readonly id: string
  constructor(id: string, presentOnlyIn: 'entries_meta' | 'reports') {
    super(`History entry ${id} exists only in the ${presentOnlyIn} store`)
    this.name = 'HistoryIntegrityError'
    this.id = id
  }
}

export class HistoryIdMismatchError extends Error {
  readonly expected: string
  readonly actual: string
  constructor(expected: string, actual: string) {
    super(`History entry id ${actual} does not match the id computed from its source: ${expected}`)
    this.name = 'HistoryIdMismatchError'
    this.expected = expected
    this.actual = actual
  }
}

export class HistoryUnknownSourceKindError extends Error {
  readonly kind: unknown
  constructor(kind: unknown) {
    super(`Unknown history source kind: ${String(kind)}`)
    this.name = 'HistoryUnknownSourceKindError'
    this.kind = kind
  }
}

export class HistoryDbBlockedError extends Error {
  constructor() {
    super('History database upgrade is blocked by another tab that still holds an older version')
    this.name = 'HistoryDbBlockedError'
  }
}

export class HistoryDbVersionError extends Error {
  constructor() {
    super('History database was upgraded by another tab. Reload the page to continue.')
    this.name = 'HistoryDbVersionError'
  }
}

export class HistoryCorpusReportError extends Error {
  constructor() {
    super('Corpus reports are not saved to history')
    this.name = 'HistoryCorpusReportError'
  }
}

export class HistoryMetaMismatchError extends Error {
  readonly fields: readonly string[]
  constructor(id: string, fields: readonly string[]) {
    super(`History entry ${id} does not match its report in: ${fields.join(', ')}`)
    this.name = 'HistoryMetaMismatchError'
    this.fields = fields
  }
}

export class HistoryMissingReportError extends Error {
  constructor(id: string) {
    super(`History entry ${id} has no report to store`)
    this.name = 'HistoryMissingReportError'
  }
}

export class HistoryImportAbortedError extends Error {
  readonly progress: ImportProgress
  constructor(progress: ImportProgress, cause: unknown) {
    const reason = cause instanceof Error ? cause.message : 'unknown error'
    super(`Imported ${progress.imported} before failing: ${reason}`, { cause })
    this.name = 'HistoryImportAbortedError'
    this.progress = progress
  }
}
