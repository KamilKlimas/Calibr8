import { openDB, type DBSchema, type IDBPDatabase, type IDBPTransaction } from 'idb'
import type { Report } from '../api/report'
import {
  SUPPORTED_SCHEMA_VERSION,
  historyId,
  metaFromReport,
  reportMismatchedFields,
  teamNamesFromReport,
  type HistoryExport,
  type HistoryMeta,
} from './entry'
import {
  HistoryCorpusReportError,
  HistoryDbBlockedError,
  HistoryDbVersionError,
  HistoryIdMismatchError,
  HistoryIntegrityError,
  HistoryMetaMismatchError,
  HistoryMissingReportError,
} from './errors'
import type { HistoryStore } from './store'

const DB_NAME = 'calibr8-history'
const DB_VERSION = 2

interface HistoryDb extends DBSchema {
  entries_meta: { key: string; value: HistoryMeta }
  reports: { key: string; value: unknown }
}

type Connection = IDBPDatabase<HistoryDb>

type UpgradeTransaction = IDBPTransaction<
  HistoryDb,
  ('entries_meta' | 'reports')[],
  'versionchange'
>

async function backfillTeamNames(tx: UpgradeTransaction): Promise<void> {
  const metas = tx.objectStore('entries_meta')
  const reports = tx.objectStore('reports')
  for (const meta of await metas.getAll()) {
    if (meta.team_names !== undefined) continue
    if (meta.schema_version !== SUPPORTED_SCHEMA_VERSION) continue
    const teamNames = teamNamesFromReport(await reports.get(meta.id))
    if (teamNames !== undefined) await metas.put({ ...meta, team_names: teamNames })
  }
}

function openHistoryDb(onBlocking: () => void, onTerminated: () => void): Promise<Connection> {
  return new Promise<Connection>((resolve, reject) => {
    let blockedFired = false
    openDB<HistoryDb>(DB_NAME, DB_VERSION, {
      async upgrade(db, oldVersion, _newVersion, tx) {
        if (oldVersion < 1) {
          db.createObjectStore('entries_meta', { keyPath: 'id' })
          db.createObjectStore('reports')
        }
        if (oldVersion < 2) {
          await backfillTeamNames(tx)
        }
      },
      blocked() {
        blockedFired = true
        reject(new HistoryDbBlockedError())
      },
      blocking: onBlocking,
      terminated: onTerminated,
    }).then(
      (conn) => {
        if (blockedFired) conn.close()
        else resolve(conn)
      },
      (error: unknown) => {
        if (error instanceof DOMException && error.name === 'VersionError') {
          reject(new HistoryDbVersionError())
        } else {
          reject(error)
        }
      },
    )
  })
}

async function writeEntry(conn: Connection, meta: HistoryMeta, report: unknown): Promise<void> {
  const tx = conn.transaction(['entries_meta', 'reports'], 'readwrite')
  const swallow = () => undefined
  tx.done.catch(swallow)
  try {
    const pending = [
      tx.objectStore('reports').put(report, meta.id),
      tx.objectStore('entries_meta').put(meta),
    ]
    for (const p of pending) p.catch(swallow)
  } catch (error) {
    try {
      tx.abort()
    } catch {
      // keep the original error
    }
    throw error
  }
  await tx.done
}

export function createIndexedDbHistoryStore(): HistoryStore {
  let opened: Promise<Connection> | undefined

  const db = () => {
    if (opened) return opened
    const attempt: Promise<Connection> = openHistoryDb(
      () => {
        if (opened === attempt) opened = undefined
        attempt.then(
          (conn) => {
            conn.close()
          },
          () => undefined,
        )
      },
      () => {
        if (opened === attempt) opened = undefined
      },
    )
    opened = attempt
    attempt.catch(() => {
      if (opened === attempt) opened = undefined
    })
    return attempt
  }

  return {
    async list() {
      const metas = await (await db()).getAll('entries_meta')
      return metas.sort((a, b) => {
        const byTime = Date.parse(b.saved_at) - Date.parse(a.saved_at)
        if (byTime !== 0) return byTime
        return a.id < b.id ? -1 : a.id > b.id ? 1 : 0
      })
    },

    async get(id) {
      const conn = await db()
      const tx = conn.transaction(['entries_meta', 'reports'], 'readonly')
      const [meta, stored] = await Promise.all([
        tx.objectStore('entries_meta').get(id),
        tx.objectStore('reports').get(id),
        tx.done,
      ])
      if (meta === undefined && stored === undefined) return undefined
      if (meta === undefined) throw new HistoryIntegrityError(id, 'reports')
      if (stored === undefined) throw new HistoryIntegrityError(id, 'entries_meta')
      if (meta.schema_version === SUPPORTED_SCHEMA_VERSION) {
        return { status: 'renderable', meta, report: stored as Report }
      }
      return { status: 'unsupported_version', meta }
    },

    async save(report, savedAt) {
      if (report.source.kind === 'corpus') throw new HistoryCorpusReportError()
      const meta = metaFromReport(report, savedAt)
      await writeEntry(await db(), meta, report)
      return meta
    },

    async saveImported(meta, report) {
      const expected = historyId(meta.source, meta.artifact_id)
      if (meta.id !== expected) throw new HistoryIdMismatchError(expected, meta.id)
      if (report === undefined || report === null) throw new HistoryMissingReportError(meta.id)
      if (meta.schema_version === SUPPORTED_SCHEMA_VERSION) {
        const fields = reportMismatchedFields(meta, report)
        if (fields.length > 0) throw new HistoryMetaMismatchError(meta.id, fields)
      }
      await writeEntry(await db(), meta, report)
    },

    async exportAll(): Promise<HistoryExport> {
      const conn = await db()
      const tx = conn.transaction(['entries_meta', 'reports'], 'readonly')
      const [metas, reports, reportKeys] = await Promise.all([
        tx.objectStore('entries_meta').getAll(),
        tx.objectStore('reports').getAll(),
        tx.objectStore('reports').getAllKeys(),
        tx.done,
      ])
      const reportById = new Map<string, unknown>()
      reportKeys.forEach((key, index) => reportById.set(key, reports[index]))
      const metaIds = new Set(metas.map((meta) => meta.id))
      const entries = metas.map((meta) => {
        if (!reportById.has(meta.id)) throw new HistoryIntegrityError(meta.id, 'entries_meta')
        return { ...meta, report: reportById.get(meta.id) }
      })
      for (const key of reportKeys) {
        if (!metaIds.has(key)) throw new HistoryIntegrityError(key, 'reports')
      }
      return { format_version: 1, entries }
    },

    async remove(id) {
      const conn = await db()
      const tx = conn.transaction(['entries_meta', 'reports'], 'readwrite')
      await Promise.all([
        tx.objectStore('reports').delete(id),
        tx.objectStore('entries_meta').delete(id),
        tx.done,
      ])
    },
  }
}
