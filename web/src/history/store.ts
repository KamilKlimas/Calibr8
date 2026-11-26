import type { Report } from '../api/report'
import type { HistoryExport, HistoryMeta, StoredHistoryEntry } from './entry'

export type HistoryStore = {
  list(): Promise<HistoryMeta[]>
  get(id: string): Promise<StoredHistoryEntry | undefined>
  save(report: Report, savedAt: Date): Promise<HistoryMeta>
  saveImported(meta: HistoryMeta, report: unknown): Promise<void>
  remove(id: string): Promise<void>
  exportAll(): Promise<HistoryExport>
}
