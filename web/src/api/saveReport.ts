import type { HistoryStore } from '../history'
import type { Report } from './report'

export async function saveToHistory(store: HistoryStore, report: Report): Promise<string | null> {
  try {
    await store.save(report, new Date())
    return null
  } catch (error) {
    return error instanceof Error ? error.message : 'unknown error'
  }
}
