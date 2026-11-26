import { createContext, useContext } from 'react'
import type { HistoryStore } from '../history'

export const HistoryStoreContext = createContext<HistoryStore | null>(null)

export function useHistoryStore(): HistoryStore {
  const store = useContext(HistoryStoreContext)
  if (store === null) {
    throw new Error('useHistoryStore needs a HistoryStoreContext provider above it.')
  }
  return store
}
