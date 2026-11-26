import { QueryClientProvider } from '@tanstack/react-query'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import { HistoryStoreContext } from './api/historyStoreContext'
import { queryClient } from './api/queryClient'
import { createIndexedDbHistoryStore } from './history'

const historyStore = createIndexedDbHistoryStore()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <HistoryStoreContext value={historyStore}>
        <App />
      </HistoryStoreContext>
    </QueryClientProvider>
  </StrictMode>,
)
