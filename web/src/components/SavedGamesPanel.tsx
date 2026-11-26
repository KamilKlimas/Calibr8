import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { gameModelOptions } from '../api/gameModel'
import type { GameName, Report } from '../api/report'
import { HISTORY_LIST_KEY, useHistoryList, useOpenHistoryEntry } from '../api/useHistoryList'
import { formatDateTime } from '../format'
import { GAME_LABELS } from '../games'
import { SUPPORTED_SCHEMA_VERSION } from '../history'
import type { HistoryMeta } from '../history'
import { isPreviousModel, sourceLabel } from './historyLabels'
import { AlertMessage, StatusMessage } from './Notice'
import './SavedGamesPanel.css'

type SavedGamesPanelProps = {
  game: GameName
  activeId: string | undefined
  onOpen: (report: Report) => void
}

export function SavedGamesPanel({ game, activeId, onOpen }: SavedGamesPanelProps) {
  const queryClient = useQueryClient()
  const list = useHistoryList()
  const open = useOpenHistoryEntry()
  const model = useQuery(gameModelOptions(game))
  const [openLabel, setOpenLabel] = useState('')
  const label = GAME_LABELS[game]

  function openEntry(meta: HistoryMeta) {
    setOpenLabel(sourceLabel(meta.source))
    open.mutate(meta.id, {
      onSuccess: (stored) => {
        if (stored === undefined) {
          void queryClient.invalidateQueries({ queryKey: HISTORY_LIST_KEY })
        } else if (stored.status === 'renderable') {
          onOpen(stored.report)
        }
      },
    })
  }

  return (
    <aside className="saved-panel" aria-labelledby="saved-panel-heading">
      <h2 id="saved-panel-heading">Saved {label} matches</h2>
      {list.isPending ? (
        <StatusMessage>Loading the history…</StatusMessage>
      ) : list.isError ? (
        <AlertMessage title="History unavailable">{list.error.message}</AlertMessage>
      ) : (
        <SavedGameList
          entries={list.data.filter((meta) => meta.game === game)}
          emptyText={`No saved ${label} matches.`}
          currentArtifactId={model.data?.artifact_id}
          activeId={activeId}
          busy={open.isPending}
          onOpen={openEntry}
        />
      )}
      {open.isError ? (
        <AlertMessage title="Entry not opened">
          {openLabel}: {open.error.message}
        </AlertMessage>
      ) : null}
      {open.isSuccess && open.data === undefined ? (
        <AlertMessage title="Entry not found">
          {openLabel} is no longer in the history.
        </AlertMessage>
      ) : null}
    </aside>
  )
}

type SavedGameListProps = {
  entries: readonly HistoryMeta[]
  emptyText: string
  currentArtifactId: string | undefined
  activeId: string | undefined
  busy: boolean
  onOpen: (meta: HistoryMeta) => void
}

function SavedGameList({
  entries,
  emptyText,
  currentArtifactId,
  activeId,
  busy,
  onOpen,
}: SavedGameListProps) {
  if (entries.length === 0) {
    return <p className="saved-panel-empty">{emptyText}</p>
  }
  return (
    <ul className="saved-panel-list">
      {entries.map((meta) => (
        <li key={meta.id}>
          <button
            type="button"
            className="saved-panel-entry"
            aria-current={meta.id === activeId ? 'true' : undefined}
            disabled={busy || meta.schema_version !== SUPPORTED_SCHEMA_VERSION}
            onClick={() => onOpen(meta)}
          >
            <span className="saved-panel-entry-title">{sourceLabel(meta.source)}</span>
            <span className="saved-panel-entry-meta">
              Saved {formatDateTime(meta.saved_at)}
              {isPreviousModel(meta, currentArtifactId) ? ', previous model' : ''}
            </span>
          </button>
        </li>
      ))}
    </ul>
  )
}
