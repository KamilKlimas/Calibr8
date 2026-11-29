import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useId, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { gameModelOptions } from '../api/gameModel'
import type { GameName, Report } from '../api/report'
import { HISTORY_LIST_KEY, useHistoryList, useOpenHistoryEntry } from '../api/useHistoryList'
import { formatDateTime } from '../format'
import { GAME_LABELS } from '../games'
import { SUPPORTED_SCHEMA_VERSION } from '../history'
import type { HistoryMeta } from '../history'
import { isPreviousModel, matchLabel, sourceIdLabel } from './historyLabels'
import { AlertMessage, StatusMessage } from './Notice'
import './SavedGamesPanel.css'

const TOAST_MS = 2500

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
  const [toast, setToast] = useState('')
  const toastTimer = useRef<number>(undefined)
  const label = GAME_LABELS[game]

  function showToast(message: string) {
    window.clearTimeout(toastTimer.current)
    setToast(message)
    toastTimer.current = window.setTimeout(() => setToast(''), TOAST_MS)
  }

  async function copyMatchId(matchId: string) {
    try {
      await navigator.clipboard.writeText(matchId)
      showToast('Match id copied')
    } catch {
      showToast('Could not copy the match id')
    }
  }

  function openEntry(meta: HistoryMeta) {
    setOpenLabel(matchLabel(meta))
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
          onCopyMatchId={(matchId) => void copyMatchId(matchId)}
        />
      )}
      {createPortal(
        <div className="copy-toast" role="status">
          {toast}
        </div>,
        document.body,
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
  onCopyMatchId: (matchId: string) => void
}

function SavedGameList({
  entries,
  emptyText,
  currentArtifactId,
  activeId,
  busy,
  onOpen,
  onCopyMatchId,
}: SavedGameListProps) {
  if (entries.length === 0) {
    return <p className="saved-panel-empty">{emptyText}</p>
  }
  return (
    <ul className="saved-panel-list">
      {entries.map((meta) => {
        const matchId = meta.source.kind === 'valorant_match' ? meta.source.match_id : null
        return (
          <li key={meta.id} className="saved-panel-item">
            <button
              type="button"
              className="saved-panel-entry"
              aria-current={meta.id === activeId ? 'true' : undefined}
              disabled={busy || meta.schema_version !== SUPPORTED_SCHEMA_VERSION}
              onClick={() => onOpen(meta)}
            >
              <span className="saved-panel-entry-title">{matchLabel(meta)}</span>
              <span className="saved-panel-entry-meta">
                Saved {formatDateTime(meta.saved_at)}
                {isPreviousModel(meta, currentArtifactId) ? ', previous model' : ''}
              </span>
            </button>
            <SourceIdInfo
              text={sourceIdLabel(meta.source)}
              onCopy={matchId === null ? undefined : () => onCopyMatchId(matchId)}
            />
          </li>
        )
      })}
    </ul>
  )
}

const TOOLTIP_GAP_PX = 6
const VIEWPORT_MARGIN_PX = 8

function SourceIdInfo({ text, onCopy }: { text: string; onCopy?: () => void }) {
  const tooltipId = useId()
  const tooltipRef = useRef<HTMLSpanElement>(null)

  function show(trigger: HTMLElement) {
    const tooltip = tooltipRef.current
    if (tooltip === null) return
    tooltip.togglePopover(true)
    const anchor = trigger.getBoundingClientRect()
    const maxLeft = window.innerWidth - tooltip.offsetWidth - VIEWPORT_MARGIN_PX
    tooltip.style.top = `${anchor.bottom + TOOLTIP_GAP_PX}px`
    tooltip.style.left = `${Math.max(VIEWPORT_MARGIN_PX, Math.min(anchor.left, maxLeft))}px`
  }

  function hide() {
    tooltipRef.current?.togglePopover(false)
  }

  return (
    <span className="saved-panel-info">
      <button
        type="button"
        className="saved-panel-info-trigger"
        aria-label={onCopy ? 'Copy match id' : 'Source id'}
        aria-describedby={tooltipId}
        data-copy={onCopy ? true : undefined}
        onClick={onCopy}
        onMouseEnter={(event) => show(event.currentTarget)}
        onMouseLeave={hide}
        onFocus={(event) => show(event.currentTarget)}
        onBlur={hide}
        onKeyDown={(event) => {
          if (event.key === 'Escape') hide()
        }}
      >
        <svg className="saved-panel-info-icon" viewBox="0 0 16 16" aria-hidden="true">
          <circle cx="8" cy="8" r="7" fill="none" stroke="currentColor" strokeWidth="1.5" />
          <rect x="7.25" y="7" width="1.5" height="5" fill="currentColor" />
          <circle cx="8" cy="4.75" r="1" fill="currentColor" />
        </svg>
      </button>
      <span
        ref={tooltipRef}
        className="saved-panel-info-tooltip"
        role="tooltip"
        id={tooltipId}
        popover="manual"
      >
        {text}
        {onCopy ? <span className="saved-panel-info-hint">Click to copy</span> : null}
      </span>
    </span>
  )
}
