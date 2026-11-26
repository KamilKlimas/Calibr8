import { useQueries, useQueryClient } from '@tanstack/react-query'
import { useRef, useState, type ChangeEvent } from 'react'
import type { GameName, Report } from '../api/report'
import { gameModelOptions } from '../api/gameModel'
import {
  HISTORY_LIST_KEY,
  useExportHistory,
  useImportHistory,
  useHistoryList,
  useOpenHistoryEntry,
  useRemoveHistoryEntry,
} from '../api/useHistoryList'
import { formatDateTime } from '../format'
import { GAME_LABELS, GAMES } from '../games'
import { SUPPORTED_SCHEMA_VERSION } from '../history'
import type { HistoryMeta, HistorySource, ImportSummary } from '../history'
import { AlertMessage, StatusMessage } from './Notice'
import './HistoryList.css'

const SHORT_SHA_LENGTH = 12

function sourceLabel(source: HistorySource): string {
  switch (source.kind) {
    case 'cs2_demo':
      return `CS2 demo ${source.sha256.slice(0, SHORT_SHA_LENGTH)}`
    case 'valorant_match':
      return `Valorant match ${source.match_id}`
    case 'corpus':
      return `Corpus game ${source.game_id}`
  }
}

function isPreviousModel(meta: HistoryMeta, currentArtifactId: string | undefined): boolean {
  return currentArtifactId !== undefined && currentArtifactId !== meta.artifact_id
}

function describeEntry(meta: HistoryMeta, currentArtifactId: string | undefined): string {
  const previous = isPreviousModel(meta, currentArtifactId) ? ', previous model' : ''
  return `${sourceLabel(meta.source)}, saved ${formatDateTime(meta.saved_at)}${previous}`
}

const MAX_SHOWN_SKIPS = 3

const REVOKE_DELAY_MS = 30_000

function downloadExport(blob: Blob) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = `calibr8-history-${new Date().toISOString().slice(0, 10)}.json`
  document.body.appendChild(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), REVOKE_DELAY_MS)
}

function describeImport(summary: Extract<ImportSummary, { ok: true }>): string {
  const parts = [
    `Imported ${summary.imported}`,
    `skipped ${summary.skippedExisting} already saved`,
    `skipped ${summary.skippedInvalid.length} invalid`,
  ]
  if (summary.duplicates.length > 0) {
    const labels = summary.duplicates
      .slice(0, MAX_SHOWN_SKIPS)
      .map((dup) => `entry ${dup.index + 1} duplicates entry ${dup.firstIndex + 1}`)
    const moreDup = summary.duplicates.length - labels.length
    parts.push(
      `skipped ${summary.duplicates.length} duplicated in the file (${labels.join(', ')}${moreDup > 0 ? `, and ${moreDup} more` : ''})`,
    )
  }
  const shown = summary.skippedInvalid
    .slice(0, MAX_SHOWN_SKIPS)
    .map((skip) => `entry ${skip.index + 1}: ${skip.reason}`)
  const more = summary.skippedInvalid.length - shown.length
  if (shown.length === 0) return `${parts.join(', ')}.`
  return `${parts.join(', ')}. ${shown.join('; ')}${more > 0 ? `; and ${more} more` : ''}.`
}

type HistoryListProps = {
  onOpen: (report: Report) => void
}

export function HistoryList({ onOpen }: HistoryListProps) {
  const queryClient = useQueryClient()
  const list = useHistoryList()
  const remove = useRemoveHistoryEntry()
  const open = useOpenHistoryEntry()
  const exportAll = useExportHistory()
  const importFile = useImportHistory()
  const models = useQueries({
    queries: GAMES.map((game) => gameModelOptions(game)),
  })
  const headingRef = useRef<HTMLHeadingElement>(null)
  const [openLabel, setOpenLabel] = useState('')
  const [removeLabel, setRemoveLabel] = useState('')

  const currentArtifact: Record<GameName, string | undefined> = {
    cs2: undefined,
    valorant: undefined,
  }
  const failedGames: GameName[] = []
  GAMES.forEach((game, index) => {
    const model = models[index]
    if (model.isError) {
      failedGames.push(game)
    } else {
      currentArtifact[game] = model.data?.artifact_id
    }
  })

  function openEntry(meta: HistoryMeta) {
    remove.reset()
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

  function exportHistory() {
    exportAll.mutate(undefined, { onSuccess: downloadExport })
  }

  function importSelected(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget
    const file = input.files?.[0]
    if (file === undefined) return
    importFile.mutate(file, {
      onSettled: () => {
        input.value = ''
      },
    })
  }

  function removeEntry(meta: HistoryMeta) {
    open.reset()
    setRemoveLabel(sourceLabel(meta.source))
    remove.mutate(meta.id, { onSuccess: () => headingRef.current?.focus() })
  }

  if (list.isPending) {
    return <StatusMessage>Loading the history…</StatusMessage>
  }
  if (list.isError) {
    return <AlertMessage title="History unavailable">{list.error.message}</AlertMessage>
  }
  return (
    <section aria-labelledby="history-heading">
      <h2 id="history-heading" ref={headingRef} tabIndex={-1}>
        Already analyzed
      </h2>
      <p role="status" className="history-status">
        {remove.isSuccess ? `Removed ${removeLabel}` : ''}
      </p>
      <div className="history-transfer">
        <button
          type="button"
          disabled={list.data.length === 0 || exportAll.isPending}
          onClick={exportHistory}
        >
          Export history
        </button>
        <label className="field">
          <span className="field-label">Import history</span>
          <input
            type="file"
            accept=".json,application/json"
            disabled={importFile.isPending}
            onChange={importSelected}
          />
        </label>
      </div>
      <p role="status" className="history-status">
        {importFile.isPending
          ? 'Importing…'
          : importFile.data?.ok
            ? describeImport(importFile.data)
            : ''}
      </p>
      {exportAll.isError ? (
        <AlertMessage title="History not exported">{exportAll.error.message}</AlertMessage>
      ) : null}
      {importFile.isError ? (
        <AlertMessage title="History not imported">{importFile.error.message}</AlertMessage>
      ) : null}
      {importFile.data?.ok === false ? (
        <AlertMessage title="Import file rejected">{importFile.data.reason}</AlertMessage>
      ) : null}
      {failedGames.length > 0 ? (
        <AlertMessage title="Model comparison unavailable">
          The server did not report its current model for{' '}
          {failedGames.map((game) => GAME_LABELS[game]).join(' and ')}, so those entries are not
          checked against it.
        </AlertMessage>
      ) : null}
      {remove.isError ? (
        <AlertMessage title="Entry not removed">
          {removeLabel}: {remove.error.message}
        </AlertMessage>
      ) : null}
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
      {list.data.length === 0 ? (
        <p>No analyzed matches are saved in this browser yet.</p>
      ) : (
        <ul className="history-list">
          {list.data.map((meta) => (
            <HistoryRow
              key={meta.id}
              meta={meta}
              currentArtifactId={currentArtifact[meta.game]}
              busy={remove.isPending || open.isPending}
              onOpen={() => openEntry(meta)}
              onRemove={() => removeEntry(meta)}
            />
          ))}
        </ul>
      )}
    </section>
  )
}

type HistoryRowProps = {
  meta: HistoryMeta
  currentArtifactId: string | undefined
  busy: boolean
  onOpen: () => void
  onRemove: () => void
}

function HistoryRow({ meta, currentArtifactId, busy, onOpen, onRemove }: HistoryRowProps) {
  const description = describeEntry(meta, currentArtifactId)
  const unsupported = meta.schema_version !== SUPPORTED_SCHEMA_VERSION
  return (
    <li className="history-entry">
      <div className="history-entry-info">
        <span className="history-entry-title">
          {GAME_LABELS[meta.game]}: {sourceLabel(meta.source)}
        </span>
        <span className="history-entry-dates">
          Analyzed {formatDateTime(meta.created_at)}, saved {formatDateTime(meta.saved_at)}
        </span>
        {unsupported ? (
          <span className="history-entry-badge">
            This build does not support schema version {meta.schema_version}
          </span>
        ) : null}
        {isPreviousModel(meta, currentArtifactId) ? (
          <span className="history-entry-badge">Scored by a previous model</span>
        ) : null}
      </div>
      <div className="history-entry-actions">
        <button
          type="button"
          disabled={busy || unsupported}
          aria-label={`Open ${description}`}
          onClick={onOpen}
        >
          Open
        </button>
        <button
          type="button"
          disabled={busy}
          aria-label={`Remove ${description}`}
          onClick={onRemove}
        >
          Remove
        </button>
      </div>
    </li>
  )
}
