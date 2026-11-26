import { useMutation } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import type { PendingJob, Report } from '../api/report'
import { normalizeMatchId } from '../api/matchId'
import { submitValorantMatch } from '../api/submitValorantMatch'
import { useFindSavedValorantMatch } from '../api/useSavedMatch'
import { AlertMessage } from './Notice'

type ValorantMatchFormProps = {
  onStarted: () => void
  onAccepted: (jobId: string) => void
  onOpenSaved: (report: Report) => void
}

type Attempt = { matchId: string; analyzeAnyway: boolean }
type Outcome =
  | { kind: 'job'; job: PendingJob }
  | { kind: 'saved'; report: Report; matchId: string }
  | { kind: 'lookup_failed'; message: string; matchId: string }

export function ValorantMatchForm({ onStarted, onAccepted, onOpenSaved }: ValorantMatchFormProps) {
  const findSaved = useFindSavedValorantMatch()
  const [typed, setTyped] = useState('')
  const submit = useMutation({
    mutationFn: async ({ matchId, analyzeAnyway }: Attempt): Promise<Outcome> => {
      if (!analyzeAnyway) {
        try {
          const saved = await findSaved(matchId)
          if (saved) {
            return { kind: 'saved', report: saved, matchId }
          }
        } catch (error) {
          const message = error instanceof Error ? error.message : 'unknown error'
          return { kind: 'lookup_failed', message, matchId }
        }
      }
      onStarted()
      return { kind: 'job', job: await submitValorantMatch(matchId) }
    },
  })

  function start(attempt: Attempt) {
    submit.mutate(attempt, {
      onSuccess: (outcome) => {
        if (outcome.kind === 'job') {
          onAccepted(outcome.job.job_id)
        }
      },
    })
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const matchId = new FormData(event.currentTarget).get('match_id')
    if (typeof matchId === 'string' && matchId.trim() !== '') {
      start({ matchId: matchId.trim(), analyzeAnyway: false })
    }
  }

  const saved = submit.data?.kind === 'saved' ? submit.data : null
  const offer = saved && normalizeMatchId(saved.matchId) === normalizeMatchId(typed) ? saved : null
  const lookupFailure = submit.data?.kind === 'lookup_failed' ? submit.data : null

  return (
    <form className="upload-form" onSubmit={handleSubmit}>
      <label className="field">
        <span className="field-label">Valorant match id</span>
        <input
          type="text"
          name="match_id"
          required
          spellCheck={false}
          autoComplete="off"
          placeholder="e.g. 3f1c8a2e-0b6d-4c1e-9a7f-2d5e8b4c6a10"
          onChange={(event) => {
            setTyped(event.target.value)
            if (!submit.isPending) {
              submit.reset()
            }
          }}
        />
      </label>
      <button type="submit" disabled={submit.isPending}>
        {submit.isPending ? 'Sending…' : 'Analyze'}
      </button>
      <div className={offer ? 'notice notice-status' : undefined}>
        <p role="status">
          {offer
            ? `Match ${offer.matchId} is already saved in this browser, scored by the current model.`
            : ''}
        </p>
        {offer ? (
          <>
            <button
              type="button"
              disabled={submit.isPending}
              onClick={() => {
                onOpenSaved(offer.report)
                submit.reset()
              }}
            >
              Open saved report
            </button>
            <button
              type="button"
              disabled={submit.isPending}
              onClick={() => start({ matchId: offer.matchId, analyzeAnyway: true })}
            >
              Analyze again
            </button>
          </>
        ) : null}
      </div>
      {lookupFailure ? (
        <>
          <AlertMessage title="Could not check saved reports">{lookupFailure.message}</AlertMessage>
          <button
            type="button"
            disabled={submit.isPending}
            onClick={() => start({ matchId: lookupFailure.matchId, analyzeAnyway: true })}
          >
            Analyze anyway
          </button>
        </>
      ) : null}
      {submit.isError ? (
        <AlertMessage title="Match not sent">{submit.error.message}</AlertMessage>
      ) : null}
    </form>
  )
}
