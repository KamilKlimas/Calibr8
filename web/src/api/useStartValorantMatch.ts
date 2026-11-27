import { useMutation } from '@tanstack/react-query'
import type { PendingJob, Report } from './report'
import { submitValorantMatch } from './submitValorantMatch'
import { useFindSavedValorantMatch } from './useSavedMatch'

type StartAttempt = { matchId: string; analyzeAnyway: boolean }

export type SavedOffer = { kind: 'saved'; report: Report; matchId: string }
type LookupFailure = { kind: 'lookup_failed'; message: string; matchId: string }
type StartOutcome = { kind: 'job'; job: PendingJob } | SavedOffer | LookupFailure

type StartCallbacks = {
  onStarted: () => void
  onAccepted: (jobId: string) => void
}

export function useStartValorantMatch({ onStarted, onAccepted }: StartCallbacks) {
  const findSaved = useFindSavedValorantMatch()
  const submit = useMutation({
    mutationFn: async ({ matchId, analyzeAnyway }: StartAttempt): Promise<StartOutcome> => {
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

  function start(attempt: StartAttempt) {
    submit.mutate(attempt, {
      onSuccess: (outcome) => {
        if (outcome.kind === 'job') {
          onAccepted(outcome.job.job_id)
        }
      },
    })
  }

  const saved = submit.data?.kind === 'saved' ? submit.data : null
  const lookupFailure = submit.data?.kind === 'lookup_failed' ? submit.data : null

  return { submit, start, saved, lookupFailure }
}

export type ValorantStart = ReturnType<typeof useStartValorantMatch>
