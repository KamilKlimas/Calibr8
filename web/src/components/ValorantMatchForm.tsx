import { useMutation } from '@tanstack/react-query'
import type { FormEvent } from 'react'
import { submitValorantMatch } from '../api/submitValorantMatch'
import { AlertMessage } from './Notice'

type ValorantMatchFormProps = {
  onStarted: () => void
  onAccepted: (jobId: string) => void
}

export function ValorantMatchForm({ onStarted, onAccepted }: ValorantMatchFormProps) {
  const submit = useMutation({
    mutationFn: submitValorantMatch,
    onMutate: onStarted,
  })

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const matchId = new FormData(event.currentTarget).get('match_id')
    if (typeof matchId === 'string' && matchId.trim() !== '') {
      submit.mutate(matchId.trim(), { onSuccess: (job) => onAccepted(job.job_id) })
    }
  }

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
        />
      </label>
      <button type="submit" disabled={submit.isPending}>
        {submit.isPending ? 'Sending…' : 'Analyze'}
      </button>
      {submit.isError ? (
        <AlertMessage title="Match not sent">{submit.error.message}</AlertMessage>
      ) : null}
    </form>
  )
}
