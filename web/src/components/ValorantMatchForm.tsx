import { useMutation } from '@tanstack/react-query'
import type { FormEvent } from 'react'
import { submitValorantMatch } from '../api/submitValorantMatch'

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
      <label>
        Valorant match id <input type="text" name="match_id" required spellCheck={false} />
      </label>
      <button type="submit" disabled={submit.isPending}>
        {submit.isPending ? 'Sending…' : 'Analyze'}
      </button>
      {submit.isError ? <p role="alert">{submit.error.message}</p> : null}
    </form>
  )
}
