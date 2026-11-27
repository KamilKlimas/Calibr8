import { useState, type FormEvent } from 'react'
import type { Report } from '../api/report'
import { normalizeMatchId } from '../api/matchId'
import { useStartValorantMatch } from '../api/useStartValorantMatch'
import { ValorantStartFeedback } from './ValorantStartFeedback'

type ValorantMatchFormProps = {
  onStarted: () => void
  onAccepted: (jobId: string) => void
  onOpenSaved: (report: Report) => void
}

export function ValorantMatchForm({ onStarted, onAccepted, onOpenSaved }: ValorantMatchFormProps) {
  const flow = useStartValorantMatch({ onStarted, onAccepted })
  const { submit, start, saved } = flow
  const [typed, setTyped] = useState('')

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const matchId = new FormData(event.currentTarget).get('match_id')
    if (typeof matchId === 'string' && matchId.trim() !== '') {
      start({ matchId: matchId.trim(), analyzeAnyway: false })
    }
  }

  const offer = saved && normalizeMatchId(saved.matchId) === normalizeMatchId(typed) ? saved : null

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
      <ValorantStartFeedback flow={flow} offer={offer} onOpenSaved={onOpenSaved} />
    </form>
  )
}
