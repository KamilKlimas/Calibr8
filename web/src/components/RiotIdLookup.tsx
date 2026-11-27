import { useId, useState, type FormEvent } from 'react'
import { RecentMatchesRefused } from '../api/fetchRecentMatches'
import { normalizeMatchId } from '../api/matchId'
import type { RecentMatchItem, Report } from '../api/report'
import { parseRiotId, sameRiotId, type RiotId } from '../api/riotId'
import { useRecentMatches } from '../api/useRecentMatches'
import { useStartValorantMatch } from '../api/useStartValorantMatch'
import { formatDateTime } from '../format'
import { AlertMessage, StatusMessage } from './Notice'
import { ValorantStartFeedback } from './ValorantStartFeedback'
import './RiotIdLookup.css'

type RiotIdLookupProps = {
  onStarted: () => void
  onAccepted: (jobId: string) => void
  onOpenSaved: (report: Report) => void
}

type RecentMatchRowProps = {
  match: RecentMatchItem
  disabled: boolean
  onPick: (matchId: string) => void
}

function RecentMatchRow({ match, disabled, onPick }: RecentMatchRowProps) {
  return (
    <li>
      <button
        type="button"
        className="recent-match"
        disabled={disabled}
        onClick={() => onPick(match.match_id)}
      >
        <span className="recent-match-map">{match.map}</span>
        {match.queue ? <span className="recent-match-meta">{match.queue}</span> : null}
        <span className="recent-match-meta">{formatDateTime(match.started_at)}</span>
        <span className="recent-match-meta">{match.agent}</span>
        <span className="recent-match-result" data-result={match.won ? 'win' : 'loss'}>
          {match.won ? 'Win' : 'Loss'}
        </span>
        <span className="recent-match-score">
          {match.rounds_won}–{match.rounds_lost}
        </span>
      </button>
    </li>
  )
}

export function RiotIdLookup({ onStarted, onAccepted, onOpenSaved }: RiotIdLookupProps) {
  const flow = useStartValorantMatch({ onStarted, onAccepted })
  const { submit, start, saved } = flow
  const [riotId, setRiotId] = useState<RiotId | null>(null)
  const [formError, setFormError] = useState<string | null>(null)
  const recent = useRecentMatches(riotId)
  const headingId = useId()

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const typed = new FormData(event.currentTarget).get('riot_id')
    if (typeof typed !== 'string') {
      return
    }
    const parsed = parseRiotId(typed)
    if (!parsed.ok) {
      setFormError(parsed.message)
      setRiotId(null)
      return
    }
    setFormError(null)
    if (!submit.isPending) {
      submit.reset()
    }
    const again = riotId !== null && sameRiotId(riotId, parsed.riotId)
    if (again && recent.isStale && !recent.isFetching) {
      void recent.refetch()
    }
    setRiotId(parsed.riotId)
  }

  const shownMatchIds = new Set(
    recent.data?.matches.map((match) => normalizeMatchId(match.match_id)) ?? [],
  )
  const isShown = (matchId: string) => {
    const normalized = normalizeMatchId(matchId)
    return normalized !== null && shownMatchIds.has(normalized)
  }
  const shownFlow = {
    ...flow,
    lookupFailure:
      flow.lookupFailure && isShown(flow.lookupFailure.matchId) ? flow.lookupFailure : null,
  }
  const shownOffer = saved && isShown(saved.matchId) ? saved : null

  function renderMatches(id: RiotId) {
    if (recent.isPending) {
      return <StatusMessage>Loading recent matches…</StatusMessage>
    }
    if (recent.isError) {
      const error = recent.error
      if (error instanceof RecentMatchesRefused && error.status === 404) {
        return (
          <AlertMessage title="Player not found">
            {error.message} Only EU accounts are supported.
          </AlertMessage>
        )
      }
      return <AlertMessage title="Matches not loaded">{error.message}</AlertMessage>
    }
    const { games_checked: gamesChecked, matches } = recent.data
    if (gamesChecked === 0) {
      return <p>This player has no recent games.</p>
    }
    if (matches.length === 0) {
      return <p>No standard matches among the last {gamesChecked} games.</p>
    }
    return (
      <>
        <p id={headingId} className="field-label">
          Standard matches among the last {gamesChecked} games of {id.name}#{id.tag}
        </p>
        <ul className="recent-matches" aria-labelledby={headingId}>
          {matches.map((match) => (
            <RecentMatchRow
              key={match.match_id}
              match={match}
              disabled={submit.isPending}
              onPick={(matchId) => start({ matchId, analyzeAnyway: false })}
            />
          ))}
        </ul>
      </>
    )
  }

  return (
    <section className="riot-lookup">
      <form className="upload-form" onSubmit={handleSubmit}>
        <label className="field">
          <span className="field-label">Riot ID (EU accounts)</span>
          <input
            type="text"
            name="riot_id"
            required
            spellCheck={false}
            autoComplete="off"
            placeholder="e.g. Name#TAG"
          />
        </label>
        <button type="submit" disabled={recent.isFetching}>
          {recent.isFetching ? 'Searching…' : 'Find matches'}
        </button>
        {formError ? <AlertMessage title="Riot ID not valid">{formError}</AlertMessage> : null}
      </form>
      {riotId ? renderMatches(riotId) : null}
      {submit.isPending ? <StatusMessage>Sending the match…</StatusMessage> : null}
      <ValorantStartFeedback flow={shownFlow} offer={shownOffer} onOpenSaved={onOpenSaved} />
    </section>
  )
}
