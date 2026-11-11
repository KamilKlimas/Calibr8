import type { PendingJob } from './report'

const REFUSALS: Record<number, string> = {
  422: 'That is not a match id. Paste the match UUID: 36 characters with dashes.',
  503: 'This server has no key for the Valorant data source, so it cannot fetch matches. Analyze a CS2 demo instead.',
}

export class MatchRequestRefused extends Error {
  readonly status: number

  constructor(status: number) {
    super(REFUSALS[status] ?? `The server refused the match id (HTTP ${status}). Try again in a moment.`)
    this.name = 'MatchRequestRefused'
    this.status = status
  }
}

export class MatchRequestInterrupted extends Error {
  constructor(cause: unknown) {
    super('The match id did not reach the server. Check your connection and try again.', { cause })
    this.name = 'MatchRequestInterrupted'
  }
}

export async function submitValorantMatch(matchId: string): Promise<PendingJob> {
  let response: Response
  try {
    response = await fetch('/api/jobs/valorant', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ match_id: matchId }),
    })
  } catch (error) {
    throw new MatchRequestInterrupted(error)
  }
  if (!response.ok) {
    throw new MatchRequestRefused(response.status)
  }
  const job: PendingJob = await response.json()
  return job
}
