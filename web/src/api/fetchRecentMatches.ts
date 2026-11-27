import type { RecentMatchesRequest, RecentMatchesResponse } from './report'
import type { RiotId } from './riotId'

const FALLBACKS: Record<number, string> = {
  422: 'The server did not accept that Riot ID. Check the name and the tag.',
  503: 'The Valorant data source is not available right now. Try again in a moment.',
}

export class RecentMatchesRefused extends Error {
  readonly status: number

  constructor(status: number, detail: string | null) {
    super(
      detail ??
        FALLBACKS[status] ??
        `The server could not list the matches (HTTP ${status}). Try again in a moment.`,
    )
    this.name = 'RecentMatchesRefused'
    this.status = status
  }
}

export class RecentMatchesInterrupted extends Error {
  constructor(cause: unknown) {
    super('The request did not reach the server. Check your connection and try again.', { cause })
    this.name = 'RecentMatchesInterrupted'
  }
}

async function readDetail(response: Response): Promise<string | null> {
  try {
    const body: unknown = await response.json()
    if (typeof body === 'object' && body !== null && 'detail' in body) {
      return typeof body.detail === 'string' ? body.detail : null
    }
  } catch {
    return null
  }
  return null
}

export async function fetchRecentMatches(riotId: RiotId): Promise<RecentMatchesResponse> {
  const body: RecentMatchesRequest = { name: riotId.name, tag: riotId.tag }
  let response: Response
  try {
    response = await fetch('/api/valorant/recent-matches', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
  } catch (error) {
    throw new RecentMatchesInterrupted(error)
  }
  if (!response.ok) {
    const detail = response.status === 422 ? null : await readDetail(response)
    throw new RecentMatchesRefused(response.status, detail)
  }
  const result: RecentMatchesResponse = await response.json()
  return result
}
