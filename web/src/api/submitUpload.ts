import type { PendingJob, UploadLimit } from './report'

const REFUSALS: Record<number, string> = {
  413: 'The file is over the server upload limit. Choose a smaller demo.',
}

export class UploadRefused extends Error {
  readonly status: number

  constructor(status: number) {
    super(REFUSALS[status] ?? `The server refused the upload (HTTP ${status}). Try again in a moment.`)
    this.name = 'UploadRefused'
    this.status = status
  }
}

export class UploadInterrupted extends Error {
  constructor(cause: unknown) {
    super('The upload did not reach the server or broke off midway. Check your connection and try again.', {
      cause,
    })
    this.name = 'UploadInterrupted'
  }
}

export class FileTooLarge extends Error {
  constructor(limit: UploadLimit) {
    super(`The file is over the ${limit.label} upload limit. Choose a smaller demo.`)
    this.name = 'FileTooLarge'
  }
}

export async function submitCs2Upload(
  file: File,
  limit: UploadLimit | undefined,
): Promise<PendingJob> {
  if (limit && file.size > limit.max_bytes) {
    throw new FileTooLarge(limit)
  }
  let response: Response
  try {
    response = await fetch('/api/jobs/cs2', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: file,
    })
  } catch (error) {
    throw new UploadInterrupted(error)
  }
  if (!response.ok) {
    throw new UploadRefused(response.status)
  }
  const job: PendingJob = await response.json()
  return job
}
