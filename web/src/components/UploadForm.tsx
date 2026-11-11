import { useMutation } from '@tanstack/react-query'
import type { FormEvent } from 'react'
import { submitCs2Upload } from '../api/submitUpload'
import { useUploadLimit } from '../api/useUploadLimit'
import { AlertMessage } from './Notice'

type UploadFormProps = {
  onStarted: () => void
  onAccepted: (jobId: string) => void
}

export function UploadForm({ onStarted, onAccepted }: UploadFormProps) {
  const limit = useUploadLimit()
  const upload = useMutation({
    mutationFn: (file: File) => submitCs2Upload(file, limit.data),
    onMutate: onStarted,
  })

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const file = new FormData(event.currentTarget).get('demo')
    if (file instanceof File && file.size > 0) {
      upload.mutate(file, { onSuccess: (job) => onAccepted(job.job_id) })
    }
  }

  return (
    <form className="upload-form" onSubmit={handleSubmit}>
      <label className="field">
        <span className="field-label">
          CS2 demo (.dem)
          {limit.data ? (
            <>
              , up to <span className="field-limit">{limit.data.label}</span>
            </>
          ) : null}
        </span>
        <input type="file" name="demo" accept=".dem" required />
      </label>
      <button type="submit" disabled={upload.isPending}>
        {upload.isPending ? 'Uploading…' : 'Analyze'}
      </button>
      {upload.isError ? (
        <AlertMessage title="Upload failed">{upload.error.message}</AlertMessage>
      ) : null}
    </form>
  )
}
