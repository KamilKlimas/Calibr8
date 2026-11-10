import { useMutation } from '@tanstack/react-query'
import type { FormEvent } from 'react'
import { submitCs2Upload } from '../api/submitUpload'

export function UploadForm() {
  const upload = useMutation({ mutationFn: submitCs2Upload })

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const file = new FormData(event.currentTarget).get('demo')
    if (file instanceof File && file.size > 0) {
      upload.mutate(file)
    }
  }

  return (
    <form className="upload-form" onSubmit={handleSubmit}>
      <label>
        CS2 demo (.dem) <input type="file" name="demo" accept=".dem" required />
      </label>
      <button type="submit" disabled={upload.isPending}>
        {upload.isPending ? 'Uploading…' : 'Analyze'}
      </button>
      {upload.isError ? <p role="alert">{upload.error.message}</p> : null}
      {upload.isSuccess ? (
        <p role="status">
          Accepted as job {upload.data.job_id}, status: {upload.data.status}.
        </p>
      ) : null}
    </form>
  )
}
