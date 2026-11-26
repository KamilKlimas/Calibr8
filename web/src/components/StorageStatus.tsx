import { useQuery } from '@tanstack/react-query'
import { readStorageStatus, STORAGE_STATUS_KEY } from '../api/storagePersistence'
import { formatBytes } from '../format'
import { AlertMessage, StatusMessage } from './Notice'
import './StorageStatus.css'

export function StorageStatus() {
  const status = useQuery({
    queryKey: STORAGE_STATUS_KEY,
    queryFn: readStorageStatus,
    staleTime: 0,
  })

  if (status.isPending) {
    return <StatusMessage>Checking browser storage…</StatusMessage>
  }
  if (status.isError) {
    return <AlertMessage title="Storage status unavailable">{status.error.message}</AlertMessage>
  }
  const data = status.data
  if (!data.supported) {
    return (
      <section className="storage-status" aria-labelledby="storage-status-title">
        <h2 id="storage-status-title" className="storage-status-title">
          Browser storage
        </h2>
        <p>Storage durability is unknown in this browser.</p>
      </section>
    )
  }
  return (
    <section className="storage-status" aria-labelledby="storage-status-title">
      <h2 id="storage-status-title" className="storage-status-title">
        Browser storage
      </h2>
      <p>
        {data.persisted
          ? 'Persistent: the browser will not evict saved reports under storage pressure.'
          : 'Not persistent: the browser may evict saved reports when space runs low.'}
      </p>
      {data.usage !== null && data.quota !== null ? (
        <p className="storage-status-quota">
          About {formatBytes(data.usage)} of {formatBytes(data.quota)} available to this site.
        </p>
      ) : (
        <p className="storage-status-quota">
          Quota estimate is not available
          {data.estimateError !== null ? `: ${data.estimateError}` : '.'}
        </p>
      )}
      {data.persistError !== null ? (
        <p className="storage-status-quota" role="status">
          Persistence request failed: {data.persistError}
        </p>
      ) : null}
    </section>
  )
}
