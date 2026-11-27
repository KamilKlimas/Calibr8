import type { Report } from '../api/report'
import type { SavedOffer, ValorantStart } from '../api/useStartValorantMatch'
import { AlertMessage } from './Notice'

type ValorantStartFeedbackProps = {
  flow: ValorantStart
  offer: SavedOffer | null
  onOpenSaved: (report: Report) => void
}

export function ValorantStartFeedback({ flow, offer, onOpenSaved }: ValorantStartFeedbackProps) {
  const { submit, start, lookupFailure } = flow
  return (
    <>
      <div className={offer ? 'notice notice-status' : undefined}>
        <p role="status">
          {offer
            ? `Match ${offer.matchId} is already saved in this browser, scored by the current model.`
            : ''}
        </p>
        {offer ? (
          <>
            <button
              type="button"
              disabled={submit.isPending}
              onClick={() => {
                onOpenSaved(offer.report)
                submit.reset()
              }}
            >
              Open saved report
            </button>
            <button
              type="button"
              disabled={submit.isPending}
              onClick={() => start({ matchId: offer.matchId, analyzeAnyway: true })}
            >
              Analyze again
            </button>
          </>
        ) : null}
      </div>
      {lookupFailure ? (
        <>
          <AlertMessage title="Could not check saved reports">{lookupFailure.message}</AlertMessage>
          <button
            type="button"
            disabled={submit.isPending}
            onClick={() => start({ matchId: lookupFailure.matchId, analyzeAnyway: true })}
          >
            Analyze anyway
          </button>
        </>
      ) : null}
      {submit.isError ? (
        <AlertMessage title="Match not sent">{submit.error.message}</AlertMessage>
      ) : null}
    </>
  )
}
