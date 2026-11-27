import { useId, useState } from 'react'
import type { ModelProvenance, Routing, Team } from '../api/report'
import { formatGapPoints } from '../format'
import './CalibrationNote.css'

type CalibrationNoteProps = {
  model: ModelProvenance
  perspective: Team
}

const ROUTING_LABELS: Record<Routing, string> = {
  out_of_fold: 'which never saw this match in training',
  fixed_fold: 'fixed in advance for games outside the training data',
}

export function CalibrationNote({ model, perspective }: CalibrationNoteProps) {
  const { calibration } = model
  const tooltipId = useId()
  const labelId = useId()
  const [open, setOpen] = useState(false)

  return (
    <aside className="calibration-note">
      {open && (
        <div
          className="calibration-note-backdrop"
          aria-hidden="true"
          onClick={() => setOpen(false)}
        />
      )}
      <button
        type="button"
        className="calibration-note-trigger"
        aria-labelledby={labelId}
        aria-describedby={tooltipId}
        aria-expanded={open}
        aria-controls={tooltipId}
        onClick={() => setOpen((wasOpen) => !wasOpen)}
        onKeyDown={(event) => {
          if (event.key === 'Escape') setOpen(false)
        }}
      >
        <svg className="calibration-note-icon" viewBox="0 0 16 16" aria-hidden="true">
          <circle cx="8" cy="8" r="7" fill="none" stroke="currentColor" strokeWidth="1.5" />
          <rect x="7.25" y="7" width="1.5" height="5" fill="currentColor" />
          <circle cx="8" cy="4.75" r="1" fill="currentColor" />
        </svg>
      </button>
      <span id={labelId}>About the model and Δp</span>
      <div
        className="calibration-note-tooltip"
        role="tooltip"
        id={tooltipId}
        onClick={() => setOpen(false)}
      >
        <p>
          This report comes from model fold {model.fold}, {ROUTING_LABELS[model.routing]}. On{' '}
          {calibration.n_rows.toLocaleString('en-US')} moments from matches this fold never saw,
          its probabilities were typically {formatGapPoints(calibration.rms_gap)} away from how
          often that outcome actually happened (root mean square over 10 probability bins).
        </p>
        <p>
          Δp shows how far an event moved the game into states where {perspective.name}{' '}
          historically won more or less often: it measures association, not what the event caused,
          and the model sees only players alive, equipment value, the objective and the clock.
        </p>
      </div>
    </aside>
  )
}
