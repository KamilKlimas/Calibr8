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

  return (
    <aside className="calibration-note">
      <p>
        This report comes from model fold {model.fold}, {ROUTING_LABELS[model.routing]}. On{' '}
        {calibration.n_rows.toLocaleString('en-US')} moments from matches this fold never saw,
        its probabilities were typically {formatGapPoints(calibration.rms_gap)} away from how often
        that outcome actually happened (root mean square over 10 probability bins).
      </p>
      <p>
        Δp shows how far an event moved the game into states where {perspective.name}{' '}
        historically won more or less often: it measures association, not what the event caused,
        and the model sees only players alive, equipment value, the objective and the clock.
      </p>
    </aside>
  )
}
