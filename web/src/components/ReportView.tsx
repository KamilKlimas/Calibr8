import { useState } from 'react'
import type { Report, Team } from '../api/report'
import { teamSlot, teamsOfRound, winnerOf } from '../teams'
import { CalibrationNote } from './CalibrationNote'
import { HighlightsPanel } from './HighlightsPanel'
import { RoundList } from './RoundList'
import { TeamLabel } from './TeamLabel'
import { TeamSwitch } from './TeamSwitch'
import { WinProbChart } from './WinProbChart'
import './ReportView.css'

type ReportViewProps = {
  report: Report
}

export function ReportView({ report }: ReportViewProps) {
  const [selectedRoundId, setSelectedRoundId] = useState<number | null>(null)
  const [perspective, setPerspective] = useState<Team>(report.teams[0])
  const [exactSteps, setExactSteps] = useState(false)
  const selectedRound = report.rounds.find((round) => round.id_round === selectedRoundId)
  const selectedTeams = selectedRound ? teamsOfRound(report.teams, selectedRound) : null

  return (
    <main className="report">
      <h2 className="match-title">
        <TeamLabel teams={report.teams} team={report.teams[0]} />{' '}
        <span className="match-vs">vs</span>{' '}
        <TeamLabel teams={report.teams} team={report.teams[1]} />
      </h2>
      <RoundList
        teams={report.teams}
        rounds={report.rounds}
        selectedRoundId={selectedRoundId}
        onSelect={setSelectedRoundId}
      />
      <TeamSwitch teams={report.teams} perspective={perspective} onChange={setPerspective} />
      {selectedRound && selectedTeams ? (
        <section className="round-detail" key={selectedRound.id_round}>
          <header className="round-header">
            <h3>Round {selectedRound.id_round}</h3>
            <p className="round-sides">
              <span>
                <TeamLabel teams={report.teams} team={selectedTeams.ATTACKERS} /> attack
              </span>
              <span>
                <TeamLabel teams={report.teams} team={selectedTeams.DEFENDERS} /> defend
              </span>
              <span>
                Winner: <strong>{winnerOf(selectedTeams, selectedRound).name}</strong>
              </span>
            </p>
          </header>
          <div className="round-panel">
            <WinProbChart
              round={selectedRound}
              reportTeams={report.teams}
              players={report.players}
              perspective={perspective}
              perspectiveSlot={teamSlot(report.teams, perspective)}
              exactSteps={exactSteps}
              onExactStepsChange={setExactSteps}
            />
            <HighlightsPanel
              round={selectedRound}
              teams={selectedTeams}
              reportTeams={report.teams}
              perspective={perspective}
              threshold={report.highlight_threshold.value}
            />
          </div>
          <CalibrationNote model={report.model} perspective={perspective} />
        </section>
      ) : (
        <p className="round-prompt">
          Pick a round to see how each team&apos;s chances moved and which events moved them.
        </p>
      )}
    </main>
  )
}
