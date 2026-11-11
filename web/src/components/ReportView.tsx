import { useState } from 'react'
import type { Report, Team } from '../api/report'
import { teamsOfRound } from '../teams'
import { CalibrationNote } from './CalibrationNote'
import { HighlightsPanel } from './HighlightsPanel'
import { RoundList } from './RoundList'
import { TeamSwitch } from './TeamSwitch'
import { WinProbChart } from './WinProbChart'

type ReportViewProps = {
  report: Report
}

export function ReportView({ report }: ReportViewProps) {
  const [selectedRoundId, setSelectedRoundId] = useState<number | null>(null)
  const [perspective, setPerspective] = useState<Team>(report.teams[0])
  const selectedRound = report.rounds.find((round) => round.id_round === selectedRoundId)
  const selectedTeams = selectedRound ? teamsOfRound(report.teams, selectedRound) : null

  return (
    <main className="report">
      <RoundList
        rounds={report.rounds}
        selectedRoundId={selectedRoundId}
        onSelect={setSelectedRoundId}
      />
      <TeamSwitch teams={report.teams} perspective={perspective} onChange={setPerspective} />
      {selectedRound && selectedTeams ? (
        <section className="round-detail">
          <h2>
            Round {selectedRound.id_round}: {selectedTeams.ATTACKERS.name} attack,{' '}
            {selectedTeams.DEFENDERS.name} defend
          </h2>
          <WinProbChart
            key={selectedRound.id_round}
            round={selectedRound}
            teams={selectedTeams}
            perspective={perspective}
          />
          <CalibrationNote model={report.model} perspective={perspective} />
          <HighlightsPanel
            key={selectedRound.id_round}
            round={selectedRound}
            teams={selectedTeams}
            perspective={perspective}
            threshold={report.highlight_threshold.value}
          />
        </section>
      ) : (
        <p>Select a round.</p>
      )}
    </main>
  )
}
