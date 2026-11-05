import { useState } from 'react'
import type { GameName, Team } from './api/report'
import { GameSwitch } from './components/GameSwitch'
import { CalibrationNote } from './components/CalibrationNote'
import { HighlightsPanel } from './components/HighlightsPanel'
import { GAME_LABELS } from './games'
import { RoundList } from './components/RoundList'
import { TeamSwitch } from './components/TeamSwitch'
import { WinProbChart } from './components/WinProbChart'
import { report } from './fixtures/report_cs2_12'
import { teamsOfRound } from './teams'

function App() {
  const [game, setGame] = useState<GameName>('cs2')
  const [selectedRoundId, setSelectedRoundId] = useState<number | null>(null)
  const [perspective, setPerspective] = useState<Team>(report.teams[0])
  const selectedRound = report.rounds.find((round) => round.id_round === selectedRoundId)
  const selectedTeams = selectedRound ? teamsOfRound(report.teams, selectedRound) : null

  return (
    <>
      <header>
        <h1>WinProb: {GAME_LABELS[game]}</h1>
        <GameSwitch game={game} onChange={setGame} />
      </header>
      <main>
        <RoundList
          rounds={report.rounds}
          selectedRoundId={selectedRoundId}
          onSelect={setSelectedRoundId}
        />
        <TeamSwitch teams={report.teams} perspective={perspective} onChange={setPerspective} />
        {selectedRound && selectedTeams ? (
          <section>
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
    </>
  )
}

export default App
