import { useState } from 'react'
import type { GameName } from './api/report'
import { GameSwitch } from './components/GameSwitch'
import { HighlightsPanel } from './components/HighlightsPanel'
import { GAME_LABELS } from './games'
import { RoundList } from './components/RoundList'
import { WinProbChart } from './components/WinProbChart'
import { report } from './fixtures/report_cs2_12'

function App() {
  const [game, setGame] = useState<GameName>('cs2')
  const [selectedRoundId, setSelectedRoundId] = useState<number | null>(null)
  const selectedRound = report.rounds.find((round) => round.id_round === selectedRoundId)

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
        {selectedRound ? (
          <section>
            <h2>Round {selectedRound.id_round}</h2>
            <WinProbChart key={selectedRound.id_round} round={selectedRound} />
            <HighlightsPanel
              key={selectedRound.id_round}
              round={selectedRound}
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
