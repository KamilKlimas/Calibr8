import { useState } from 'react'
import { RoundList } from './components/RoundList'
import { report } from './fixtures/report_cs2_12'

function App() {
  const [selectedRoundId, setSelectedRoundId] = useState<number | null>(null)
  const selectedRound = report.rounds.find((round) => round.id_round === selectedRoundId)

  return (
    <>
      <header>
        <h1>WinProb</h1>
      </header>
      <main>
        <RoundList
          rounds={report.rounds}
          selectedRoundId={selectedRoundId}
          onSelect={setSelectedRoundId}
        />
        {selectedRound ? <h2>Round {selectedRound.id_round}</h2> : <p>Select a round.</p>}
      </main>
    </>
  )
}

export default App
