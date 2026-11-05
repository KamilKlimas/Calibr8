import { useState } from 'react'
import type { GameName } from './api/report'
import { useReport } from './api/useReport'
import { GameSwitch } from './components/GameSwitch'
import { ReportView } from './components/ReportView'
import { GAME_LABELS } from './games'

function App() {
  const [game, setGame] = useState<GameName>('cs2')
  const report = useReport(game)

  return (
    <>
      <header>
        <h1>WinProb: {GAME_LABELS[game]}</h1>
        <GameSwitch game={game} onChange={setGame} />
      </header>
      {report.isPending ? (
        <p>Loading the report…</p>
      ) : report.isError ? (
        <p role="alert">{report.error.message}</p>
      ) : (
        <ReportView key={game} report={report.data} />
      )}
    </>
  )
}

export default App
