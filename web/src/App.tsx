import { useState } from 'react'
import type { GameName } from './api/report'
import { useReport } from './api/useReport'
import { GameSwitch } from './components/GameSwitch'
import { JobView } from './components/JobView'
import { ReportView } from './components/ReportView'
import { UploadForm } from './components/UploadForm'
import { GAME_LABELS } from './games'

function App() {
  const [game, setGame] = useState<GameName>('cs2')
  const [jobId, setJobId] = useState<string | null>(null)
  const report = useReport(game)

  function showGame(next: GameName) {
    setGame(next)
    setJobId(null)
  }

  return (
    <>
      <header>
        <h1>WinProb: {jobId ? `${GAME_LABELS.cs2} upload` : GAME_LABELS[game]}</h1>
        <GameSwitch game={game} onChange={showGame} />
      </header>
      <UploadForm onAccepted={setJobId} />
      {jobId ? (
        <JobView key={jobId} jobId={jobId} />
      ) : report.isPending ? (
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
