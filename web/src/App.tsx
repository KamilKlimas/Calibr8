import { useState } from 'react'
import type { GameName } from './api/report'
import { useReport } from './api/useReport'
import { GameSwitch } from './components/GameSwitch'
import { JobView } from './components/JobView'
import { ReportView } from './components/ReportView'
import { UploadForm } from './components/UploadForm'
import { ValorantMatchForm } from './components/ValorantMatchForm'
import { GAME_LABELS, GAME_LOGOS } from './games'

function App() {
  const [game, setGame] = useState<GameName>('cs2')
  const [jobId, setJobId] = useState<string | null>(null)
  const report = useReport(game)

  function showGame(next: GameName) {
    setGame(next)
    setJobId(null)
  }

  function clearJob() {
    setJobId(null)
  }

  return (
    <div className="app" data-game={game}>
      <header className="app-header">
        <h1 className="brand">
          <img src={GAME_LOGOS[game]} alt="" />
          Calibre
        </h1>
        <GameSwitch game={game} onChange={showGame} />
      </header>
      {game === 'cs2' ? (
        <UploadForm onStarted={clearJob} onAccepted={setJobId} />
      ) : (
        <ValorantMatchForm onStarted={clearJob} onAccepted={setJobId} />
      )}
      <p className="report-source">
        {jobId ? 'Your' : 'Showcase'} {GAME_LABELS[game]} match
      </p>
      {jobId ? (
        <JobView key={jobId} jobId={jobId} />
      ) : report.isPending ? (
        <p>Loading the report…</p>
      ) : report.isError ? (
        <p role="alert">{report.error.message}</p>
      ) : (
        <ReportView key={game} report={report.data} />
      )}
    </div>
  )
}

export default App
