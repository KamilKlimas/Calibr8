import { useState } from 'react'
import type { GameName, Report } from './api/report'
import { useReport } from './api/useReport'
import { FpsBackground } from './components/FpsBackground'
import { GameSwitch } from './components/GameSwitch'
import { HomeGuide } from './components/HomeGuide'
import { HistoryList } from './components/HistoryList'
import { Intro } from './components/Intro'
import { JobView } from './components/JobView'
import { AlertMessage, StatusMessage } from './components/Notice'
import { ReportErrorBoundary } from './components/ReportErrorBoundary'
import { ReportView } from './components/ReportView'
import { RiotIdLookup } from './components/RiotIdLookup'
import { SavedGamesPanel } from './components/SavedGamesPanel'
import { StorageStatus } from './components/StorageStatus'
import { UploadForm } from './components/UploadForm'
import { ValorantMatchForm } from './components/ValorantMatchForm'
import { wipeTo } from './components/wipe'
import { GAME_LABELS, GAME_LOGOS } from './games'
import { historyId } from './history'
import './App.css'

type View = 'home' | 'analyze' | 'history'

type Shown =
  | { kind: 'job'; jobId: string }
  | { kind: 'saved'; report: Report; openedAt: number }
  | null

function focusElement(element: HTMLElement | null) {
  element?.focus()
}

function Showcase({ game }: { game: GameName }) {
  const report = useReport(game)
  if (report.isPending) {
    return <StatusMessage>Loading the report…</StatusMessage>
  }
  if (report.isError) {
    return <AlertMessage title="Report unavailable">{report.error.message}</AlertMessage>
  }
  return <ReportView key={game} report={report.data} />
}

function App() {
  const [game, setGame] = useState<GameName>('cs2')
  const [view, setView] = useState<View>('home')
  const [shown, setShown] = useState<Shown>(null)
  const [introDone, setIntroDone] = useState(false)

  function showGame(next: GameName) {
    function update() {
      setGame(next)
      setShown(null)
      setView('analyze')
    }
    if (view !== 'home') {
      update()
      return
    }
    wipeTo('right', () => {
      update()
      window.scrollTo({ top: 0 })
    })
  }

  function showHome() {
    if (view === 'home') {
      window.scrollTo({ top: 0, behavior: 'smooth' })
      return
    }
    wipeTo('left', () => {
      setView('home')
      window.scrollTo({ top: 0 })
    })
  }

  function showJob(jobId: string) {
    setShown({ kind: 'job', jobId })
  }

  function showSaved(saved: Report) {
    setShown({ kind: 'saved', report: saved, openedAt: Date.now() })
  }

  function openFromHistory(saved: Report) {
    setGame(saved.game)
    showSaved(saved)
    setView('analyze')
  }

  function clearShown() {
    setShown(null)
  }

  const activeSavedId =
    shown?.kind === 'saved'
      ? historyId(shown.report.source, shown.report.model.artifact_id)
      : undefined

  return (
    <div className="app" data-game={view === 'home' ? 'guide' : game}>
      <FpsBackground />
      {introDone ? null : <Intro onDone={() => setIntroDone(true)} />}
      <header className="app-header">
        <h1 className="brand">
          <button type="button" className="brand-link" onClick={showHome}>
            <img src={GAME_LOGOS[game]} alt="" />
            Calibr8
          </button>
        </h1>
        <GameSwitch game={view === 'analyze' ? game : null} onChange={showGame}>
          <button aria-pressed={view === 'home'} onClick={showHome}>
            Guide
          </button>
        </GameSwitch>
      </header>
      {view === 'home' ? <HomeGuide onStart={showGame} /> : null}
      <div className="app-body" hidden={view === 'home'}>
        <SavedGamesPanel
          key={game}
          game={game}
          activeId={activeSavedId}
          onOpen={openFromHistory}
        />
        <main className="app-main">
          <div className="toggle-group" role="group" aria-label="View">
            <button aria-pressed={view === 'analyze'} onClick={() => setView('analyze')}>
              Analyze
            </button>
            <button aria-pressed={view === 'history'} onClick={() => setView('history')}>
              Already analyzed
            </button>
          </div>
          <div className="analyze-view" hidden={view !== 'analyze'}>
            {game === 'cs2' ? (
              <UploadForm onStarted={clearShown} onAccepted={showJob} />
            ) : (
              <>
                <RiotIdLookup
                  onStarted={clearShown}
                  onAccepted={showJob}
                  onOpenSaved={showSaved}
                />
                <ValorantMatchForm
                  onStarted={clearShown}
                  onAccepted={showJob}
                  onOpenSaved={showSaved}
                />
              </>
            )}
            <p
              key={shown?.kind === 'saved' ? shown.openedAt : 'caption'}
              className="report-source"
              tabIndex={shown?.kind === 'saved' ? -1 : undefined}
              ref={shown?.kind === 'saved' ? focusElement : undefined}
            >
              {shown === null ? 'Showcase' : shown.kind === 'saved' ? 'Saved' : 'Your'}{' '}
              {GAME_LABELS[game]} match
            </p>
            {shown?.kind === 'job' ? (
              <JobView key={shown.jobId} jobId={shown.jobId} />
            ) : shown?.kind === 'saved' ? (
              <ReportErrorBoundary
                key={`${historyId(shown.report.source, shown.report.model.artifact_id)}@${shown.openedAt}`}
              >
                <ReportView report={shown.report} />
              </ReportErrorBoundary>
            ) : (
              <Showcase game={game} />
            )}
          </div>
          {view === 'history' ? (
            <>
              <HistoryList onOpen={openFromHistory} />
              <StorageStatus />
            </>
          ) : null}
        </main>
      </div>
    </div>
  )
}

export default App
