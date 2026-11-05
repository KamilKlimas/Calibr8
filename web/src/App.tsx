import { useEffect, useState } from 'react'
import { fetchReport } from './api/fetchReport'
import type { GameName, Report } from './api/report'
import { GameSwitch } from './components/GameSwitch'
import { ReportView } from './components/ReportView'
import { GAME_LABELS, SHOWCASE_GAME_ID } from './games'

type Loaded =
  | { readonly game: GameName; readonly status: 'done'; readonly report: Report }
  | { readonly game: GameName; readonly status: 'failed'; readonly message: string }

function App() {
  const [game, setGame] = useState<GameName>('cs2')
  const [loaded, setLoaded] = useState<Loaded | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    fetchReport(game, SHOWCASE_GAME_ID[game], controller.signal).then(
      (report) => {
        if (!controller.signal.aborted) setLoaded({ game, status: 'done', report })
      },
      (error: unknown) => {
        if (controller.signal.aborted) return
        const message = error instanceof Error ? error.message : String(error)
        setLoaded({ game, status: 'failed', message })
      },
    )
    return () => controller.abort()
  }, [game])

  const current = loaded?.game === game ? loaded : null

  return (
    <>
      <header>
        <h1>WinProb: {GAME_LABELS[game]}</h1>
        <GameSwitch game={game} onChange={setGame} />
      </header>
      {current === null ? (
        <p>Loading the report…</p>
      ) : current.status === 'failed' ? (
        <p role="alert">{current.message}</p>
      ) : (
        <ReportView key={game} report={current.report} />
      )}
    </>
  )
}

export default App
