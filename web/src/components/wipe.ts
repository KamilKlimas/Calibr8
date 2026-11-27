import { flushSync } from 'react-dom'

export type WipeDirection = 'left' | 'right'

export function wipeTo(direction: WipeDirection, update: () => void) {
  if (
    !('startViewTransition' in document) ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  ) {
    update()
    return
  }
  const root = document.documentElement
  root.dataset.gameWipe = direction
  const transition = document.startViewTransition(() => {
    flushSync(update)
  })
  void transition.finished.finally(() => {
    delete root.dataset.gameWipe
  })
}
