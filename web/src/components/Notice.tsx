import type { ReactNode } from 'react'
import './Notice.css'

export function StatusMessage({ children }: { children: ReactNode }) {
  return (
    <p role="status" className="notice notice-status">
      <span className="notice-pulse" aria-hidden="true">
        <span />
        <span />
        <span />
      </span>
      {children}
    </p>
  )
}

type AlertMessageProps = {
  title: string
  children: ReactNode
}

export function AlertMessage({ title, children }: AlertMessageProps) {
  return (
    <div role="alert" className="notice notice-alert">
      <p className="notice-title">{title}</p>
      <p>{children}</p>
    </div>
  )
}
