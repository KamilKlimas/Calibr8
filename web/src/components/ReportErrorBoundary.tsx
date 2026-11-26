import { Component, type ReactNode } from 'react'
import { AlertMessage } from './Notice'

type ReportErrorBoundaryProps = {
  children: ReactNode
}

type ReportErrorBoundaryState = {
  error: Error | null
}

export class ReportErrorBoundary extends Component<
  ReportErrorBoundaryProps,
  ReportErrorBoundaryState
> {
  state: ReportErrorBoundaryState = { error: null }

  static getDerivedStateFromError(error: unknown): ReportErrorBoundaryState {
    return { error: error instanceof Error ? error : new Error(String(error)) }
  }

  render() {
    if (this.state.error !== null) {
      return (
        <AlertMessage title="This saved report cannot be shown">
          {this.state.error.message}
        </AlertMessage>
      )
    }
    return this.props.children
  }
}
