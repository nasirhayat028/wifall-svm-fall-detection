import { useEffect, useState } from 'react'
import { AppShell } from './components/layout/AppShell'
import type { HealthStatus, NavSection } from './types/dashboard'
import { OverviewView } from './views/OverviewView'
import { DatasetView } from './views/DatasetView'
import { EvaluationView } from './views/EvaluationView'
import { ParticipantsView } from './views/ParticipantsView'
import { ErrorAnalysisView } from './views/ErrorAnalysisView'
import { DatasetReplayView } from './views/DatasetReplayView'

export function App() {
  const [activeSection, setActiveSection] = useState<NavSection>('overview')
  const [health, setHealth] = useState<HealthStatus | null>(null)
  const [apiError, setApiError] = useState<string | null>(null)

  useEffect(() => {
    fetch('/api/health')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json() as Promise<HealthStatus>
      })
      .then(setHealth)
      .catch((err: Error) => setApiError(err.message))
  }, [])

  return (
    <AppShell
      activeSection={activeSection}
      onSelectSection={setActiveSection}
      health={health}
      apiError={apiError}
    >
      {activeSection === 'overview' && <OverviewView />}
      {activeSection === 'dataset' && <DatasetView />}
      {activeSection === 'evaluation' && <EvaluationView />}
      {activeSection === 'participants' && <ParticipantsView />}
      {activeSection === 'error-analysis' && <ErrorAnalysisView />}
      {activeSection === 'replay' && <DatasetReplayView />}
    </AppShell>
  )
}

export default App
