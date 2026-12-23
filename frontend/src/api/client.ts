import type {
  DatasetResponse,
  ErrorAnalysisResponse,
  EvaluationResponse,
  HealthStatus,
  OverviewResponse,
  ParticipantsResponse,
  ReplayRecordingItem,
  ReplayRecordingResponse,
} from '../types/dashboard'

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url)
  const payload = await res.json().catch(() => ({}))
  if (!res.ok) {
    const msg =
      typeof payload?.error === 'string'
        ? payload.error
        : `Request failed with HTTP ${res.status}`
    throw new Error(msg)
  }
  return payload as T
}

export const apiClient = {
  getHealth: () => fetchJson<HealthStatus>('/api/health'),
  getOverview: () => fetchJson<OverviewResponse>('/api/overview'),
  getDataset: () => fetchJson<DatasetResponse>('/api/dataset'),
  getEvaluation: () => fetchJson<EvaluationResponse>('/api/evaluation'),
  getParticipants: () => fetchJson<ParticipantsResponse>('/api/participants'),
  getErrorAnalysis: () => fetchJson<ErrorAnalysisResponse>('/api/error-analysis'),
  getReplayRecordings: (model: 'baseline' | 'tuned') =>
    fetchJson<{ model: 'baseline' | 'tuned'; recordings: ReplayRecordingItem[] }>(
      `/api/replay/recordings?model=${encodeURIComponent(model)}`,
    ),
  getReplayRecording: (
    model: 'baseline' | 'tuned',
    participantId: string,
    recordingId: string,
  ) =>
    fetchJson<ReplayRecordingResponse>(
      `/api/replay/recording?model=${encodeURIComponent(model)}&participant_id=${encodeURIComponent(participantId)}&recording_id=${encodeURIComponent(recordingId)}`,
    ),
}
