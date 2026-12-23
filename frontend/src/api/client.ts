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

async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal })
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
  getHealth: (signal?: AbortSignal) => fetchJson<HealthStatus>('/api/health', signal),
  getOverview: (signal?: AbortSignal) => fetchJson<OverviewResponse>('/api/overview', signal),
  getDataset: (signal?: AbortSignal) => fetchJson<DatasetResponse>('/api/dataset', signal),
  getEvaluation: (signal?: AbortSignal) => fetchJson<EvaluationResponse>('/api/evaluation', signal),
  getParticipants: (signal?: AbortSignal) => fetchJson<ParticipantsResponse>('/api/participants', signal),
  getErrorAnalysis: (signal?: AbortSignal) => fetchJson<ErrorAnalysisResponse>('/api/error-analysis', signal),
  getReplayRecordings: (model: 'baseline' | 'tuned', signal?: AbortSignal) =>
    fetchJson<{ model: 'baseline' | 'tuned'; recordings: ReplayRecordingItem[] }>(
      `/api/replay/recordings?model=${encodeURIComponent(model)}`,
      signal,
    ),
  getReplayRecording: (
    model: 'baseline' | 'tuned',
    participantId: string,
    recordingId: string,
    signal?: AbortSignal,
  ) =>
    fetchJson<ReplayRecordingResponse>(
      `/api/replay/recording?model=${encodeURIComponent(model)}&participant_id=${encodeURIComponent(participantId)}&recording_id=${encodeURIComponent(recordingId)}`,
      signal,
    ),
}
