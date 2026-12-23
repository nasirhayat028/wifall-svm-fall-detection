import { useEffect, useMemo, useState } from 'react'
import { Activity, CheckCircle2, Gauge, Pause, Play, SkipBack, SkipForward, Timer } from 'lucide-react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { apiClient } from '../api/client'
import {
  ApiErrorBanner,
  NeuButton,
  NeuCard,
  NeuSelect,
  NeuStatCard,
  PendingDataState,
} from '../components/ui/NeuComponents'
import type { ReplayRecordingItem, ReplayRecordingResponse } from '../types/dashboard'

export function DatasetReplayView() {
  const [modelType, setModelType] = useState<'baseline' | 'tuned'>('baseline')
  const [recordings, setRecordings] = useState<ReplayRecordingItem[]>([])
  const [loadingList, setLoadingList] = useState(true)
  const [loadingReplay, setLoadingReplay] = useState(false)
  const [participantId, setParticipantId] = useState('')
  const [recordingId, setRecordingId] = useState('')
  const [replay, setReplay] = useState<ReplayRecordingResponse | null>(null)
  const [windowIndex, setWindowIndex] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    setLoadingList(true)
    setError(null)
    setIsPlaying(false)
    setReplay(null)

    apiClient
      .getReplayRecordings(modelType, controller.signal)
      .then((res) => {
        setRecordings(res.recordings)
        if (res.recordings.length > 0) {
          const first = res.recordings[0]
          setParticipantId((prev) =>
            res.recordings.some((r) => r.participant_id === prev) ? prev : first.participant_id,
          )
        } else {
          setParticipantId('')
          setRecordingId('')
        }
      })
      .catch((err: Error) => {
        if (err.name !== 'AbortError') setError(err.message)
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingList(false)
      })

    return () => controller.abort()
  }, [modelType])

  const participants = useMemo(
    () => Array.from(new Set(recordings.map((r) => r.participant_id))),
    [recordings],
  )

  const participantRecordings = useMemo(
    () => recordings.filter((r) => r.participant_id === participantId),
    [recordings, participantId],
  )

  useEffect(() => {
    if (participantRecordings.length === 0) return
    if (!participantRecordings.some((r) => r.recording_id === recordingId)) {
      setRecordingId(participantRecordings[0].recording_id)
    }
  }, [participantRecordings, recordingId])

  useEffect(() => {
    if (!participantId || !recordingId) return
    if (!participantRecordings.some((r) => r.recording_id === recordingId)) return

    const controller = new AbortController()
    setLoadingReplay(true)
    setError(null)
    setIsPlaying(false)
    setWindowIndex(0)

    apiClient
      .getReplayRecording(modelType, participantId, recordingId, controller.signal)
      .then(setReplay)
      .catch((err: Error) => {
        if (err.name !== 'AbortError') {
          setReplay(null)
          setError(err.message)
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingReplay(false)
      })

    return () => controller.abort()
  }, [modelType, participantId, recordingId, participantRecordings])

  useEffect(() => {
    if (!isPlaying || !replay || replay.windows.length === 0) return
    const id = window.setInterval(() => {
      setWindowIndex((prev) => {
        if (prev + 1 >= replay.windows.length) {
          setIsPlaying(false)
          return prev
        }
        return prev + 1
      })
    }, 600)
    return () => window.clearInterval(id)
  }, [isPlaying, replay])

  const currentWindow = replay?.windows[windowIndex] ?? null

  const timelineData = useMemo(
    () =>
      replay?.windows.map((w) => ({
        window: `${w.unit_start}-${w.unit_end}`,
        score: Number(w.decision_score.toFixed(4)),
      })) ?? [],
    [replay],
  )

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <NeuStatCard
          featured
          label="Current Window"
          value={currentWindow ? `[${currentWindow.unit_start}, ${currentWindow.unit_end})` : null}
          icon={<Timer className="w-4 h-4" />}
          hint={replay ? `Window ${windowIndex + 1} of ${replay.windows.length}` : 'Packet range'}
        />
        <NeuStatCard
          label="Predicted Label"
          value={currentWindow ? (currentWindow.predicted_label === 1 ? 'Fall (1)' : 'Non-Fall (0)') : null}
          iconTone="dark"
          icon={<Activity className="w-4 h-4" />}
          hint={`Model: ${modelType}`}
        />
        <NeuStatCard
          label="True Label"
          value={currentWindow ? (currentWindow.true_label === 1 ? 'Fall (1)' : 'Non-Fall (0)') : null}
          iconTone="blue"
          icon={<CheckCircle2 className="w-4 h-4" />}
          hint={replay ? `Activity: ${replay.activity}` : undefined}
        />
        <NeuStatCard
          label="Decision Score"
          value={currentWindow ? currentWindow.decision_score.toFixed(4) : null}
          iconTone="blue"
          icon={<Gauge className="w-4 h-4" />}
          hint="Signed distance (threshold = 0)"
        />
      </div>

      <NeuCard
        title="Recorded Dataset Replay Controls"
        subtitle="Window-level playback of held-out LOPO predictions — NOT live WiFi CSI detection"
      >
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-5">
          <NeuSelect
            label="Participant"
            value={participantId}
            onChange={setParticipantId}
            options={
              participants.length > 0
                ? participants.map((p) => ({ value: p, label: p }))
                : [{ value: '', label: loadingList ? 'Loading...' : 'No participants' }]
            }
            disabled={loadingList || participants.length === 0}
          />
          <NeuSelect
            label="Recording"
            value={recordingId}
            onChange={setRecordingId}
            options={
              participantRecordings.length > 0
                ? participantRecordings.map((r) => ({
                    value: r.recording_id,
                    label: `${r.activity} · ${r.recording_id} (${r.window_count}w)`,
                  }))
                : [{ value: '', label: loadingList ? 'Loading...' : 'No recordings' }]
            }
            disabled={loadingList || participantRecordings.length === 0}
          />
          <NeuSelect
            label="Model Artifact"
            value={modelType}
            onChange={(val) => setModelType(val as 'baseline' | 'tuned')}
            options={[
              { value: 'baseline', label: 'Phase 6 Baseline (LinearSVC C=1.0)' },
              { value: 'tuned', label: 'Phase 9 Nested Tuned (LinearSVC)' },
            ]}
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <NeuButton
            disabled={loadingReplay || !replay || windowIndex <= 0}
            onClick={() => {
              setIsPlaying(false)
              setWindowIndex((i) => Math.max(0, i - 1))
            }}
          >
            <SkipBack className="w-4 h-4" />
            Previous
          </NeuButton>
          <NeuButton
            variant="primary"
            disabled={loadingReplay || !replay || replay.windows.length === 0}
            onClick={() => setIsPlaying((p) => !p)}
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            {isPlaying ? 'Pause' : 'Play'}
          </NeuButton>
          <NeuButton
            disabled={loadingReplay || !replay || windowIndex >= replay.windows.length - 1}
            onClick={() => {
              setIsPlaying(false)
              setWindowIndex((i) => Math.min((replay?.windows.length ?? 1) - 1, i + 1))
            }}
          >
            Next
            <SkipForward className="w-4 h-4" />
          </NeuButton>
        </div>
      </NeuCard>

      <NeuCard
        title="Window Decision-Score Timeline"
        subtitle="Held-out window predictions across the selected recording"
      >
        {loadingReplay || !replay ? (
          <PendingDataState
            heightClass="h-60"
            message={
              loadingReplay
                ? 'Loading recording windows...'
                : 'Select a participant and recording to inspect window predictions.'
            }
          />
        ) : replay.windows.length === 0 ? (
          <PendingDataState heightClass="h-60" message="No windows available for this recording." />
        ) : (
          <div className="h-60 w-full min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={timelineData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#F1F3F7" vertical={false} />
                <XAxis
                  dataKey="window"
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: '#6B7280', fontSize: 11 }}
                />
                <YAxis
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: '#6B7280', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    border: '1px solid #E5E7EB',
                    borderRadius: '12px',
                    boxShadow: '0 8px 24px rgba(17, 24, 39, 0.08)',
                    fontSize: '12px',
                  }}
                />
                <ReferenceLine y={0} stroke="#6B7280" strokeDasharray="4 4" />
                <Line
                  type="monotone"
                  dataKey="score"
                  name="Decision Score"
                  stroke="#2563EB"
                  strokeWidth={2}
                  dot={{ r: 3, fill: '#2563EB' }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </NeuCard>
    </div>
  )
}
