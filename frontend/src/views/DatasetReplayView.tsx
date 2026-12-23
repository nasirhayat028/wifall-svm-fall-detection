import { useEffect, useMemo, useState } from 'react'
import { Pause, Play, SkipBack, SkipForward } from 'lucide-react'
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
  const [participantId, setParticipantId] = useState('')
  const [recordingId, setRecordingId] = useState('')
  const [replay, setReplay] = useState<ReplayRecordingResponse | null>(null)
  const [windowIndex, setWindowIndex] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setError(null)
    apiClient
      .getReplayRecordings(modelType)
      .then((res) => {
        setRecordings(res.recordings)
        if (res.recordings.length > 0) {
          const first = res.recordings[0]
          setParticipantId((prev) =>
            res.recordings.some((r) => r.participant_id === prev) ? prev : first.participant_id,
          )
        }
      })
      .catch((err: Error) => setError(err.message))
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
    setIsPlaying(false)
    setWindowIndex(0)
    apiClient
      .getReplayRecording(modelType, participantId, recordingId)
      .then(setReplay)
      .catch((err: Error) => setError(err.message))
  }, [modelType, participantId, recordingId])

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
      replay?.windows.map((w, idx) => ({
        window: `${w.unit_start}-${w.unit_end}`,
        score: Number(w.decision_score.toFixed(4)),
        active: idx === windowIndex ? w.decision_score : null,
      })) ?? [],
    [replay, windowIndex],
  )

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <NeuCard
        title="Dataset Replay Controls"
        subtitle="Recorded Dataset Replay — window-level playback of held-out LOPO predictions (not live WiFi CSI detection)"
      >
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-5">
          <NeuSelect
            label="Participant"
            value={participantId}
            onChange={setParticipantId}
            options={
              participants.length > 0
                ? participants.map((p) => ({ value: p, label: p }))
                : [{ value: '', label: 'Loading...' }]
            }
            disabled={participants.length === 0}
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
                : [{ value: '', label: 'Loading...' }]
            }
            disabled={participantRecordings.length === 0}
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
            disabled={!replay || windowIndex <= 0}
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
            disabled={!replay || replay.windows.length === 0}
            onClick={() => setIsPlaying((p) => !p)}
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            {isPlaying ? 'Pause' : 'Play'}
          </NeuButton>
          <NeuButton
            disabled={!replay || windowIndex >= replay.windows.length - 1}
            onClick={() => {
              setIsPlaying(false)
              setWindowIndex((i) => Math.min((replay?.windows.length ?? 1) - 1, i + 1))
            }}
          >
            Next
            <SkipForward className="w-4 h-4" />
          </NeuButton>
          {replay && (
            <span className="text-xs text-[#737B8C] ml-2">
              Window {windowIndex + 1} of {replay.windows.length} ({replay.activity})
            </span>
          )}
        </div>
      </NeuCard>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-5">
        <NeuStatCard
          label="Current Window"
          value={currentWindow ? `[${currentWindow.unit_start}, ${currentWindow.unit_end})` : null}
          hint="Packet range"
        />
        <NeuStatCard
          label="Predicted vs True Label"
          value={
            currentWindow
              ? `${currentWindow.predicted_label === 1 ? 'Fall' : 'Non-Fall'} / ${currentWindow.true_label === 1 ? 'Fall' : 'Non-Fall'}`
              : null
          }
          hint="Binary Fall (1) / Non-Fall (0)"
        />
        <NeuStatCard
          label="Decision Score"
          value={currentWindow ? currentWindow.decision_score.toFixed(4) : null}
          hint="LinearSVC signed distance (threshold = 0)"
        />
      </div>

      <NeuCard
        title="Window Decision-Score Timeline"
        subtitle="Held-out window predictions across the selected recording"
      >
        {!replay ? (
          <PendingDataState heightClass="h-60" />
        ) : (
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={timelineData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E5ED" />
                <XAxis dataKey="window" tick={{ fill: '#737B8C', fontSize: 11 }} />
                <YAxis tick={{ fill: '#737B8C', fontSize: 11 }} />
                <Tooltip />
                <ReferenceLine y={0} stroke="#737B8C" strokeDasharray="4 4" />
                <Line
                  type="monotone"
                  dataKey="score"
                  name="Decision Score"
                  stroke="#3369B9"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </NeuCard>
    </div>
  )
}
