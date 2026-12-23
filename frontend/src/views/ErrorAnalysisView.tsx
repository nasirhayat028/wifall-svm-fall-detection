import { useEffect, useState } from 'react'
import { AlertCircle, Crosshair, FileWarning, XCircle } from 'lucide-react'
import { apiClient } from '../api/client'
import {
  ApiErrorBanner,
  NeuBarChartCard,
  NeuCard,
  NeuStatCard,
  PendingDataState,
  SegmentedGaugeCard,
} from '../components/ui/NeuComponents'
import type { ChartDatum, ErrorAnalysisResponse } from '../types/dashboard'

export function ErrorAnalysisView() {
  const [data, setData] = useState<ErrorAnalysisResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    apiClient
      .getErrorAnalysis(controller.signal)
      .then(setData)
      .catch((err: Error) => {
        if (err.name !== 'AbortError') setError(err.message)
      })
    return () => controller.abort()
  }, [])

  const activityData: ChartDatum[] | undefined = data
    ? data.prediction_errors.per_activity.map((a) => ({
        name: a.activity,
        value: Number(((a.error_rate ?? 0) * 100).toFixed(2)),
      }))
    : undefined

  const featureEffectData: ChartDatum[] | undefined = data
    ? Object.entries(data.pooled_feature_diagnostics)
        .filter(([, stats]) => stats.cohens_d !== null)
        .sort((a, b) => Math.abs(b[1].cohens_d ?? 0) - Math.abs(a[1].cohens_d ?? 0))
        .slice(0, 8)
        .map(([name, stats]) => ({
          name: name.replace('window_', '').replace('packet_mean_', 'pm_'),
          value: Number(Math.abs(stats.cohens_d ?? 0).toFixed(3)),
        }))
    : undefined

  const ds = data?.decision_score_diagnostics
  const weakestFallPid = data?.prediction_errors.weakest_fall_participants[0]
  const weakestFallRow = data?.prediction_errors.per_participant.find(
    (p) => p.participant_id === weakestFallPid,
  )

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <NeuStatCard
          featured
          label="Recordings With Errors"
          value={
            data
              ? `${data.recording_errors_summary.recordings_with_any_error} / ${data.recording_errors_summary.total_recordings}`
              : null
          }
          icon={<FileWarning className="w-4 h-4" />}
          hint="Any window or recording error"
        />
        <NeuStatCard
          label="Near-Threshold Windows"
          value={ds ? ds.near_threshold_count.toLocaleString() : null}
          iconTone="dark"
          icon={<Crosshair className="w-4 h-4" />}
          hint={
            ds
              ? `${((ds.near_threshold_fraction ?? 0) * 100).toFixed(1)}% within |score| <= ${ds.near_threshold}`
              : undefined
          }
        />
        <NeuStatCard
          label="Weakest Fall Participant"
          value={
            weakestFallRow
              ? `${weakestFallRow.participant_id} (${((weakestFallRow.fnr ?? 0) * 100).toFixed(1)}%)`
              : null
          }
          iconTone="blue"
          icon={<AlertCircle className="w-4 h-4" />}
          hint="Highest FNR in LOPO"
        />
        <NeuStatCard
          label="Incorrect Windows"
          value={ds ? ds.incorrect_windows.count.toLocaleString() : null}
          iconTone="blue"
          icon={<XCircle className="w-4 h-4" />}
          hint={data ? `Out of ${data.window_count.toLocaleString()} total windows` : undefined}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <NeuBarChartCard
          className="lg:col-span-8"
          title="Top Feature Effect Sizes (|Cohen's d|)"
          subtitle="Pooled Fall vs Non-Fall separation across 22 window features"
          data={featureEffectData}
          primaryLabel="|Cohen's d|"
        />
        <div className="lg:col-span-4">
          <SegmentedGaugeCard
            title="Near-Threshold Share"
            subtitle="Windows with |decision_score| <= 0.5"
            percentage={
              ds?.near_threshold_fraction !== null && ds?.near_threshold_fraction !== undefined
                ? ds.near_threshold_fraction * 100
                : null
            }
            centerLabel="Near Zero Margin"
            leftTile={{
              label: 'Correct Score Mean',
              value: ds?.correct_windows.mean?.toFixed(4) ?? 'N/A',
            }}
            rightTile={{
              label: 'Error Score Mean',
              value: ds?.incorrect_windows.mean?.toFixed(4) ?? 'N/A',
            }}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <NeuBarChartCard
          title="Per-Activity Error Rates (%)"
          subtitle="Window error rate across Fall, Jump, sit, stand, walk"
          data={activityData}
          primaryLabel="Error Rate (%)"
        />
        <NeuCard
          title="Decision-Score Distribution Summary"
          subtitle="Correct vs incorrect window LinearSVC decision scores"
        >
          {!ds ? (
            <PendingDataState heightClass="h-44" />
          ) : (
            <div className="grid grid-cols-1 gap-3 text-sm">
              {[
                { label: 'Correctly Classified Windows', stats: ds.correct_windows },
                { label: 'Misclassified Windows', stats: ds.incorrect_windows },
              ].map(({ label, stats }) => (
                <div key={label} className="neu-inset p-4 space-y-2">
                  <p className="font-semibold text-[#111827]">
                    {label} ({stats.count.toLocaleString()})
                  </p>
                  <div className="grid grid-cols-2 gap-2 text-xs text-[#6B7280] tabular-nums">
                    <span>Mean: {stats.mean?.toFixed(4) ?? 'N/A'}</span>
                    <span>Std: {stats.std?.toFixed(4) ?? 'N/A'}</span>
                    <span>Median: {stats.median?.toFixed(4) ?? 'N/A'}</span>
                    <span>
                      Range: [{stats.min?.toFixed(3) ?? 'N/A'}, {stats.max?.toFixed(3) ?? 'N/A'}]
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </NeuCard>
      </div>
    </div>
  )
}
