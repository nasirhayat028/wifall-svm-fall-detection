import { useEffect, useState } from 'react'
import { ArrowRight, Cpu, Database, Layers, ShieldCheck } from 'lucide-react'
import { apiClient } from '../api/client'
import {
  ApiErrorBanner,
  NeuBarChartCard,
  NeuCard,
  NeuStatCard,
  PendingDataState,
  SegmentedGaugeCard,
} from '../components/ui/NeuComponents'
import type { ChartDatum, OverviewResponse } from '../types/dashboard'

const PIPELINE_STEPS = [
  { title: 'Raw CSI', detail: '104 values / packet' },
  { title: '50×104 Windowing', detail: 'Stride 25, per-recording' },
  { title: '22 Statistical Features', detail: '16 window + 6 temporal' },
  { title: 'StandardScaler + LinearSVC', detail: 'LOPO train-only scaling' },
  { title: 'Fall / Non-Fall', detail: 'Binary decision & score' },
]

function pct(value: number | null | undefined): string {
  if (value === null || value === undefined) return 'N/A'
  return `${(value * 100).toFixed(2)}%`
}

export function OverviewView() {
  const [data, setData] = useState<OverviewResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    apiClient
      .getOverview(controller.signal)
      .then(setData)
      .catch((err: Error) => {
        if (err.name !== 'AbortError') setError(err.message)
      })
    return () => controller.abort()
  }, [])

  const sm = data?.tuned.baseline_comparison?.summary_metrics
  const baselineMacroVal = data?.baseline.window_level_participant_macro?.balanced_accuracy
  const tunedMacroVal = sm?.window_participant_macro_balanced_accuracy?.tuned

  const performanceChartData: ChartDatum[] | undefined = sm
    ? [
        {
          name: 'Win Pooled',
          value: Number(((sm.window_pooled_balanced_accuracy?.baseline ?? 0) * 100).toFixed(2)),
          secondary: Number(((sm.window_pooled_balanced_accuracy?.tuned ?? 0) * 100).toFixed(2)),
        },
        {
          name: 'Win Macro',
          value: Number(
            ((sm.window_participant_macro_balanced_accuracy?.baseline ?? 0) * 100).toFixed(2),
          ),
          secondary: Number(
            ((sm.window_participant_macro_balanced_accuracy?.tuned ?? 0) * 100).toFixed(2),
          ),
        },
        {
          name: 'Rec Majority',
          value: Number(
            (
              (sm.recording_majority_vote_participant_macro_balanced_accuracy?.baseline ?? 0) * 100
            ).toFixed(2),
          ),
          secondary: Number(
            (
              (sm.recording_majority_vote_participant_macro_balanced_accuracy?.tuned ?? 0) * 100
            ).toFixed(2),
          ),
        },
        {
          name: 'Rec Mean',
          value: Number(
            (
              (sm.recording_mean_score_participant_macro_balanced_accuracy?.baseline ?? 0) * 100
            ).toFixed(2),
          ),
          secondary: Number(
            (
              (sm.recording_mean_score_participant_macro_balanced_accuracy?.tuned ?? 0) * 100
            ).toFixed(2),
          ),
        },
      ]
    : undefined

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      {/* Top 4 KPI Cards (1 Featured Blue + 3 White) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <NeuStatCard
          featured
          label="Total Recordings"
          value={data ? data.dataset.total_csv_recordings.toLocaleString() : null}
          badge={data ? `${data.dataset.binary_recordings.fall} Fall` : undefined}
          icon={<Database className="w-4 h-4" />}
          hint={data ? `${data.dataset.total_packet_rows.toLocaleString()} CSI packets` : undefined}
        />
        <NeuStatCard
          label="Participants"
          value={data ? data.dataset.participant_count : null}
          iconTone="dark"
          icon={<Layers className="w-4 h-4" />}
          hint="Leave-One-Participant-Out folds"
        />
        <NeuStatCard
          label="Baseline Window Macro"
          value={data ? pct(baselineMacroVal) : null}
          iconTone="blue"
          icon={<Cpu className="w-4 h-4" />}
          hint={
            data
              ? `Pooled: ${pct(data.baseline.window_level_pooled?.balanced_accuracy)}`
              : undefined
          }
        />
        <NeuStatCard
          label="Tuned Window Macro"
          value={data ? pct(tunedMacroVal) : null}
          iconTone="blue"
          icon={<ShieldCheck className="w-4 h-4" />}
          hint={
            sm?.window_participant_macro_balanced_accuracy?.diff !== null &&
            sm?.window_participant_macro_balanced_accuracy?.diff !== undefined
              ? `Diff vs baseline: ${(sm.window_participant_macro_balanced_accuracy.diff * 100).toFixed(2)}%`
              : undefined
          }
        />
      </div>

      {/* Main Asymmetric 8/4 Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <NeuBarChartCard
          className="lg:col-span-8"
          title="Baseline vs Tuned Balanced Accuracy (%)"
          subtitle="Held-out LOPO evaluation across window and recording aggregation units"
          data={performanceChartData}
          primaryLabel="Baseline (%)"
          secondaryLabel="Tuned (%)"
        />
        <div className="lg:col-span-4">
          <SegmentedGaugeCard
            title="Baseline Window Balance"
            subtitle="Equal participant weight (10 folds)"
            percentage={
              baselineMacroVal !== null && baselineMacroVal !== undefined
                ? baselineMacroVal * 100
                : null
            }
            centerLabel="Participant Macro"
            leftTile={{
              label: 'Baseline Pooled',
              value: data ? pct(data.baseline.window_level_pooled?.balanced_accuracy) : 'N/A',
            }}
            rightTile={{
              label: 'Evaluated Windows',
              value: data ? data.baseline.prediction_count.toLocaleString() : 'N/A',
            }}
          />
        </div>
      </div>

      {/* Bottom Pipeline & Experiment Summary */}
      <NeuCard
        title="Leakage-Safe ML Pipeline Architecture"
        subtitle="Recording-boundary-safe windowing and train-only StandardScaler fitting"
      >
        <div className="flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-3">
          {PIPELINE_STEPS.map((step, idx) => (
            <div key={step.title} className="flex items-center gap-3 flex-1">
              <div className="neu-inset p-4 flex-1 text-center">
                <p className="text-[11px] font-bold text-[#2563EB] uppercase tracking-wider">
                  Step {idx + 1}
                </p>
                <p className="text-sm font-semibold text-[#111827] mt-1">{step.title}</p>
                <p className="text-xs text-[#6B7280] mt-0.5">{step.detail}</p>
              </div>
              {idx < PIPELINE_STEPS.length - 1 && (
                <ArrowRight className="hidden lg:block w-4 h-4 text-[#6B7280] shrink-0" />
              )}
            </div>
          ))}
        </div>
        {data && (
          <div className="mt-4 pt-4 border-t border-[#E5E7EB] flex flex-wrap items-center justify-between gap-3 text-xs text-[#6B7280]">
            <span>
              Selected C across 10 outer folds:{' '}
              <strong className="text-[#111827]">
                {Object.entries(data.tuned.selected_c_distribution)
                  .map(([c, n]) => `C=${c} (${n})`)
                  .join(', ')}
              </strong>
            </span>
            <span>
              Activities: <strong className="text-[#111827]">{data.dataset.activity_folders.join(', ')}</strong>
            </span>
          </div>
        )}
        {!data && <PendingDataState heightClass="h-16 mt-4" />}
      </NeuCard>
    </div>
  )
}
