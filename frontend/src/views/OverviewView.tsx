import { useEffect, useState } from 'react'
import { ArrowRight, Cpu, Database, Layers, ShieldCheck } from 'lucide-react'
import { apiClient } from '../api/client'
import { ApiErrorBanner, NeuCard, NeuStatCard, PendingDataState } from '../components/ui/NeuComponents'
import type { OverviewResponse } from '../types/dashboard'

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
    apiClient.getOverview().then(setData).catch((err: Error) => setError(err.message))
  }, [])

  const tunedMacro =
    data?.tuned.baseline_comparison?.summary_metrics?.window_participant_macro_balanced_accuracy?.tuned

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <NeuStatCard
          label="Total Recordings"
          value={data ? data.dataset.total_csv_recordings.toLocaleString() : null}
          icon={<Database className="w-4 h-4" />}
          hint="WiFall dataset recordings"
        />
        <NeuStatCard
          label="Participants"
          value={data ? data.dataset.participant_count : null}
          icon={<Layers className="w-4 h-4" />}
          hint="Leave-One-Participant-Out"
        />
        <NeuStatCard
          label="Baseline Macro Bal. Acc."
          value={data ? pct(data.baseline.window_level_participant_macro?.balanced_accuracy) : null}
          icon={<Cpu className="w-4 h-4" />}
          hint="Window-level participant macro"
        />
        <NeuStatCard
          label="Tuned Macro Bal. Acc."
          value={data ? pct(tunedMacro) : null}
          icon={<ShieldCheck className="w-4 h-4" />}
          hint="Nested GroupKFold LinearSVC"
        />
      </div>

      <NeuCard
        title="Project Introduction & Objective"
        subtitle="Academic demonstration of leakage-safe WiFi CSI binary fall detection"
      >
        <p className="text-sm text-[#252B3A] leading-relaxed">
          WiFall Sentinel demonstrates a reproducible, participant-aware Support Vector Machine
          (LinearSVC) pipeline for binary fall detection (<strong>Fall</strong> vs{' '}
          <strong>Non-Fall</strong>: Jump, sit, stand, walk) using Channel State Information (CSI)
          recordings. All evaluations use Leave-One-Participant-Out (LOPO) cross-validation with
          strictly train-only <code className="text-[#3369B9]">StandardScaler</code> fitting.
        </p>
      </NeuCard>

      <NeuCard
        title="ML Pipeline Architecture"
        subtitle="Recording-boundary-safe windowing and leakage-free LOPO evaluation"
      >
        <div className="flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-3">
          {PIPELINE_STEPS.map((step, idx) => (
            <div key={step.title} className="flex items-center gap-3 flex-1">
              <div className="neu-inset p-4 flex-1 text-center">
                <p className="text-xs font-bold text-[#3369B9] uppercase tracking-wider">
                  Step {idx + 1}
                </p>
                <p className="text-sm font-semibold text-[#252B3A] mt-1">
                  {step.title}
                </p>
                <p className="text-xs text-[#737B8C] mt-0.5">{step.detail}</p>
              </div>
              {idx < PIPELINE_STEPS.length - 1 && (
                <ArrowRight className="hidden lg:block w-4 h-4 text-[#737B8C] shrink-0" />
              )}
            </div>
          ))}
        </div>
      </NeuCard>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <NeuCard
          title="Dataset & Experiment Summary"
          subtitle="From outputs/dataset/dataset_inspection.json & outputs/baseline/run_summary.json"
        >
          {!data ? (
            <PendingDataState heightClass="h-40" />
          ) : (
            <dl className="grid grid-cols-2 gap-4 text-sm">
              <div className="neu-inset p-3.5">
                <dt className="text-xs text-[#737B8C]">Total Packet Rows</dt>
                <dd className="font-semibold text-[#252B3A] mt-0.5">
                  {data.dataset.total_packet_rows.toLocaleString()}
                </dd>
              </div>
              <div className="neu-inset p-3.5">
                <dt className="text-xs text-[#737B8C]">Evaluated Windows</dt>
                <dd className="font-semibold text-[#252B3A] mt-0.5">
                  {data.baseline.prediction_count.toLocaleString()}
                </dd>
              </div>
              <div className="neu-inset p-3.5">
                <dt className="text-xs text-[#737B8C]">Binary Recordings</dt>
                <dd className="font-semibold text-[#252B3A] mt-0.5">
                  {data.dataset.binary_recordings.fall} Fall / {data.dataset.binary_recordings.non_fall} Non-Fall
                </dd>
              </div>
              <div className="neu-inset p-3.5">
                <dt className="text-xs text-[#737B8C]">Outer Folds</dt>
                <dd className="font-semibold text-[#252B3A] mt-0.5">
                  {data.baseline.fold_count} LOPO folds
                </dd>
              </div>
            </dl>
          )}
        </NeuCard>

        <NeuCard
          title="Model Performance Summary"
          subtitle="From outputs/evaluation/evaluation_report.json & outputs/tuned/tuning_summary.json"
        >
          {!data ? (
            <PendingDataState heightClass="h-40" />
          ) : (
            <dl className="grid grid-cols-2 gap-4 text-sm">
              <div className="neu-inset p-3.5">
                <dt className="text-xs text-[#737B8C]">Baseline Window Pooled</dt>
                <dd className="font-semibold text-[#252B3A] mt-0.5">
                  {pct(data.baseline.window_level_pooled?.balanced_accuracy)}
                </dd>
              </div>
              <div className="neu-inset p-3.5">
                <dt className="text-xs text-[#737B8C]">Baseline Window Macro</dt>
                <dd className="font-semibold text-[#252B3A] mt-0.5">
                  {pct(data.baseline.window_level_participant_macro?.balanced_accuracy)}
                </dd>
              </div>
              <div className="neu-inset p-3.5">
                <dt className="text-xs text-[#737B8C]">Tuned Window Macro</dt>
                <dd className="font-semibold text-[#252B3A] mt-0.5">
                  {pct(tunedMacro)}
                </dd>
              </div>
              <div className="neu-inset p-3.5">
                <dt className="text-xs text-[#737B8C]">Selected C Values</dt>
                <dd className="font-semibold text-[#252B3A] mt-0.5">
                  {Object.entries(data.tuned.selected_c_distribution)
                    .map(([c, n]) => `C=${c} (${n})`)
                    .join(', ')}
                </dd>
              </div>
            </dl>
          )}
        </NeuCard>
      </div>
    </div>
  )
}
