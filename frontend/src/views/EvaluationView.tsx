import { useEffect, useState } from 'react'
import { BarChart3, CheckCircle2, Layers, TrendingUp } from 'lucide-react'
import { apiClient } from '../api/client'
import {
  ApiErrorBanner,
  NeuBarChartCard,
  NeuCard,
  NeuStatCard,
  PendingDataState,
  SegmentedGaugeCard,
} from '../components/ui/NeuComponents'
import type { ChartDatum, EvaluationResponse, MetricRow } from '../types/dashboard'

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined) return 'N/A'
  return `${(v * 100).toFixed(2)}%`
}

export function EvaluationView() {
  const [data, setData] = useState<EvaluationResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    apiClient
      .getEvaluation(controller.signal)
      .then(setData)
      .catch((err: Error) => {
        if (err.name !== 'AbortError') setError(err.message)
      })
    return () => controller.abort()
  }, [])

  const sm = data?.tuned_comparison?.summary_metrics

  const baselineVsTunedData: ChartDatum[] | undefined = sm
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

  const rows: { label: string; row: MetricRow }[] = data
    ? [
        { label: 'Window — Pooled', row: data.baseline.window_level.pooled },
        { label: 'Window — Participant Macro', row: data.baseline.window_level.participant_macro },
        {
          label: 'Recording (Majority Vote) — Pooled',
          row: data.baseline.recording_level.majority_vote.pooled,
        },
        {
          label: 'Recording (Majority Vote) — Macro',
          row: data.baseline.recording_level.majority_vote.participant_macro,
        },
        {
          label: 'Recording (Mean Score) — Pooled',
          row: data.baseline.recording_level.mean_decision_score.pooled,
        },
        {
          label: 'Recording (Mean Score) — Macro',
          row: data.baseline.recording_level.mean_decision_score.participant_macro,
        },
      ]
    : []

  const macroBalAcc = data?.baseline.window_level.participant_macro.balanced_accuracy

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <NeuStatCard
          featured
          label="Window Pooled Bal. Acc."
          value={fmtPct(sm?.window_pooled_balanced_accuracy?.baseline)}
          icon={<BarChart3 className="w-4 h-4" />}
          hint={`Tuned: ${fmtPct(sm?.window_pooled_balanced_accuracy?.tuned)}`}
        />
        <NeuStatCard
          label="Window Macro Bal. Acc."
          value={fmtPct(sm?.window_participant_macro_balanced_accuracy?.baseline)}
          iconTone="dark"
          icon={<Layers className="w-4 h-4" />}
          hint={`Tuned: ${fmtPct(sm?.window_participant_macro_balanced_accuracy?.tuned)}`}
        />
        <NeuStatCard
          label="Recording Majority Vote"
          value={fmtPct(sm?.recording_majority_vote_participant_macro_balanced_accuracy?.baseline)}
          iconTone="blue"
          icon={<CheckCircle2 className="w-4 h-4" />}
          hint={`Tuned: ${fmtPct(sm?.recording_majority_vote_participant_macro_balanced_accuracy?.tuned)}`}
        />
        <NeuStatCard
          label="Recording Mean Score"
          value={fmtPct(sm?.recording_mean_score_participant_macro_balanced_accuracy?.baseline)}
          iconTone="blue"
          icon={<TrendingUp className="w-4 h-4" />}
          hint={`Tuned: ${fmtPct(sm?.recording_mean_score_participant_macro_balanced_accuracy?.tuned)}`}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <NeuBarChartCard
          className="lg:col-span-8"
          title="Baseline vs Tuned Comparison (%)"
          subtitle="Phase 6 LinearSVC (C=1.0) vs Phase 9 Nested GroupKFold Tuned"
          data={baselineVsTunedData}
          primaryLabel="Baseline (%)"
          secondaryLabel="Tuned (%)"
        />
        <div className="lg:col-span-4">
          <SegmentedGaugeCard
            title="Participant-Macro Balance"
            subtitle="Baseline window-level equal participant weight"
            percentage={
              macroBalAcc !== null && macroBalAcc !== undefined ? macroBalAcc * 100 : null
            }
            centerLabel="Window Macro"
            leftTile={{
              label: 'Baseline ROC-AUC',
              value:
                data?.baseline.window_level.participant_macro.roc_auc !== null &&
                data?.baseline.window_level.participant_macro.roc_auc !== undefined
                  ? data.baseline.window_level.participant_macro.roc_auc.toFixed(4)
                  : 'N/A',
            }}
            rightTile={{
              label: 'Baseline F1',
              value: fmtPct(data?.baseline.window_level.participant_macro.f1),
            }}
          />
        </div>
      </div>

      <NeuCard
        title="Detailed Baseline Evaluation Metrics"
        subtitle="Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, and Confusion Matrix"
      >
        {!data ? (
          <PendingDataState heightClass="h-56" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="bg-[#F8F9FC] border-b border-[#E5E7EB] text-[#6B7280]">
                  <th className="py-2.5 px-3 font-semibold">Scope</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Acc</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Bal Acc</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Prec</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Recall</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Spec</th>
                  <th className="py-2.5 px-2 font-semibold text-right">F1</th>
                  <th className="py-2.5 px-2 font-semibold text-right">ROC-AUC</th>
                  <th className="py-2.5 px-3 font-semibold text-right">TN / FP / FN / TP</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(({ label, row }) => (
                  <tr key={label} className="border-b border-[#F1F3F7] text-[#111827]">
                    <td className="py-2.5 px-3 font-medium">{label}</td>
                    <td className="py-2.5 px-2 text-right tabular-nums">{fmtPct(row.accuracy)}</td>
                    <td className="py-2.5 px-2 text-right font-semibold text-[#2563EB] tabular-nums">
                      {fmtPct(row.balanced_accuracy)}
                    </td>
                    <td className="py-2.5 px-2 text-right tabular-nums">{fmtPct(row.precision)}</td>
                    <td className="py-2.5 px-2 text-right tabular-nums">
                      {fmtPct(row.recall_sensitivity)}
                    </td>
                    <td className="py-2.5 px-2 text-right tabular-nums">{fmtPct(row.specificity)}</td>
                    <td className="py-2.5 px-2 text-right tabular-nums">{fmtPct(row.f1)}</td>
                    <td className="py-2.5 px-2 text-right tabular-nums">
                      {row.roc_auc !== null ? row.roc_auc.toFixed(4) : 'N/A'}
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-nums">
                      {row.true_negatives} / {row.false_positives} / {row.false_negatives} /{' '}
                      {row.true_positives}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </NeuCard>
    </div>
  )
}
