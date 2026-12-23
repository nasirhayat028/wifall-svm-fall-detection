import { useEffect, useState } from 'react'
import { apiClient } from '../api/client'
import {
  ApiErrorBanner,
  NeuBarChartCard,
  NeuCard,
  PendingDataState,
} from '../components/ui/NeuComponents'
import type { ChartDatum, ParticipantsResponse } from '../types/dashboard'

export function ParticipantsView() {
  const [data, setData] = useState<ParticipantsResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    apiClient.getParticipants().then(setData).catch((err: Error) => setError(err.message))
  }, [])

  const fnrFprData: ChartDatum[] | undefined = data
    ? data.error_per_participant.map((p) => ({
        name: p.participant_id,
        value: Number(((p.fnr ?? 0) * 100).toFixed(2)),
        secondary: Number(((p.fpr ?? 0) * 100).toFixed(2)),
      }))
    : undefined

  const cDistData: ChartDatum[] | undefined = data
    ? Object.entries(data.selected_c_distribution).map(([c, count]) => ({
        name: `C=${c}`,
        value: count,
      }))
    : undefined

  const tunedByPid = new Map(
    (data?.baseline_vs_tuned_per_participant ?? []).map((r) => [r.participant_id, r]),
  )
  const foldByPid = new Map(
    (data?.tuned_folds ?? []).map((f) => [f.test_participants[0], f]),
  )

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <NeuBarChartCard
          title="Per-Participant FNR & FPR (%)"
          subtitle="False Negative Rate vs False Positive Rate across LOPO folds"
          data={fnrFprData}
          primaryLabel="FNR (%)"
          secondaryLabel="FPR (%)"
        />
        <NeuBarChartCard
          title="Nested Tuning Selected C Distribution"
          subtitle="Selected regularization parameter C across outer LOPO folds"
          data={cDistData}
          primaryLabel="Fold Count"
        />
      </div>

      <NeuCard
        title="Participant-Wise Performance & Confusion Matrices"
        subtitle="Individual LOPO fold results (TP, TN, FP, FN, Baseline vs Tuned Balanced Accuracy)"
      >
        {!data ? (
          <PendingDataState heightClass="h-60" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-[#E5E5ED] text-[#737B8C]">
                  <th className="py-2.5 pr-3 font-semibold">Participant</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Windows</th>
                  <th className="py-2.5 px-2 font-semibold text-right">TN</th>
                  <th className="py-2.5 px-2 font-semibold text-right">FP</th>
                  <th className="py-2.5 px-2 font-semibold text-right">FN</th>
                  <th className="py-2.5 px-2 font-semibold text-right">TP</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Base Bal Acc</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Tuned Bal Acc</th>
                  <th className="py-2.5 pl-2 font-semibold text-right">Selected C</th>
                </tr>
              </thead>
              <tbody>
                {data.evaluation_per_participant.map((row) => {
                  const pid = row.participant_id ?? ''
                  const comp = tunedByPid.get(pid)
                  const fold = foldByPid.get(pid)
                  return (
                    <tr key={pid} className="border-b border-[#E5E5ED]/60 text-[#252B3A]">
                      <td className="py-2.5 pr-3 font-semibold">{pid}</td>
                      <td className="py-2.5 px-2 text-right">
                        {(row.positive_count ?? 0) + (row.negative_count ?? 0)}
                      </td>
                      <td className="py-2.5 px-2 text-right tabular-nums">{row.true_negatives}</td>
                      <td className="py-2.5 px-2 text-right tabular-nums">{row.false_positives}</td>
                      <td className="py-2.5 px-2 text-right tabular-nums">{row.false_negatives}</td>
                      <td className="py-2.5 px-2 text-right tabular-nums">{row.true_positives}</td>
                      <td className="py-2.5 px-2 text-right">
                        {row.balanced_accuracy !== null
                          ? `${(row.balanced_accuracy * 100).toFixed(2)}%`
                          : 'N/A'}
                      </td>
                      <td className="py-2.5 px-2 text-right text-[#3369B9] font-medium">
                        {comp?.tuned_balanced_accuracy !== null &&
                        comp?.tuned_balanced_accuracy !== undefined
                          ? `${(comp.tuned_balanced_accuracy * 100).toFixed(2)}%`
                          : 'N/A'}
                      </td>
                      <td className="py-2.5 pl-2 text-right">
                        {fold ? fold.selected_c : 'N/A'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </NeuCard>
    </div>
  )
}
