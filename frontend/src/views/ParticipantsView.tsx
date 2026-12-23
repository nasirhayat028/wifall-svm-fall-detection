import { useEffect, useState } from 'react'
import { AlertTriangle, ShieldAlert, SlidersHorizontal, Users } from 'lucide-react'
import { apiClient } from '../api/client'
import {
  ApiErrorBanner,
  NeuBarChartCard,
  NeuCard,
  NeuStatCard,
  PendingDataState,
} from '../components/ui/NeuComponents'
import type { ChartDatum, ParticipantsResponse } from '../types/dashboard'

export function ParticipantsView() {
  const [data, setData] = useState<ParticipantsResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    apiClient
      .getParticipants(controller.signal)
      .then(setData)
      .catch((err: Error) => {
        if (err.name !== 'AbortError') setError(err.message)
      })
    return () => controller.abort()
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

  const weakestFall = data?.error_per_participant.length
    ? [...data.error_per_participant]
        .filter((p) => p.fnr !== null)
        .sort((a, b) => (b.fnr ?? 0) - (a.fnr ?? 0))[0]
    : null

  const weakestNonFall = data?.error_per_participant.length
    ? [...data.error_per_participant]
        .filter((p) => p.fpr !== null)
        .sort((a, b) => (b.fpr ?? 0) - (a.fpr ?? 0))[0]
    : null

  const topC = data
    ? Object.entries(data.selected_c_distribution).sort((a, b) => b[1] - a[1])[0]
    : null

  const tunedByPid = new Map(
    (data?.baseline_vs_tuned_per_participant ?? []).map((r) => [r.participant_id, r]),
  )
  const foldByPid = new Map(
    (data?.tuned_folds ?? []).map((f) => [f.test_participants[0], f]),
  )

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <NeuStatCard
          featured
          label="Outer LOPO Folds"
          value={data ? data.evaluation_per_participant.length : null}
          icon={<Users className="w-4 h-4" />}
          hint="1 participant held out per fold"
        />
        <NeuStatCard
          label="Highest Fall Miss (FNR)"
          value={
            weakestFall
              ? `${weakestFall.participant_id} (${((weakestFall.fnr ?? 0) * 100).toFixed(1)}%)`
              : null
          }
          iconTone="dark"
          icon={<AlertTriangle className="w-4 h-4" />}
          hint="Weakest fall detection"
        />
        <NeuStatCard
          label="Highest False Alarm (FPR)"
          value={
            weakestNonFall
              ? `${weakestNonFall.participant_id} (${((weakestNonFall.fpr ?? 0) * 100).toFixed(1)}%)`
              : null
          }
          iconTone="blue"
          icon={<ShieldAlert className="w-4 h-4" />}
          hint="Weakest non-fall recognition"
        />
        <NeuStatCard
          label="Most Selected C"
          value={topC ? `C = ${topC[0]}` : null}
          iconTone="blue"
          icon={<SlidersHorizontal className="w-4 h-4" />}
          hint={topC ? `${topC[1]} of ${data?.tuned_folds.length ?? 0} folds` : undefined}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <NeuBarChartCard
          className="lg:col-span-8"
          title="Per-Participant FNR & FPR (%)"
          subtitle="False Negative Rate vs False Positive Rate across LOPO folds"
          data={fnrFprData}
          primaryLabel="FNR (%)"
          secondaryLabel="FPR (%)"
        />
        <NeuBarChartCard
          className="lg:col-span-4"
          title="Selected C Distribution"
          subtitle="Nested GroupKFold regularization selection"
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
                <tr className="bg-[#F8F9FC] border-b border-[#E5E7EB] text-[#6B7280]">
                  <th className="py-2.5 px-3 font-semibold">Participant</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Windows</th>
                  <th className="py-2.5 px-2 font-semibold text-right">TN</th>
                  <th className="py-2.5 px-2 font-semibold text-right">FP</th>
                  <th className="py-2.5 px-2 font-semibold text-right">FN</th>
                  <th className="py-2.5 px-2 font-semibold text-right">TP</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Base Bal Acc</th>
                  <th className="py-2.5 px-2 font-semibold text-right">Tuned Bal Acc</th>
                  <th className="py-2.5 px-3 font-semibold text-right">Selected C</th>
                </tr>
              </thead>
              <tbody>
                {data.evaluation_per_participant.map((row) => {
                  const pid = row.participant_id ?? ''
                  const comp = tunedByPid.get(pid)
                  const fold = foldByPid.get(pid)
                  return (
                    <tr key={pid} className="border-b border-[#F1F3F7] text-[#111827]">
                      <td className="py-2.5 px-3 font-semibold">{pid}</td>
                      <td className="py-2.5 px-2 text-right tabular-nums">
                        {(row.positive_count ?? 0) + (row.negative_count ?? 0)}
                      </td>
                      <td className="py-2.5 px-2 text-right tabular-nums">{row.true_negatives}</td>
                      <td className="py-2.5 px-2 text-right tabular-nums">{row.false_positives}</td>
                      <td className="py-2.5 px-2 text-right tabular-nums">{row.false_negatives}</td>
                      <td className="py-2.5 px-2 text-right tabular-nums">{row.true_positives}</td>
                      <td className="py-2.5 px-2 text-right tabular-nums">
                        {row.balanced_accuracy !== null
                          ? `${(row.balanced_accuracy * 100).toFixed(2)}%`
                          : 'N/A'}
                      </td>
                      <td className="py-2.5 px-2 text-right text-[#2563EB] font-medium tabular-nums">
                        {comp?.tuned_balanced_accuracy !== null &&
                        comp?.tuned_balanced_accuracy !== undefined
                          ? `${(comp.tuned_balanced_accuracy * 100).toFixed(2)}%`
                          : 'N/A'}
                      </td>
                      <td className="py-2.5 px-3 text-right tabular-nums">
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
