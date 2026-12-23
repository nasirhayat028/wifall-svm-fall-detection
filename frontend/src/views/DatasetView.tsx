import { useEffect, useState } from 'react'
import { Activity, Database, Layers, Scale } from 'lucide-react'
import { apiClient } from '../api/client'
import {
  ApiErrorBanner,
  NeuBarChartCard,
  NeuCard,
  NeuStatCard,
  PendingDataState,
  SegmentedGaugeCard,
} from '../components/ui/NeuComponents'
import type { ChartDatum, DatasetResponse } from '../types/dashboard'

export function DatasetView() {
  const [data, setData] = useState<DatasetResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    apiClient
      .getDataset(controller.signal)
      .then(setData)
      .catch((err: Error) => {
        if (err.name !== 'AbortError') setError(err.message)
      })
    return () => controller.abort()
  }, [])

  const participantData: ChartDatum[] | undefined = data
    ? Object.entries(data.recordings_per_participant).map(([name, value]) => ({
        name,
        value,
      }))
    : undefined

  const fallPct =
    data && data.total_csv_recordings > 0
      ? (data.binary_recordings.fall / data.total_csv_recordings) * 100
      : null

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <NeuStatCard
          featured
          label="CSV Recordings"
          value={data ? data.total_csv_recordings.toLocaleString() : null}
          icon={<Database className="w-4 h-4" />}
          hint="Validated WiFall recordings"
        />
        <NeuStatCard
          label="Packet Rows"
          value={data ? data.total_packet_rows.toLocaleString() : null}
          iconTone="dark"
          icon={<Layers className="w-4 h-4" />}
          hint="104-value CSI vectors"
        />
        <NeuStatCard
          label="Fall Recordings"
          value={data ? data.binary_recordings.fall.toLocaleString() : null}
          iconTone="blue"
          icon={<Activity className="w-4 h-4" />}
          hint={data ? `${data.binary_packets.fall.toLocaleString()} packets` : undefined}
        />
        <NeuStatCard
          label="Non-Fall Recordings"
          value={data ? data.binary_recordings.non_fall.toLocaleString() : null}
          iconTone="blue"
          icon={<Scale className="w-4 h-4" />}
          hint={data ? `${data.binary_packets.non_fall.toLocaleString()} packets` : undefined}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <NeuBarChartCard
          className="lg:col-span-8"
          title="Participant Recording Distribution"
          subtitle="Recordings per participant (note ID2 volume dominance)"
          data={participantData}
          primaryLabel="Recordings"
        />
        <div className="lg:col-span-4">
          <SegmentedGaugeCard
            title="Binary Class Balance"
            subtitle="Fall vs Non-Fall recording share"
            percentage={fallPct}
            centerLabel="Fall Recordings"
            leftTile={{
              label: 'Fall Count',
              value: data ? data.binary_recordings.fall.toLocaleString() : 'N/A',
            }}
            rightTile={{
              label: 'Non-Fall Count',
              value: data ? data.binary_recordings.non_fall.toLocaleString() : 'N/A',
            }}
          />
        </div>
      </div>

      <NeuCard
        title="Activity Breakdown & CSI Representation Notes"
        subtitle="Counts from outputs/dataset/dataset_inspection.json"
      >
        {!data ? (
          <PendingDataState heightClass="h-44" />
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="bg-[#F8F9FC] border-b border-[#E5E7EB] text-[#6B7280]">
                    <th className="py-2.5 px-3 font-semibold">Activity</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Recordings</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Packets</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(data.recordings_per_activity).map(([act, recs]) => (
                    <tr key={act} className="border-b border-[#F1F3F7] text-[#111827]">
                      <td className="py-2.5 px-3 font-medium">{act}</td>
                      <td className="py-2.5 px-3 text-right tabular-nums">{recs}</td>
                      <td className="py-2.5 px-3 text-right tabular-nums">
                        {(data.packets_per_activity[act] ?? 0).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="neu-inset p-4 space-y-2.5 text-xs text-[#111827]">
              <p className="font-semibold text-sm">CSI Representation Boundary</p>
              <p className="text-[#6B7280] leading-relaxed">
                {data.csi.representation_uncertainty ??
                  'Each packet contains 104 finite numeric values without I/Q, amplitude, or phase metadata.'}
              </p>
              {data.limitations.length > 0 && (
                <ul className="list-disc pl-4 text-[#6B7280] space-y-1">
                  {data.limitations.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        )}
      </NeuCard>
    </div>
  )
}
