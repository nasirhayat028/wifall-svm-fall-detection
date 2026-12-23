import { useEffect, useState } from 'react'
import { Database, Layers, Scale } from 'lucide-react'
import { apiClient } from '../api/client'
import { ApiErrorBanner, NeuBarChartCard, NeuCard, NeuStatCard } from '../components/ui/NeuComponents'
import type { ChartDatum, DatasetResponse } from '../types/dashboard'

export function DatasetView() {
  const [data, setData] = useState<DatasetResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    apiClient.getDataset().then(setData).catch((err: Error) => setError(err.message))
  }, [])

  const participantData: ChartDatum[] | undefined = data
    ? Object.entries(data.recordings_per_participant).map(([name, value]) => ({
        name,
        value,
      }))
    : undefined

  const activityData: ChartDatum[] | undefined = data
    ? Object.entries(data.recordings_per_activity).map(([name, value]) => ({
        name,
        value,
      }))
    : undefined

  const binaryData: ChartDatum[] | undefined = data
    ? [
        { name: 'Fall', value: data.binary_recordings.fall },
        { name: 'Non-Fall', value: data.binary_recordings.non_fall },
      ]
    : undefined

  return (
    <div className="space-y-6">
      {error && <ApiErrorBanner error={error} />}

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-5">
        <NeuStatCard
          label="CSV Recordings"
          value={data ? data.total_csv_recordings.toLocaleString() : null}
          icon={<Database className="w-4 h-4" />}
          hint="Total validated recordings"
        />
        <NeuStatCard
          label="Packet Rows"
          value={data ? data.total_packet_rows.toLocaleString() : null}
          icon={<Layers className="w-4 h-4" />}
          hint="104-value CSI vectors"
        />
        <NeuStatCard
          label="Binary Class Balance"
          value={
            data
              ? `${data.binary_recordings.fall} / ${data.binary_recordings.non_fall}`
              : null
          }
          icon={<Scale className="w-4 h-4" />}
          hint="Fall vs Non-Fall recordings"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <NeuBarChartCard
          title="Participant Distribution"
          subtitle="Recordings per participant (ID0–ID9)"
          data={participantData}
          primaryLabel="Recordings"
        />
        <NeuBarChartCard
          title="Activity Distribution"
          subtitle="Recordings across Fall, Jump, sit, stand, walk"
          data={activityData}
          primaryLabel="Recordings"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <NeuBarChartCard
          title="Fall vs Non-Fall Class Distribution"
          subtitle="Binary class counts across recordings"
          data={binaryData}
          primaryLabel="Recordings"
        />
        <NeuCard
          title="CSI Representation & Dataset Notes"
          subtitle="Important methodological boundary"
        >
          <div className="neu-inset p-5 space-y-3 text-sm text-[#252B3A]">
            <p>
              {data?.csi.representation_uncertainty ??
                'Each packet contains 104 finite numeric values without I/Q, amplitude, or phase metadata.'}
            </p>
            {data && data.limitations.length > 0 && (
              <ul className="list-disc pl-5 text-xs text-[#737B8C] space-y-1">
                {data.limitations.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            )}
          </div>
        </NeuCard>
      </div>
    </div>
  )
}
