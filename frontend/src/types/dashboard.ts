export type NavSection =
  | 'overview'
  | 'dataset'
  | 'evaluation'
  | 'participants'
  | 'error-analysis'
  | 'replay'

export interface NavItem {
  id: NavSection
  label: string
  subtitle: string
}

export interface ChartDatum {
  name: string
  value: number
  secondary?: number
}

export interface HealthStatus {
  status: string
  service: string
  outputs_present: boolean
}

export interface MetricRow {
  unit?: string
  scope: string
  participant_id?: string
  participant_count?: number
  accuracy: number | null
  balanced_accuracy: number | null
  precision: number | null
  recall_sensitivity: number | null
  specificity: number | null
  f1: number | null
  roc_auc: number | null
  true_negatives: number
  false_positives: number
  false_negatives: number
  true_positives: number
  positive_count?: number
  negative_count?: number
}

export interface OverviewResponse {
  dataset: {
    total_csv_recordings: number
    total_packet_rows: number
    participant_count: number
    activity_folders: string[]
    binary_recordings: { fall: number; non_fall: number }
  }
  baseline: {
    config: Record<string, unknown>
    fold_count: number
    prediction_count: number
    recording_count: number
    window_level_pooled: MetricRow | null
    window_level_participant_macro: MetricRow | null
  }
  tuned: {
    config: Record<string, unknown>
    fold_count: number
    prediction_count: number
    selected_c_distribution: Record<string, number>
    baseline_comparison: {
      summary_metrics: Record<
        string,
        { baseline: number | null; tuned: number | null; diff: number | null }
      >
      per_participant: Array<{
        participant_id: string
        baseline_balanced_accuracy: number | null
        tuned_balanced_accuracy: number | null
        diff_balanced_accuracy: number | null
      }>
    }
  }
}

export interface DatasetResponse {
  total_csv_recordings: number
  total_packet_rows: number
  participant_ids: string[]
  activity_folders: string[]
  recordings_per_participant: Record<string, number>
  packets_per_participant: Record<string, number>
  recordings_per_activity: Record<string, number>
  packets_per_activity: Record<string, number>
  binary_recordings: { fall: number; non_fall: number }
  binary_packets: { fall: number; non_fall: number }
  csi: {
    expected_length: number
    rows_with_expected_length: number
    invalid_row_count: number
    representation_uncertainty?: string
  }
  limitations: string[]
}

export interface EvaluationResponse {
  baseline: {
    window_count: number
    participant_count: number
    window_level: {
      pooled: MetricRow
      participant_macro: MetricRow
      per_participant: MetricRow[]
    }
    recording_level: {
      majority_vote: {
        pooled: MetricRow
        participant_macro: MetricRow
        per_participant: MetricRow[]
      }
      mean_decision_score: {
        pooled: MetricRow
        participant_macro: MetricRow
        per_participant: MetricRow[]
      }
    }
  }
  tuned_comparison: OverviewResponse['tuned']['baseline_comparison']
  tuned_config: Record<string, unknown>
}

export interface ParticipantsResponse {
  evaluation_per_participant: MetricRow[]
  error_per_participant: Array<{
    participant_id: string
    window_count: number
    tp: number
    tn: number
    fp: number
    fn: number
    fnr: number | null
    fpr: number | null
  }>
  selected_c_distribution: Record<string, number>
  tuned_folds: Array<{
    fold_id: number
    test_participants: string[]
    selected_c: number
    train_rows: number
    test_rows: number
  }>
  baseline_vs_tuned_per_participant: OverviewResponse['tuned']['baseline_comparison']['per_participant']
}

export interface ErrorAnalysisResponse {
  window_count: number
  participant_count: number
  prediction_errors: {
    per_participant: ParticipantsResponse['error_per_participant']
    per_activity: Array<{
      activity: string
      window_count: number
      error_count: number
      error_rate: number | null
      fp: number
      fn: number
    }>
    weakest_fall_participants: string[]
    weakest_non_fall_participants: string[]
  }
  recording_errors_summary: {
    total_recordings: number
    recordings_with_any_error: number
    majority_vote_errors: number
    mean_score_errors: number
  }
  pooled_feature_diagnostics: Record<
    string,
    {
      a_mean: number | null
      a_std: number | null
      b_mean: number | null
      b_std: number | null
      cohens_d: number | null
    }
  >
  decision_score_diagnostics: {
    near_threshold: number
    near_threshold_count: number
    near_threshold_fraction: number | null
    correct_windows: {
      count: number
      mean: number | null
      std: number | null
      median: number | null
      min: number | null
      max: number | null
    }
    incorrect_windows: {
      count: number
      mean: number | null
      std: number | null
      median: number | null
      min: number | null
      max: number | null
    }
  }
}

export interface ReplayRecordingItem {
  participant_id: string
  recording_id: string
  activity: string
  true_label: number
  window_count: number
}

export interface ReplayWindowItem {
  fold_id: number
  unit_start: number
  unit_end: number
  true_label: number
  predicted_label: number
  decision_score: number
}

export interface ReplayRecordingResponse {
  model: 'baseline' | 'tuned'
  participant_id: string
  recording_id: string
  activity: string
  true_label: number
  window_count: number
  windows: ReplayWindowItem[]
}
