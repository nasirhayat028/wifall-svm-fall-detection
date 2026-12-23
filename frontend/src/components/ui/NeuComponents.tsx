import type { ReactNode } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ChartDatum } from '../../types/dashboard'

interface NeuCardProps {
  title?: string
  subtitle?: string
  icon?: ReactNode
  action?: ReactNode
  children: ReactNode
  className?: string
}

export function NeuCard({
  title,
  subtitle,
  icon,
  action,
  children,
  className = '',
}: NeuCardProps) {
  return (
    <section className={`neu-raised p-6 ${className}`}>
      {(title || subtitle || action) && (
        <header className="flex flex-wrap items-start justify-between gap-3 mb-5">
          <div className="flex items-start gap-2.5 min-w-0">
            {icon && <span className="text-[#2563EB] mt-0.5 shrink-0">{icon}</span>}
            <div className="min-w-0">
              {title && (
                <h2 className="text-[15px] font-semibold text-[#111827] tracking-tight">
                  {title}
                </h2>
              )}
              {subtitle && (
                <p className="text-xs text-[#6B7280] mt-0.5">{subtitle}</p>
              )}
            </div>
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </header>
      )}
      {children}
    </section>
  )
}

interface NeuStatCardProps {
  label: string
  value?: string | number | null
  hint?: string
  badge?: string
  icon?: ReactNode
  featured?: boolean
  iconTone?: 'dark' | 'blue'
}

export function NeuStatCard({
  label,
  value,
  hint,
  badge,
  icon,
  featured = false,
  iconTone = 'dark',
}: NeuStatCardProps) {
  const hasValue = value !== undefined && value !== null

  if (featured) {
    return (
      <div className="rounded-2xl bg-[#2563EB] text-white p-5 flex flex-col justify-between gap-4 shadow-[0_6px_18px_rgba(37,99,235,0.22)]">
        <div className="flex items-start justify-between gap-3">
          <span className="text-[13px] font-medium text-white/90">{label}</span>
          {icon && (
            <span className="w-10 h-10 rounded-full bg-white text-[#2563EB] flex items-center justify-center shrink-0">
              {icon}
            </span>
          )}
        </div>
        <div>
          <div className="flex items-center gap-2.5 flex-wrap">
            {hasValue ? (
              <p className="text-[28px] leading-tight font-bold tabular-nums">{value}</p>
            ) : (
              <p className="text-sm font-medium text-white/80">Loading...</p>
            )}
            {badge && (
              <span className="rounded-full bg-white/20 px-2 py-0.5 text-[11px] font-medium text-white">
                {badge}
              </span>
            )}
          </div>
          {hint && <p className="text-xs text-white/80 mt-2">{hint}</p>}
        </div>
      </div>
    )
  }

  const iconCircleClass =
    iconTone === 'blue'
      ? 'bg-[#2563EB] text-white'
      : 'bg-[#111827] text-white'

  return (
    <div className="neu-raised p-5 flex flex-col justify-between gap-4">
      <div className="flex items-start justify-between gap-3">
        <span className="text-[13px] font-medium text-[#6B7280]">{label}</span>
        {icon && (
          <span
            className={`w-10 h-10 rounded-full ${iconCircleClass} flex items-center justify-center shrink-0`}
          >
            {icon}
          </span>
        )}
      </div>
      <div>
        <div className="flex items-center gap-2.5 flex-wrap">
          {hasValue ? (
            <p className="text-[26px] leading-tight font-bold text-[#111827] tabular-nums">
              {value}
            </p>
          ) : (
            <p className="text-sm font-medium text-[#6B7280]">Loading...</p>
          )}
          {badge && (
            <span className="rounded-full bg-[#F1F3F7] px-2 py-0.5 text-[11px] font-medium text-[#2563EB]">
              {badge}
            </span>
          )}
        </div>
        {hint && <p className="text-xs text-[#6B7280] mt-2">{hint}</p>}
      </div>
    </div>
  )
}

interface SegmentedGaugeCardProps {
  title: string
  subtitle?: string
  percentage: number | null | undefined
  centerLabel: string
  leftTile: { label: string; value: string }
  rightTile: { label: string; value: string }
}

export function SegmentedGaugeCard({
  title,
  subtitle,
  percentage,
  centerLabel,
  leftTile,
  rightTile,
}: SegmentedGaugeCardProps) {
  const totalSegments = 14
  const clamped =
    percentage !== null && percentage !== undefined
      ? Math.max(0, Math.min(100, percentage))
      : 0
  const activeCount = Math.round((clamped / 100) * totalSegments)

  // Compute 14 arc segments from 180deg (left) to 0deg (right).
  const cx = 110
  const cy = 104
  const rInner = 64
  const rOuter = 94
  const gapDeg = 3.2
  const spanDeg = 180 / totalSegments

  const segments = Array.from({ length: totalSegments }, (_, i) => {
    const startDeg = 180 - i * spanDeg - gapDeg / 2
    const endDeg = 180 - (i + 1) * spanDeg + gapDeg / 2
    const toRad = (deg: number) => (deg * Math.PI) / 180
    const x1o = cx + rOuter * Math.cos(toRad(startDeg))
    const y1o = cy - rOuter * Math.sin(toRad(startDeg))
    const x2o = cx + rOuter * Math.cos(toRad(endDeg))
    const y2o = cy - rOuter * Math.sin(toRad(endDeg))
    const x2i = cx + rInner * Math.cos(toRad(endDeg))
    const y2i = cy - rInner * Math.sin(toRad(endDeg))
    const x1i = cx + rInner * Math.cos(toRad(startDeg))
    const y1i = cy - rInner * Math.sin(toRad(startDeg))
    const d = [
      `M ${x1o.toFixed(2)} ${y1o.toFixed(2)}`,
      `A ${rOuter} ${rOuter} 0 0 1 ${x2o.toFixed(2)} ${y2o.toFixed(2)}`,
      `L ${x2i.toFixed(2)} ${y2i.toFixed(2)}`,
      `A ${rInner} ${rInner} 0 0 0 ${x1i.toFixed(2)} ${y1i.toFixed(2)}`,
      'Z',
    ].join(' ')
    return { d, active: i < activeCount }
  })

  return (
    <NeuCard title={title} subtitle={subtitle} className="flex flex-col justify-between">
      <div className="flex flex-col items-center justify-center my-1">
        <div className="relative w-full max-w-[220px]">
          <svg viewBox="0 0 220 120" className="w-full h-auto overflow-visible">
            {segments.map((seg, idx) => (
              <path
                key={idx}
                d={seg.d}
                fill={seg.active ? '#2563EB' : '#DCE7FA'}
              />
            ))}
          </svg>
          <div className="absolute inset-x-0 bottom-1 text-center">
            <p className="text-[26px] font-bold text-[#111827] tabular-nums leading-none">
              {percentage !== null && percentage !== undefined
                ? `${percentage.toFixed(1)}%`
                : 'N/A'}
            </p>
            <p className="text-[11px] font-medium text-[#6B7280] mt-1">
              {centerLabel}
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 mt-4">
        <div className="neu-inset p-3.5">
          <p className="text-[11px] font-medium text-[#6B7280]">{leftTile.label}</p>
          <p className="text-base font-bold text-[#111827] tabular-nums mt-1">
            {leftTile.value}
          </p>
        </div>
        <div className="neu-inset p-3.5">
          <p className="text-[11px] font-medium text-[#6B7280]">{rightTile.label}</p>
          <p className="text-base font-bold text-[#111827] tabular-nums mt-1">
            {rightTile.value}
          </p>
        </div>
      </div>
    </NeuCard>
  )
}

interface NeuButtonProps {
  children: ReactNode
  onClick?: () => void
  variant?: 'default' | 'primary' | 'inset'
  disabled?: boolean
  className?: string
  type?: 'button' | 'submit'
}

export function NeuButton({
  children,
  onClick,
  variant = 'default',
  disabled = false,
  className = '',
  type = 'button',
}: NeuButtonProps) {
  const base =
    'inline-flex items-center justify-center gap-2 rounded-full px-4 py-2 text-xs font-semibold transition-colors duration-150 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed'
  const styles =
    variant === 'primary'
      ? 'bg-[#2563EB] text-white hover:bg-[#1D4ED8]'
      : 'bg-[#FFFFFF] border border-[#E5E7EB] text-[#111827] hover:bg-[#F8F9FC]'

  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`${base} ${styles} ${className}`}
    >
      {children}
    </button>
  )
}

interface NeuSelectProps {
  label: string
  value: string
  onChange: (value: string) => void
  options: { value: string; label: string }[]
  disabled?: boolean
}

export function NeuSelect({
  label,
  value,
  onChange,
  options,
  disabled = false,
}: NeuSelectProps) {
  return (
    <label className="flex flex-col gap-1.5 text-xs font-medium text-[#6B7280]">
      <span>{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        className="rounded-xl bg-[#F8F9FC] border border-[#E5E7EB] px-3 py-2 text-sm font-medium text-[#111827] outline-none focus:ring-2 focus:ring-[#2563EB]/30 disabled:opacity-60"
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    </label>
  )
}

interface PendingDataStateProps {
  message?: string
  heightClass?: string
}

export function PendingDataState({
  message = 'Loading data from Flask API...',
  heightClass = 'h-48',
}: PendingDataStateProps) {
  return (
    <div
      className={`neu-inset ${heightClass} p-6 flex flex-col items-center justify-center text-center gap-2`}
    >
      <p className="text-sm font-medium text-[#6B7280]">{message}</p>
    </div>
  )
}

interface ApiErrorBannerProps {
  error: string
}

export function ApiErrorBanner({ error }: ApiErrorBannerProps) {
  return (
    <div className="neu-raised p-4 border-l-4 border-[#2563EB] text-sm text-[#111827]">
      <p className="font-semibold">Failed to load API data</p>
      <p className="text-xs text-[#6B7280] mt-0.5">{error}</p>
    </div>
  )
}

interface NeuBarChartCardProps {
  title: string
  subtitle?: string
  data?: ChartDatum[]
  primaryLabel?: string
  secondaryLabel?: string
  action?: ReactNode
  className?: string
}

export function NeuBarChartCard({
  title,
  subtitle,
  data,
  primaryLabel = 'Value',
  secondaryLabel,
  action,
  className = '',
}: NeuBarChartCardProps) {
  return (
    <NeuCard title={title} subtitle={subtitle} action={action} className={className}>
      {!data || data.length === 0 ? (
        <PendingDataState heightClass="h-64" />
      ) : (
        <div className="h-64 w-full min-w-0">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 8, right: 8, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#F1F3F7" vertical={false} />
              <XAxis
                dataKey="name"
                axisLine={false}
                tickLine={false}
                tick={{ fill: '#6B7280', fontSize: 12 }}
              />
              <YAxis
                axisLine={false}
                tickLine={false}
                tick={{ fill: '#6B7280', fontSize: 12 }}
              />
              <Tooltip
                cursor={{ fill: '#F8F9FC' }}
                contentStyle={{
                  backgroundColor: '#FFFFFF',
                  border: '1px solid #E5E7EB',
                  borderRadius: '12px',
                  boxShadow: '0 8px 24px rgba(17, 24, 39, 0.08)',
                  color: '#111827',
                  fontSize: '12px',
                }}
              />
              <Bar
                dataKey="value"
                name={primaryLabel}
                fill="#2563EB"
                radius={[8, 8, 0, 0]}
              />
              {secondaryLabel && (
                <Bar
                  dataKey="secondary"
                  name={secondaryLabel}
                  fill="#DCE7FA"
                  radius={[8, 8, 0, 0]}
                />
              )}
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </NeuCard>
  )
}
