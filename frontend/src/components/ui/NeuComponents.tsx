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
          <div className="flex items-start gap-2.5">
            {icon && <span className="text-[#3369B9] mt-0.5">{icon}</span>}
            <div>
              {title && (
                <h2 className="text-[15px] font-semibold text-[#252B3A] tracking-tight">
                  {title}
                </h2>
              )}
              {subtitle && (
                <p className="text-xs text-[#737B8C] mt-0.5">{subtitle}</p>
              )}
            </div>
          </div>
          {action && <div>{action}</div>}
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
  icon?: ReactNode
}

export function NeuStatCard({ label, value, hint, icon }: NeuStatCardProps) {
  const hasValue = value !== undefined && value !== null
  return (
    <div className="neu-raised rounded-2xl p-5 flex flex-col justify-between gap-3 transition-shadow duration-200">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-[#707789]">
          {label}
        </span>
        {icon && (
          <span className="rounded-xl bg-[#E8E8F0] p-2 text-[#3369B9]">
            {icon}
          </span>
        )}
      </div>
      <div>
        {hasValue ? (
          <p className="text-2xl font-bold text-[#252B3A]">{value}</p>
        ) : (
          <p className="text-sm font-medium text-[#707789] italic">
            Data integration pending
          </p>
        )}
        {hint && <p className="text-xs text-[#707789] mt-1">{hint}</p>}
      </div>
    </div>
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
    'inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition-all duration-150 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed'
  const styles =
    variant === 'primary'
      ? 'bg-[#3369B9] text-white hover:bg-[#2a589c]'
      : variant === 'inset'
        ? 'bg-[#F4F4F9] border border-[#E5E5ED] text-[#3369B9]'
        : 'bg-[#F4F4F9] border border-[#E5E5ED] text-[#252B3A] hover:text-[#3369B9]'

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
    <label className="flex flex-col gap-1.5 text-xs font-semibold text-[#707789]">
      <span>{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        className="neu-inset rounded-xl px-3 py-2.5 text-sm font-medium text-[#252B3A] outline-none focus:ring-2 focus:ring-[#3369B9]/40 disabled:opacity-60"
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
      <p className="text-sm font-medium text-[#252B3A]">{message}</p>
    </div>
  )
}

interface ApiErrorBannerProps {
  error: string
}

export function ApiErrorBanner({ error }: ApiErrorBannerProps) {
  return (
    <div className="neu-raised p-4 border-l-4 border-[#3369B9] text-sm text-[#252B3A]">
      <p className="font-semibold">Failed to load API data</p>
      <p className="text-xs text-[#737B8C] mt-0.5">{error}</p>
    </div>
  )
}

interface NeuBarChartCardProps {
  title: string
  subtitle?: string
  data?: ChartDatum[]
  primaryLabel?: string
  secondaryLabel?: string
}

export function NeuBarChartCard({
  title,
  subtitle,
  data,
  primaryLabel = 'Value',
  secondaryLabel,
}: NeuBarChartCardProps) {
  return (
    <NeuCard title={title} subtitle={subtitle}>
      {!data || data.length === 0 ? (
        <PendingDataState heightClass="h-60" />
      ) : (
        <div className="h-60 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#C3C3CE" opacity={0.6} />
              <XAxis dataKey="name" tick={{ fill: '#707789', fontSize: 12 }} />
              <YAxis tick={{ fill: '#707789', fontSize: 12 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#E0E0EA',
                  border: 'none',
                  borderRadius: '12px',
                  boxShadow: '4px 4px 10px #C3C3CE, -4px -4px 10px #FFFFFF',
                  color: '#252B3A',
                }}
              />
              <Bar dataKey="value" name={primaryLabel} fill="#3369B9" radius={[6, 6, 0, 0]} />
              {secondaryLabel && (
                <Bar
                  dataKey="secondary"
                  name={secondaryLabel}
                  fill="#ABBEDA"
                  radius={[6, 6, 0, 0]}
                />
              )}
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </NeuCard>
  )
}
