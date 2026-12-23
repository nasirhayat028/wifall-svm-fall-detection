import { useState, type ReactNode } from 'react'
import {
  Activity,
  BarChart3,
  Database,
  LayoutDashboard,
  Menu,
  PlayCircle,
  SearchCode,
  Users,
  X,
} from 'lucide-react'
import type { HealthStatus, NavItem, NavSection } from '../../types/dashboard'

export const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', subtitle: 'Project summary & ML pipeline' },
  { id: 'dataset', label: 'Dataset', subtitle: 'WiFall CSI composition & distributions' },
  { id: 'evaluation', label: 'Evaluation', subtitle: 'Baseline vs nested tuned LOPO metrics' },
  { id: 'participants', label: 'Participants', subtitle: 'Per-participant LOPO breakdown' },
  { id: 'error-analysis', label: 'Error Analysis', subtitle: 'Activity errors, features & decision scores' },
  { id: 'replay', label: 'Dataset Replay', subtitle: 'Recorded window-level prediction playback' },
]

const NAV_ICONS: Record<NavSection, ReactNode> = {
  overview: <LayoutDashboard className="w-4 h-4" />,
  dataset: <Database className="w-4 h-4" />,
  evaluation: <BarChart3 className="w-4 h-4" />,
  participants: <Users className="w-4 h-4" />,
  'error-analysis': <SearchCode className="w-4 h-4" />,
  replay: <PlayCircle className="w-4 h-4" />,
}

interface AppShellProps {
  activeSection: NavSection
  onSelectSection: (section: NavSection) => void
  health: HealthStatus | null
  apiError: string | null
  children: ReactNode
}

export function AppShell({
  activeSection,
  onSelectSection,
  health,
  apiError,
  children,
}: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false)
  const currentItem =
    NAV_ITEMS.find((item) => item.id === activeSection) ?? NAV_ITEMS[0]

  return (
    <div className="min-h-screen bg-[#DEE1EC] text-[#111827] p-2 sm:p-4 lg:p-6 overflow-x-hidden">
      <div className="app-shell max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-5">
        {/* Top Bar matching reference layout */}
        <header className="flex items-center justify-between gap-4 pb-6">
          {/* Brand */}
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="w-9 h-9 rounded-full bg-[#2563EB] text-white flex items-center justify-center">
              <Activity className="w-4 h-4" />
            </div>
            <span className="text-base font-bold text-[#111827] tracking-tight">
              WiFall Sentinel
            </span>
          </div>

          {/* Centered Pill Navigation (Desktop lg+) */}
          <nav
            className="hidden lg:flex items-center gap-1 rounded-full bg-[#F1F3F7] p-1"
            aria-label="Main navigation"
          >
            {NAV_ITEMS.map((item) => {
              const isActive = item.id === activeSection
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectSection(item.id)}
                  className={`rounded-full px-4 py-1.5 text-xs font-medium transition-colors duration-150 cursor-pointer whitespace-nowrap ${
                    isActive
                      ? 'bg-[#111827] text-white font-semibold'
                      : 'text-[#6B7280] hover:text-[#111827]'
                  }`}
                >
                  {item.label}
                </button>
              )
            })}
          </nav>

          {/* Right Status + Mobile Drawer Trigger */}
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="hidden sm:flex items-center gap-2 rounded-full bg-white border border-[#E5E7EB] px-3 py-1.5 text-xs">
              <span
                className={`w-2 h-2 rounded-full ${
                  health ? 'bg-[#2563EB]' : apiError ? 'bg-red-500' : 'bg-[#6B7280]'
                }`}
              />
              <span className="font-medium text-[#111827]">
                {health ? 'API Connected' : apiError ? 'API Offline' : 'Checking API'}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden rounded-full bg-white border border-[#E5E7EB] p-2 text-[#111827]"
              aria-label="Open navigation"
            >
              <Menu className="w-4 h-4" />
            </button>
          </div>
        </header>

        {/* Mobile / Tablet Slide-over Navigation */}
        {mobileOpen && (
          <div className="fixed inset-0 z-50 lg:hidden flex">
            <div
              className="fixed inset-0 bg-[#111827]/25"
              onClick={() => setMobileOpen(false)}
            />
            <aside className="relative z-10 w-72 max-w-[85vw] bg-white p-5 h-full shadow-2xl flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between mb-6">
                  <div className="flex items-center gap-2.5">
                    <div className="w-8 h-8 rounded-full bg-[#2563EB] text-white flex items-center justify-center">
                      <Activity className="w-4 h-4" />
                    </div>
                    <span className="text-sm font-bold text-[#111827]">
                      WiFall Sentinel
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setMobileOpen(false)}
                    className="rounded-full border border-[#E5E7EB] p-1.5 text-[#111827]"
                    aria-label="Close navigation"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <nav className="flex flex-col gap-1.5">
                  {NAV_ITEMS.map((item) => {
                    const isActive = item.id === activeSection
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => {
                          onSelectSection(item.id)
                          setMobileOpen(false)
                        }}
                        className={`flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-left text-sm cursor-pointer ${
                          isActive
                            ? 'bg-[#111827] text-white font-semibold'
                            : 'text-[#6B7280] hover:bg-[#F8F9FC] hover:text-[#111827]'
                        }`}
                      >
                        {NAV_ICONS[item.id]}
                        <span>{item.label}</span>
                      </button>
                    )
                  })}
                </nav>
              </div>
              <div className="rounded-xl bg-[#F8F9FC] border border-[#E5E7EB] p-3 text-xs text-[#6B7280]">
                {health ? `Connected (${health.service})` : apiError ? 'Flask API offline' : 'Checking API...'}
              </div>
            </aside>
          </div>
        )}

        {/* Page Title Row */}
        <div className="flex flex-wrap items-end justify-between gap-4 mb-6">
          <div>
            <h1 className="text-[22px] font-bold text-[#111827] tracking-tight">
              {currentItem.label}
            </h1>
            <p className="text-[13px] text-[#6B7280] mt-0.5">{currentItem.subtitle}</p>
          </div>
          <div className="rounded-full bg-white border border-[#E5E7EB] px-3.5 py-1.5 text-xs font-medium text-[#6B7280]">
            Academic ML Demonstration · LOPO LinearSVC
          </div>
        </div>

        <main className="space-y-6">{children}</main>
      </div>
    </div>
  )
}
