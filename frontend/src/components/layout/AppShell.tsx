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
  { id: 'overview', label: 'Overview', subtitle: 'Project & ML Pipeline' },
  { id: 'dataset', label: 'Dataset Explorer', subtitle: 'WiFall Composition' },
  { id: 'evaluation', label: 'Model Evaluation', subtitle: 'Baseline vs Tuned' },
  { id: 'participants', label: 'Participants', subtitle: 'LOPO Breakdown' },
  { id: 'error-analysis', label: 'Error Analysis', subtitle: 'Features & Scores' },
  { id: 'replay', label: 'Dataset Replay', subtitle: 'Window Playback' },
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

  const sidebarContent = (
    <div className="flex flex-col h-full justify-between gap-6">
      <div>
        <div className="flex items-center gap-3 px-2 mb-8">
          <div className="neu-raised-sm rounded-2xl p-2.5 text-[#3369B9]">
            <Activity className="w-5 h-5" />
          </div>
          <div>
            <p className="text-sm font-bold text-[#252B3A] leading-tight">
              WiFall Sentinel
            </p>
            <p className="text-[11px] font-medium text-[#707789]">
              Academic ML Demo
            </p>
          </div>
        </div>

        <nav className="flex flex-col gap-2" aria-label="Main navigation">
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
                className={`w-full flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-left transition-all duration-150 cursor-pointer ${
                  isActive
                    ? 'bg-[#FFFFFF] text-[#3369B9] font-semibold shadow-[2px_2px_8px_rgba(195,195,206,0.45)] border-l-2 border-[#3369B9]'
                    : 'text-[#252B3A] hover:bg-[#FFFFFF]/60'
                }`}
              >
                <span className={isActive ? 'text-[#3369B9]' : 'text-[#707789]'}>
                  {NAV_ICONS[item.id]}
                </span>
                <div className="min-w-0">
                  <p className="text-sm leading-tight truncate">{item.label}</p>
                  <p className="text-[11px] text-[#707789] truncate">
                    {item.subtitle}
                  </p>
                </div>
              </button>
            )
          })}
        </nav>
      </div>

      <div className="neu-inset rounded-2xl p-4 text-xs">
        <p className="font-semibold text-[#252B3A]">Backend Status</p>
        <p className="text-[#707789] mt-1">
          {health
            ? `Connected (${health.service})`
            : apiError
              ? 'Flask API offline'
              : 'Checking API...'}
        </p>
      </div>
    </div>
  )

  return (
    <div className="min-h-screen bg-[#E0E0EA] text-[#252B3A] flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-64 shrink-0 p-5">
        <div className="neu-raised rounded-2xl p-5 h-[calc(100vh-2.5rem)] sticky top-5">
          {sidebarContent}
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-[#252B3A]/20 backdrop-blur-[1px]"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-72 max-w-[85vw] bg-[#E0E0EA] p-5 h-full shadow-2xl">
            <div className="flex justify-end mb-2">
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                className="neu-raised-sm rounded-xl p-2 text-[#252B3A]"
                aria-label="Close navigation"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 min-w-0 p-4 sm:p-5 lg:py-5 lg:pr-6 lg:pl-0">
        <header className="neu-raised rounded-2xl px-6 py-4 mb-6 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden neu-raised-sm rounded-xl p-2 text-[#252B3A]"
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div>
              <h1 className="text-xl font-bold text-[#252B3A]">
                {currentItem.label}
              </h1>
              <p className="text-xs text-[#707789]">{currentItem.subtitle}</p>
            </div>
          </div>

          <div className="neu-inset rounded-2xl px-4 py-2 text-xs font-medium text-[#707789]">
            WiFi CSI Fall Detection · Academic Presentation
          </div>
        </header>

        <main className="space-y-6">{children}</main>
      </div>
    </div>
  )
}
