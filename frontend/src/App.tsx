import { useEffect, useState } from 'react'
import { api, SessionDetail, SessionSummaryRow } from './api'
import Capture from './pages/Capture'
import DoctorExport from './pages/DoctorExport'
import MorningReport from './pages/MorningReport'
import RemedyLab from './pages/RemedyLab'

type Tab = 'capture' | 'report' | 'remedy' | 'export'

export default function App() {
  const [tab, setTab] = useState<Tab>('capture')
  const [sessions, setSessions] = useState<SessionSummaryRow[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [activeSession, setActiveSession] = useState<SessionDetail | null>(null)
  const [health, setHealth] = useState<{ yamnet_loaded: boolean; ffmpeg_available: boolean } | null>(null)

  async function refreshSessions() {
    const list = await api.listSessions()
    setSessions(list)
    if (!activeId && list.length > 0) {
      setActiveId(list[0].id)
    }
  }

  async function loadSession(id: string) {
    const detail = await api.getSession(id)
    setActiveId(id)
    setActiveSession(detail)
  }

  useEffect(() => {
    void api.health().then(setHealth).catch(() => setHealth(null))
    void refreshSessions()
  }, [])

  useEffect(() => {
    if (activeId) void loadSession(activeId)
  }, [activeId])

  const tabs: Array<[Tab, string]> = [
    ['capture', 'Capture'],
    ['report', 'Morning Report'],
    ['remedy', 'Remedy Lab'],
    ['export', 'Doctor Export'],
  ]

  return (
    <div className="mx-auto min-h-screen max-w-6xl px-4 py-6">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Snore MVP <span className="text-xs font-normal text-slate-400">v0.1.1 &middot; AGPLv3 &middot; 100% Offline</span></h1>
          <p className="text-xs text-slate-400">
            YAMNet: {health?.yamnet_loaded ? 'Ready' : 'Missing'} &middot; ffmpeg/libopus: {health?.ffmpeg_available ? 'Ready' : 'Missing'}
          </p>
        </div>

        <nav className="flex gap-1 rounded-lg border border-slate-800 bg-slate-900 p-1">
          {tabs.map(([id, label]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium ${
                tab === id ? 'bg-sky-600 text-white' : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>

      <main>
        {tab === 'capture' && (
          <Capture
            sessions={sessions}
            onRefresh={() => void refreshSessions()}
            onSessionReady={(id) => {
              void loadSession(id)
              setTab('report')
            }}
          />
        )}
        {tab === 'report' && (
          <MorningReport session={activeSession} onReloadSession={(id) => void loadSession(id)} />
        )}
        {tab === 'remedy' && (
          <RemedyLab session={activeSession} onReloadSession={(id) => void loadSession(id)} />
        )}
        {tab === 'export' && <DoctorExport session={activeSession} />}
      </main>
    </div>
  )
}
