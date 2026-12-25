import { useEffect, useState } from 'react'
import { api, PAUSE_GASP_BADGE, ScreeningRow, SessionDetail } from '../api'

interface Props {
  session: SessionDetail | null
}

const STOP_BANG_ITEMS: Array<[string, string]> = [
  ['snoring', 'Snoring loudly (louder than talking or heard through closed doors)?'],
  ['tired', 'Tired, fatigued, or sleepy during the daytime?'],
  ['observed', 'Anyone observed you stop breathing or choking during sleep?'],
  ['pressure', 'High blood pressure (treated or untreated)?'],
  ['bmi', 'BMI more than 35 kg/m²?'],
  ['age', 'Age older than 50?'],
  ['neck', 'Neck circumference > 40 cm (15.7 in)?'],
  ['gender', 'Biological sex male?'],
]

const ESS_ITEMS = [
  'Sitting and reading',
  'Watching TV',
  'Sitting inactive in a public place',
  'As a passenger in a car for an hour',
  'Lying down to rest in the afternoon',
  'Sitting and talking to someone',
  'Sitting quietly after lunch (no alcohol)',
  'In a car, stopped in traffic for a few minutes',
]

export default function DoctorExport({ session }: Props) {
  const [sb, setSb] = useState<Record<string, boolean>>({})
  const [ess, setEss] = useState<Record<string, number>>({})
  const [history, setHistory] = useState<ScreeningRow[]>([])

  async function refresh() {
    setHistory(await api.listScreenings())
  }

  useEffect(() => {
    void refresh()
  }, [])

  async function saveStopBang() {
    await api.createScreening({ kind: 'stop_bang', answers: sb })
    void refresh()
  }

  async function saveEss() {
    const payload: Record<string, number> = {}
    ESS_ITEMS.forEach((_, idx) => {
      payload[`q${idx + 1}`] = ess[`q${idx + 1}`] ?? 0
    })
    await api.createScreening({ kind: 'ess', answers: payload })
    void refresh()
  }

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-amber-700/80 bg-amber-950/30 px-4 py-3 text-xs text-amber-200">
        {PAUSE_GASP_BADGE} Exports are self-contained HTML (use browser Print → Save as PDF) and ZIP bundles with flagged WAV clips + CSV/JSON.
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <h2 className="text-base font-semibold">Export Session Bundle</h2>
        {!session ? (
          <p className="mt-2 text-sm text-slate-400">Select a session from Capture to generate reports.</p>
        ) : (
          <div className="mt-3 flex flex-wrap gap-3">
            <a
              href={`/api/sessions/${session.id}/export/html`}
              target="_blank"
              rel="noreferrer"
              className="rounded-md bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500"
            >
              Open Printable HTML / PDF Report
            </a>
            <a
              href={`/api/sessions/${session.id}/export/zip`}
              className="rounded-md border border-slate-700 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-100 hover:bg-slate-700"
            >
              Download Clip + CSV/JSON ZIP
            </a>
          </div>
        )}
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900 p-5">
          <h3 className="text-sm font-semibold">STOP-Bang Screening (0–8)</h3>
          <div className="space-y-2 text-xs">
            {STOP_BANG_ITEMS.map(([key, label]) => (
              <label key={key} className="flex items-start gap-2">
                <input
                  type="checkbox"
                  checked={Boolean(sb[key])}
                  onChange={(e) => setSb({ ...sb, [key]: e.target.checked })}
                  className="mt-0.5"
                />
                <span>{label}</span>
              </label>
            ))}
          </div>
          <button
            onClick={saveStopBang}
            className="w-full rounded-md bg-emerald-600 px-3 py-2 text-xs font-medium text-white hover:bg-emerald-500"
          >
            Save STOP-Bang
          </button>
        </div>

        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900 p-5">
          <h3 className="text-sm font-semibold">Epworth Sleepiness Scale (ESS, 0–24)</h3>
          <div className="space-y-2 text-xs">
            {ESS_ITEMS.map((label, idx) => {
              const k = `q${idx + 1}`
              return (
                <div key={k} className="flex items-center justify-between gap-2">
                  <span>{label}</span>
                  <select
                    value={ess[k] ?? 0}
                    onChange={(e) => setEss({ ...ess, [k]: Number(e.target.value) })}
                    className="rounded border border-slate-700 bg-slate-950 px-2 py-1"
                  >
                    <option value={0}>0 (Never)</option>
                    <option value={1}>1 (Slight)</option>
                    <option value={2}>2 (Moderate)</option>
                    <option value={3}>3 (High)</option>
                  </select>
                </div>
              )
            })}
          </div>
          <button
            onClick={saveEss}
            className="w-full rounded-md bg-emerald-600 px-3 py-2 text-xs font-medium text-white hover:bg-emerald-500"
          >
            Save ESS
          </button>
        </div>
      </div>

      {history.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
          <h3 className="mb-2 text-sm font-semibold">Saved Screenings</h3>
          <ul className="space-y-1 text-xs text-slate-300">
            {history.map((h) => (
              <li key={h.id}>
                <strong>{h.kind === 'stop_bang' ? 'STOP-Bang' : 'ESS'}</strong>: {h.total_score} ({h.risk_band}) —{' '}
                {h.created_at.slice(0, 10)}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
