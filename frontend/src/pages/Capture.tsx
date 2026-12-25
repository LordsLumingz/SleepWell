import { useEffect, useState } from 'react'
import { api, fmtMs, SessionSummaryRow } from '../api'

interface Props {
  sessions: SessionSummaryRow[]
  onSessionReady: (sessionId: string) => void
  onRefresh: () => void
}

export default function Capture({ sessions, onSessionReady, onRefresh }: Props) {
  const [title, setTitle] = useState('Imported Night')
  const [file, setFile] = useState<File | null>(null)
  const [calibrationS, setCalibrationS] = useState(12)
  const [snrThreshold, setSnrThreshold] = useState(6)
  const [yamnetThreshold, setYamnetThreshold] = useState(0.25)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [liveTitle, setLiveTitle] = useState('Overnight Capture')
  const [liveStatus, setLiveStatus] = useState<Awaited<ReturnType<typeof api.liveStatus>> | null>(null)

  useEffect(() => {
    const timer = window.setInterval(async () => {
      try {
        const st = await api.liveStatus()
        setLiveStatus(st)
      } catch {
        /* ignore transient poll error */
      }
    }, 1000)
    return () => window.clearInterval(timer)
  }, [])

  async function handleImport(e: React.FormEvent) {
    e.preventDefault()
    if (!file) return
    setBusy(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('title', title)
      form.append('calibration_s', String(calibrationS))
      form.append('gate_snr_db', String(snrThreshold))
      form.append('yamnet_threshold', String(yamnetThreshold))
      const created = await api.importAudio(form)
      onRefresh()
      onSessionReady(created.id)
    } catch (err) {
      setError(String(err))
    } finally {
      setBusy(false)
    }
  }

  async function handleStartLive() {
    setError(null)
    try {
      await api.liveStart(liveTitle, calibrationS)
      setLiveStatus(await api.liveStatus())
    } catch (err) {
      setError(String(err))
    }
  }

  async function handleStopLive() {
    setBusy(true)
    setError(null)
    try {
      const res = await api.liveStop()
      onRefresh()
      if (res.last_session_id) onSessionReady(res.last_session_id)
      if (res.error) setError(res.error)
    } catch (err) {
      setError(String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-lg border border-red-700 bg-red-950/60 px-4 py-3 text-sm text-red-200">
          {error}
        </div>
      )}

      <div className="grid gap-6 md:grid-cols-2">
        <form onSubmit={handleImport} className="space-y-4 rounded-xl border border-slate-800 bg-slate-900 p-5">
          <h2 className="text-lg font-semibold">Batch Audio Import</h2>
          <p className="text-xs text-slate-400">
            Accepts WAV, M4A, MP3, Opus, or FLAC. Transcodes locally to 20 kbps Opus and runs the causal streaming pipeline.
          </p>
          <div className="space-y-1">
            <label className="text-xs text-slate-300">Session Title</label>
            <input
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
            />
          </div>
          <div className="space-y-1">
            <label className="text-xs text-slate-300">Audio File</label>
            <input
              type="file"
              accept="audio/*,.opus,.m4a,.wav,.mp3,.flac"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="w-full text-sm text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-sky-600 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-white hover:file:bg-sky-500"
            />
          </div>
          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="text-xs text-slate-400">Calib (s)</label>
              <input
                type="number"
                min={5}
                max={30}
                value={calibrationS}
                onChange={(e) => setCalibrationS(Number(e.target.value))}
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm"
              />
            </div>
            <div>
              <label className="text-xs text-slate-400">SNR Gate (dB)</label>
              <input
                type="number"
                step="0.5"
                value={snrThreshold}
                onChange={(e) => setSnrThreshold(Number(e.target.value))}
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm"
              />
            </div>
            <div>
              <label className="text-xs text-slate-400">YAMNet Thr</label>
              <input
                type="number"
                step="0.05"
                min={0.05}
                max={0.95}
                value={yamnetThreshold}
                onChange={(e) => setYamnetThreshold(Number(e.target.value))}
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm"
              />
            </div>
          </div>
          <button
            type="submit"
            disabled={!file || busy}
            className="w-full rounded-md bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-40"
          >
            {busy ? 'Processing…' : 'Import & Analyze'}
          </button>
        </form>

        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900 p-5">
          <h2 className="text-lg font-semibold">Live Laptop Mic Capture</h2>
          <p className="text-xs text-slate-400">
            Starts with a {calibrationS}s bedtime room-noise calibration window to lock your AC/fan ambient floor.
          </p>
          <div className="space-y-1">
            <label className="text-xs text-slate-300">Session Title</label>
            <input
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm"
              value={liveTitle}
              onChange={(e) => setLiveTitle(e.target.value)}
              disabled={Boolean(liveStatus?.running)}
            />
          </div>

          <div className="grid grid-cols-2 gap-3 rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
            <div>
              <div className="text-slate-400">Status</div>
              <div className="font-semibold text-slate-100">
                {liveStatus?.running
                  ? liveStatus.calibrated
                    ? 'Recording'
                    : 'Calibrating room noise…'
                  : 'Idle'}
              </div>
            </div>
            <div>
              <div className="text-slate-400">Elapsed</div>
              <div className="font-semibold">{fmtMs(liveStatus?.elapsed_ms ?? 0)}</div>
            </div>
            <div>
              <div className="text-slate-400">Noise Floor</div>
              <div className="font-semibold">{liveStatus?.noise_floor_dbfs ?? -60} dBFS</div>
            </div>
            <div>
              <div className="text-slate-400">Live SNR / Snores</div>
              <div className="font-semibold">
                {liveStatus?.current_snr_db ?? 0} dB / {liveStatus?.snore_events ?? 0}
              </div>
            </div>
          </div>

          {!liveStatus?.running ? (
            <button
              onClick={handleStartLive}
              className="w-full rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500"
            >
              Start Live Capture
            </button>
          ) : (
            <button
              onClick={handleStopLive}
              disabled={busy}
              className="w-full rounded-md bg-red-600 px-4 py-2 text-sm font-medium text-white hover:bg-red-500 disabled:opacity-40"
            >
              {busy ? 'Encoding Opus…' : 'Stop & Save Session'}
            </button>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <h3 className="mb-3 text-sm font-semibold text-slate-200">Recent Sessions</h3>
        {sessions.length === 0 ? (
          <p className="text-sm text-slate-400">No sessions recorded yet. Import an audio file or start a live capture.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Title</th>
                  <th className="py-2 pr-4">Source</th>
                  <th className="py-2 pr-4">Duration</th>
                  <th className="py-2 pr-4">Score</th>
                  <th className="py-2 pr-4">Snore %</th>
                  <th className="py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {sessions.map((s) => (
                  <tr key={s.id}>
                    <td className="py-2 pr-4 font-medium">{s.title}</td>
                    <td className="py-2 pr-4 text-xs text-slate-400">{s.source}</td>
                    <td className="py-2 pr-4 text-xs">{fmtMs(s.duration_ms)}</td>
                    <td className="py-2 pr-4">
                      {s.snore_score} <span className="text-xs text-slate-400">({s.severity_bucket})</span>
                    </td>
                    <td className="py-2 pr-4">{s.snore_pct}%</td>
                    <td className="py-2">
                      <button
                        onClick={() => onSessionReady(s.id)}
                        className="rounded bg-slate-800 px-2.5 py-1 text-xs text-sky-300 hover:bg-slate-700"
                      >
                        Open Report
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
