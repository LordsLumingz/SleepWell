import { useRef, useState } from 'react'
import { api, EventRow, fmtMs, PAUSE_GASP_BADGE, SessionDetail } from '../api'
import DevDebugPanel from '../components/DevDebugPanel'

interface Props {
  session: SessionDetail | null
  onReloadSession: (id: string) => void
}

const BUCKET_COLOR: Record<string, string> = {
  Quiet: 'bg-slate-600',
  Light: 'bg-sky-500',
  Loud: 'bg-amber-500',
  Heavy: 'bg-red-500',
}

export default function MorningReport({ session, onReloadSession }: Props) {
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const [busyId, setBusyId] = useState<string | null>(null)

  if (!session) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-8 text-center text-sm text-slate-400">
        Select or import a session from the Capture tab to view the Morning Report.
      </div>
    )
  }

  function seekTo(ms: number) {
    if (!audioRef.current) return
    audioRef.current.currentTime = Math.max(0, ms / 1000)
    void audioRef.current.play()
  }

  async function tagEvent(ev: EventRow, tag: string) {
    if (!session) return
    setBusyId(ev.id)
    try {
      await api.addLabel(session.id, {
        event_id: ev.id,
        start_ms: ev.start_ms,
        end_ms: ev.end_ms,
        tag,
      })
      onReloadSession(session.id)
    } finally {
      setBusyId(null)
    }
  }

  async function addQuietSpotCheck() {
    if (!session || !audioRef.current) return
    const ms = Math.floor(audioRef.current.currentTime * 1000)
    await api.addLabel(session.id, {
      start_ms: ms,
      end_ms: Math.min(session.duration_ms, ms + 2000),
      tag: 'quiet_spot_check',
    })
    onReloadSession(session.id)
  }

  const labelByEvent = new Map<string, string>()
  for (const lb of session.labels) {
    if (lb.event_id) labelByEvent.set(lb.event_id, lb.tag)
  }

  return (
    <div className="space-y-6">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Metric label="Snore Score" value={`${session.snore_score}`} sub={session.severity_bucket} />
        <Metric label="Snore % of Night" value={`${session.snore_pct}%`} sub={fmtMs(session.snore_time_ms)} />
        <Metric label="Snore Index" value={`${session.snore_index_per_hr}/hr`} sub={`${session.snore_event_count} events`} />
        <Metric
          label="Median / Peak SNR"
          value={`${session.median_snr_db} / ${session.peak_snr_db} dB`}
          sub={`Floor ${session.noise_floor_dbfs} dBFS`}
        />
      </div>

      <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold">{session.title} — Full-Night Audio Scrubber</h2>
            <p className="text-xs text-slate-400">HTTP byte-range Opus stream. Click any timeline bar or event timestamp to jump & verify.</p>
          </div>
          <button
            onClick={addQuietSpotCheck}
            className="rounded-md border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs hover:bg-slate-700"
          >
            Mark Current Time: Quiet Spot Check
          </button>
        </div>
        <audio
          ref={audioRef}
          controls
          preload="metadata"
          src={`/api/sessions/${session.id}/audio`}
          className="w-full"
        />

        <div className="flex h-28 items-end gap-0.5 rounded-lg border border-slate-800 bg-slate-950 p-2">
          {session.epochs.map((ep) => {
            const pct = Math.max(4, Math.round(ep.snore_ratio * 100))
            return (
              <button
                key={ep.epoch_index}
                title={`${fmtMs(ep.start_ms)}: ${Math.round(ep.snore_ratio * 100)}% snore, peak ${ep.peak_snr_db} dB`}
                onClick={() => seekTo(ep.start_ms)}
                className="relative flex h-full flex-1 items-end rounded-sm hover:bg-slate-800/60"
              >
                <div
                  className={`w-full rounded-sm ${BUCKET_COLOR[ep.severity_bucket] ?? 'bg-slate-600'}`}
                  style={{ height: `${pct}%` }}
                />
                {ep.pause_gasp_count > 0 && (
                  <span className="absolute left-1/2 top-0 h-2 w-2 -translate-x-1/2 rounded-full bg-amber-300" />
                )}
              </button>
            )
          })}
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold">Detected Events ({session.events.length})</h3>
          <span className="text-xs text-amber-300">{PAUSE_GASP_BADGE}</span>
        </div>
        {session.events.length === 0 ? (
          <p className="text-sm text-slate-400">No snore or pause+gasp events detected above current thresholds.</p>
        ) : (
          <div className="max-h-96 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 border-b border-slate-800 bg-slate-900 uppercase text-slate-400">
                <tr>
                  <th className="py-2 pr-3">Time</th>
                  <th className="py-2 pr-3">Type</th>
                  <th className="py-2 pr-3">SNR</th>
                  <th className="py-2 pr-3">Conf / Label</th>
                  <th className="py-2">1-Click Ground Truth</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {session.events.map((ev) => {
                  const tag = labelByEvent.get(ev.id)
                  return (
                    <tr key={ev.id} className={ev.event_type === 'pause_gasp' ? 'bg-amber-950/20' : ''}>
                      <td className="py-2 pr-3">
                        <button onClick={() => seekTo(ev.start_ms)} className="font-mono text-sky-300 hover:underline">
                          {fmtMs(ev.start_ms)}–{fmtMs(ev.end_ms)}
                        </button>
                      </td>
                      <td className="py-2 pr-3">
                        {ev.event_type === 'pause_gasp' ? (
                          <span className="rounded bg-amber-900/60 px-1.5 py-0.5 text-amber-200">
                            Pause+Gasp ({((ev.meta?.silence_ms ?? 0) / 1000).toFixed(0)}s)
                          </span>
                        ) : (
                          <span className="text-slate-200">Snore</span>
                        )}
                      </td>
                      <td className="py-2 pr-3">{ev.snr_db} dB</td>
                      <td className="py-2 pr-3">
                        {ev.model_conf.toFixed(2)} <span className="text-slate-400">({ev.top_label})</span>
                      </td>
                      <td className="py-2">
                        <div className="flex flex-wrap items-center gap-1">
                          <button
                            disabled={busyId === ev.id}
                            onClick={() => tagEvent(ev, ev.event_type === 'pause_gasp' ? 'pause_gasp' : 'true_snore')}
                            className={`rounded px-2 py-0.5 ${tag === 'true_snore' || tag === 'pause_gasp' ? 'bg-emerald-600 text-white' : 'bg-slate-800 hover:bg-slate-700'}`}
                          >
                            Confirm
                          </button>
                          <button
                            disabled={busyId === ev.id}
                            onClick={() => tagEvent(ev, 'false_positive_noise')}
                            className={`rounded px-2 py-0.5 ${tag === 'false_positive_noise' ? 'bg-red-600 text-white' : 'bg-slate-800 hover:bg-slate-700'}`}
                          >
                            FP: Noise
                          </button>
                          <button
                            disabled={busyId === ev.id}
                            onClick={() => tagEvent(ev, 'false_positive_cough')}
                            className={`rounded px-2 py-0.5 ${tag === 'false_positive_cough' ? 'bg-red-600 text-white' : 'bg-slate-800 hover:bg-slate-700'}`}
                          >
                            FP: Cough
                          </button>
                          <button
                            disabled={busyId === ev.id}
                            onClick={() => tagEvent(ev, 'false_positive_speech')}
                            className={`rounded px-2 py-0.5 ${tag === 'false_positive_speech' ? 'bg-red-600 text-white' : 'bg-slate-800 hover:bg-slate-700'}`}
                          >
                            FP: Speech
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
      <DevDebugPanel sessionId={session.id} onSeek={seekTo} />
    </div>
  )
}

function Metric({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
      <div className="text-[11px] uppercase tracking-wide text-slate-400">{label}</div>
      <div className="mt-1 text-2xl font-bold">{value}</div>
      <div className="text-xs text-slate-400">{sub}</div>
    </div>
  )
}
