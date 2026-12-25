import { useEffect, useMemo, useState } from 'react'
import { api, DebugRejectedEvent, DebugTracePayload, fmtMs } from '../api'

interface Props {
  sessionId: string
  onSeek: (ms: number) => void
}

type FilterKey = 'all' | 'too_long' | 'yamnet_rejected' | 'silence_too_long'

const FILTER_LABELS: Record<FilterKey, string> = {
  all: 'All',
  too_long: '>3500 ms capped',
  yamnet_rejected: 'YAMNet rejected',
  silence_too_long: '>90 s pause suppressed',
}

const REASON_BADGE: Record<DebugRejectedEvent['reason'], string> = {
  too_short: 'bg-slate-800 text-slate-300',
  too_long: 'bg-orange-900/60 text-orange-200',
  yamnet_rejected: 'bg-indigo-900/60 text-indigo-200',
  silence_too_long: 'bg-amber-900/60 text-amber-200',
}

export default function DevDebugPanel({ sessionId, onSeek }: Props) {
  const [trace, setTrace] = useState<DebugTracePayload | null>(null)
  const [open, setOpen] = useState(false)
  const [filter, setFilter] = useState<FilterKey>('all')

  useEffect(() => {
    let active = true
    setTrace(null)
    api
      .getSessionDebug(sessionId)
      .then((data) => {
        if (active) setTrace(data)
      })
      .catch(() => {
        if (active) setTrace(null)
      })
    return () => {
      active = false
    }
  }, [sessionId])

  const filteredRejected = useMemo(() => {
    if (!trace) return []
    if (filter === 'all') return trace.rejected
    return trace.rejected.filter((item) => item.reason === filter)
  }, [trace, filter])

  const counts = useMemo(() => {
    const out: Record<FilterKey, number> = {
      all: 0,
      too_long: 0,
      yamnet_rejected: 0,
      silence_too_long: 0,
    }
    if (!trace) return out
    out.all = trace.rejected.length
    for (const r of trace.rejected) {
      if (r.reason === 'too_long') out.too_long += 1
      else if (r.reason === 'yamnet_rejected') out.yamnet_rejected += 1
      else if (r.reason === 'silence_too_long') out.silence_too_long += 1
    }
    return out
  }, [trace])

  // Render nothing when debug sidecar JSON is absent
  if (!trace) return null

  return (
    <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/70 p-4">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between text-left text-xs font-semibold text-slate-300 hover:text-white"
      >
        <span>Dev DSP Inspector</span>
        <span className="font-mono text-slate-400">
          {open ? 'Hide' : 'Show'} · {trace.frames.length} pts · {trace.rejected.length} rejected
        </span>
      </button>

      {open && (
        <div className="mt-4 space-y-4">
          <div className="flex flex-wrap gap-3 text-[11px] text-slate-400">
            <span>Gate SNR: +{trace.gate_snr_db} dB</span>
            <span>Floor window: {trace.noise_floor_window_frames} frames</span>
            <span>EMA α: {trace.noise_floor_ema_alpha}</span>
            <span>Max seg: {trace.gate_max_duration_ms} ms</span>
            <span>Max pause: {Math.round(trace.pause_max_silence_ms / 1000)} s</span>
          </div>

          <NoiseFloorChart trace={trace} onSeek={onSeek} />

          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {(['all', 'too_long', 'yamnet_rejected', 'silence_too_long'] as FilterKey[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setFilter(key)}
                  className={`rounded-full px-2.5 py-0.5 text-[11px] ${
                    filter === key
                      ? 'bg-sky-600 text-white'
                      : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                  }`}
                >
                  {FILTER_LABELS[key]} ({counts[key]})
                </button>
              ))}
            </div>

            {filteredRejected.length === 0 ? (
              <p className="text-xs text-slate-400">No rejected events for this filter.</p>
            ) : (
              <div className="max-h-60 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 border-b border-slate-800 bg-slate-900 uppercase text-slate-400">
                    <tr>
                      <th className="py-1.5 pr-3">Time</th>
                      <th className="py-1.5 pr-3">Reason</th>
                      <th className="py-1.5 pr-3">Duration</th>
                      <th className="py-1.5">Details</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {filteredRejected.map((ev, idx) => {
                      const durMs = ev.silence_ms ?? ev.duration_ms ?? Math.max(0, ev.end_ms - ev.start_ms)
                      return (
                        <tr key={`${ev.reason}-${ev.start_ms}-${idx}`}>
                          <td className="py-1.5 pr-3">
                            <button
                              type="button"
                              onClick={() => onSeek(ev.start_ms)}
                              className="font-mono text-sky-300 hover:underline"
                            >
                              {fmtMs(ev.start_ms)}
                            </button>
                          </td>
                          <td className="py-1.5 pr-3">
                            <span className={`rounded px-1.5 py-0.5 text-[11px] ${REASON_BADGE[ev.reason]}`}>
                              {ev.reason}
                            </span>
                          </td>
                          <td className="py-1.5 pr-3 font-mono text-slate-300">
                            {(durMs / 1000).toFixed(2)} s
                          </td>
                          <td className="py-1.5 text-slate-400">
                            {ev.reason === 'yamnet_rejected'
                              ? `top: ${ev.top_label ?? 'unknown'} · snore: ${(ev.snoring_score ?? 0).toFixed(3)}`
                              : ev.peak_snr_db !== undefined
                                ? `peak SNR ${ev.peak_snr_db.toFixed(1)} dB`
                                : ''}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

function NoiseFloorChart({ trace, onSeek }: { trace: DebugTracePayload; onSeek: (ms: number) => void }) {
  const frames = trace.frames
  if (frames.length < 2) {
    return <p className="text-xs text-slate-400">Not enough trace frames to plot noise floor.</p>
  }

  const width = 760
  const height = 160
  const padL = 42
  const padR = 12
  const padT = 10
  const padB = 22
  const pw = width - padL - padR
  const ph = height - padT - padB

  const tMin = frames[0].t_ms
  const tMax = Math.max(tMin + 1, frames[frames.length - 1].t_ms)
  const vals: number[] = []
  for (const f of frames) {
    vals.push(f.band_dbfs, f.floor_dbfs, f.floor_dbfs + trace.gate_snr_db)
  }
  const yMin = Math.floor(Math.min(...vals, -70) / 5) * 5
  const yMax = Math.ceil(Math.max(...vals, -10) / 5) * 5
  const ySpan = Math.max(1, yMax - yMin)

  const toX = (t: number) => padL + ((t - tMin) / (tMax - tMin)) * pw
  const toY = (db: number) => padT + (1 - (db - yMin) / ySpan) * ph

  const makePath = (fn: (f: DebugTracePayload['frames'][number]) => number) =>
    frames
      .map((f, i) => `${i === 0 ? 'M' : 'L'}${toX(f.t_ms).toFixed(1)},${toY(fn(f)).toFixed(1)}`)
      .join(' ')

  const bandPath = makePath((f) => f.band_dbfs)
  const floorPath = makePath((f) => f.floor_dbfs)
  const thrPath = makePath((f) => f.floor_dbfs + trace.gate_snr_db)

  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
        <span>Noise Floor Trace (1 Hz, click chart to seek)</span>
        <span className="flex items-center gap-3">
          <span className="text-slate-500">━ band dBFS</span>
          <span className="text-emerald-400">━ smoothed floor</span>
          <span className="text-amber-400">┅ floor + {trace.gate_snr_db} dB</span>
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full cursor-pointer rounded-lg border border-slate-800 bg-slate-950"
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect()
          const relX = ((e.clientX - rect.left) / rect.width) * width
          const clamped = Math.max(padL, Math.min(width - padR, relX))
          const ratio = (clamped - padL) / pw
          onSeek(Math.round(tMin + ratio * (tMax - tMin)))
        }}
      >
        <line x1={padL} y1={padT + ph} x2={width - padR} y2={padT + ph} stroke="#334155" strokeWidth="1" />
        <line x1={padL} y1={padT} x2={padL} y2={padT + ph} stroke="#334155" strokeWidth="1" />
        <text x={4} y={padT + 9} fontSize="10" fill="#64748b">
          {yMax} dB
        </text>
        <text x={4} y={padT + ph} fontSize="10" fill="#64748b">
          {yMin} dB
        </text>
        <text x={padL} y={height - 6} fontSize="10" fill="#64748b">
          {fmtMs(tMin)}
        </text>
        <text x={width - padR - 46} y={height - 6} fontSize="10" fill="#64748b">
          {fmtMs(tMax)}
        </text>
        <path d={bandPath} fill="none" stroke="#64748b" strokeWidth="1" opacity="0.55" />
        <path d={thrPath} fill="none" stroke="#f59e0b" strokeWidth="1" strokeDasharray="4 3" opacity="0.8" />
        <path d={floorPath} fill="none" stroke="#34d399" strokeWidth="1.8" />
      </svg>
    </div>
  )
}
