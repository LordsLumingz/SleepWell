export interface EpochRow {
  epoch_index: number
  start_ms: number
  end_ms: number
  avg_snr_db: number
  peak_snr_db: number
  snore_ratio: number
  severity_bucket: string
  snore_count: number
  pause_gasp_count: number
}

export interface EventRow {
  id: string
  session_id: string
  start_ms: number
  end_ms: number
  model_conf: number
  snr_db: number
  peak_snr_db: number
  event_type: 'snore' | 'pause_gasp'
  top_label: string
  meta?: {
    silence_ms?: number
    prior_snore_count?: number
    badge?: string
    cough_score?: number
    speech_score?: number
  }
}

export interface LabelRow {
  id: string
  session_id: string
  event_id: string | null
  start_ms: number
  end_ms: number
  tag: string
  note: string
  created_at: string
}

export interface SessionSummaryRow {
  id: string
  created_at: string
  started_at: string
  title: string
  source: 'live' | 'import'
  opus_path: string
  duration_ms: number
  noise_floor_dbfs: number
  snore_time_ms: number
  snore_pct: number
  snore_event_count: number
  snore_index_per_hr: number
  median_snr_db: number
  peak_snr_db: number
  pause_gasp_count: number
  snore_score: number
  severity_bucket: string
  factors: Record<string, string>
}

export interface SessionDetail extends SessionSummaryRow {
  epochs: EpochRow[]
  events: EventRow[]
  labels: LabelRow[]
}

export interface ExperimentRow {
  id: string
  name: string
  factor_name: string
  target_nights: number
  status: string
  notes: string
  trial_n: number
  baseline_n: number
  trial_avg_score: number | null
  baseline_avg_score: number | null
  delta_pct: number | null
}

export interface ScreeningRow {
  id: string
  created_at: string
  kind: 'stop_bang' | 'ess'
  answers: Record<string, unknown>
  total_score: number
  risk_band: string
}

export interface DebugFrame {
  t_ms: number
  band_dbfs: number
  floor_dbfs: number
  snr_db: number
}

export interface DebugRejectedEvent {
  reason: 'too_short' | 'too_long' | 'yamnet_rejected' | 'silence_too_long'
  start_ms: number
  end_ms: number
  duration_ms?: number
  silence_ms?: number
  peak_snr_db?: number
  top_label?: string
  snoring_score?: number
}

export interface DebugTracePayload {
  version: number
  gate_snr_db: number
  noise_floor_window_frames: number
  noise_floor_ema_alpha: number
  gate_max_duration_ms: number
  pause_max_silence_ms: number
  frames: DebugFrame[]
  rejected: DebugRejectedEvent[]
}

export const PAUSE_GASP_BADGE = 'Non-diagnostic acoustic event — for clinician review.'

export function fmtMs(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000))
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  const s = sec % 60
  return [h, m, s].map((v) => String(v).padStart(2, '0')).join(':')
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`${res.status}: ${text || res.statusText}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => req<{ status: string; yamnet_loaded: boolean; ffmpeg_available: boolean }>('/api/health'),
  listSessions: () => req<SessionSummaryRow[]>('/api/sessions'),
  getSession: (id: string) => req<SessionDetail>(`/api/sessions/${id}`),
  getSessionDebug: async (id: string): Promise<DebugTracePayload | null> => {
    const res = await fetch(`/api/sessions/${id}/debug`)
    if (res.status === 404) return null
    if (!res.ok) return null
    return res.json() as Promise<DebugTracePayload>
  },
  deleteSession: (id: string) => req<{ deleted: boolean }>(`/api/sessions/${id}`, { method: 'DELETE' }),
  importAudio: (form: FormData) => req<SessionDetail>('/api/sessions/import', { method: 'POST', body: form }),
  addLabel: (sessionId: string, body: { start_ms: number; end_ms: number; tag: string; event_id?: string | null; note?: string }) =>
    req<unknown>(`/api/sessions/${sessionId}/labels`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  deleteLabel: (labelId: string) => req<unknown>(`/api/labels/${labelId}`, { method: 'DELETE' }),
  setFactors: (sessionId: string, factors: Record<string, string>) =>
    req<Record<string, string>>(`/api/sessions/${sessionId}/factors`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ factors }),
    }),
  listExperiments: () => req<ExperimentRow[]>('/api/experiments'),
  createExperiment: (body: { name: string; factor_name: string; target_nights: number; notes?: string }) =>
    req<ExperimentRow>('/api/experiments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  listScreenings: () => req<ScreeningRow[]>('/api/screenings'),
  createScreening: (body: { kind: 'stop_bang' | 'ess'; answers: Record<string, unknown> }) =>
    req<ScreeningRow>('/api/screenings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  liveStart: (title: string, calibration_s: number) =>
    req<Record<string, unknown>>('/api/live/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, calibration_s }),
    }),
  liveStatus: () =>
    req<{
      running: boolean
      calibrated: boolean
      elapsed_ms: number
      noise_floor_dbfs: number
      current_snr_db: number
      snore_events: number
      pause_gasp_events: number
      error: string | null
      last_session_id: string | null
    }>('/api/live/status'),
  liveStop: () => req<{ last_session_id: string | null; error: string | null }>('/api/live/stop', { method: 'POST' }),
}
