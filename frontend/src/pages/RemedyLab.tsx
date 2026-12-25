import { useEffect, useState } from 'react'
import { api, ExperimentRow, SessionDetail } from '../api'

interface Props {
  session: SessionDetail | null
  onReloadSession: (id: string) => void
}

const PRESET_FACTORS = ['nasal_strip', 'side_sleep', 'mouth_tape', 'wedge_pillow', 'no_alcohol', 'humidifier']

export default function RemedyLab({ session, onReloadSession }: Props) {
  const [experiments, setExperiments] = useState<ExperimentRow[]>([])
  const [newName, setNewName] = useState('')
  const [newFactor, setNewFactor] = useState('nasal_strip')
  const [targetNights, setTargetNights] = useState(5)
  const [customFactor, setCustomFactor] = useState('')

  async function refresh() {
    setExperiments(await api.listExperiments())
  }

  useEffect(() => {
    void refresh()
  }, [])

  async function toggleFactor(name: string) {
    if (!session) return
    const next = { ...session.factors }
    if (next[name]) delete next[name]
    else next[name] = 'yes'
    await api.setFactors(session.id, next)
    onReloadSession(session.id)
    void refresh()
  }

  async function addCustomFactor(e: React.FormEvent) {
    e.preventDefault()
    if (!session || !customFactor.trim()) return
    const next = { ...session.factors, [customFactor.trim().toLowerCase().replace(/\s+/g, '_')]: 'yes' }
    await api.setFactors(session.id, next)
    setCustomFactor('')
    onReloadSession(session.id)
    void refresh()
  }

  async function createExp(e: React.FormEvent) {
    e.preventDefault()
    if (!newName.trim() || !newFactor.trim()) return
    await api.createExperiment({ name: newName, factor_name: newFactor, target_nights: targetNights })
    setNewName('')
    void refresh()
  }

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <h2 className="text-base font-semibold">Nightly Factor Tags</h2>
        {!session ? (
          <p className="mt-2 text-sm text-slate-400">Open a session first to log remedies or lifestyle tags.</p>
        ) : (
          <div className="mt-3 space-y-3">
            <p className="text-xs text-slate-400">Tagging session: <strong className="text-slate-200">{session.title}</strong></p>
            <div className="flex flex-wrap gap-2">
              {Array.from(new Set([...PRESET_FACTORS, ...Object.keys(session.factors)])).map((f) => {
                const active = Boolean(session.factors[f])
                return (
                  <button
                    key={f}
                    onClick={() => toggleFactor(f)}
                    className={`rounded-full border px-3 py-1 text-xs ${
                      active
                        ? 'border-emerald-500 bg-emerald-950/60 text-emerald-200'
                        : 'border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500'
                    }`}
                  >
                    {active ? '✓ ' : '+ '}{f}
                  </button>
                )
              })}
            </div>
            <form onSubmit={addCustomFactor} className="flex gap-2">
              <input
                value={customFactor}
                onChange={(e) => setCustomFactor(e.target.value)}
                placeholder="Add custom factor (e.g. saline_spray)"
                className="rounded-md border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm"
              />
              <button className="rounded-md bg-slate-800 px-3 py-1.5 text-xs hover:bg-slate-700">Add Tag</button>
            </form>
          </div>
        )}
      </div>

      <form onSubmit={createExp} className="grid gap-3 rounded-xl border border-slate-800 bg-slate-900 p-5 md:grid-cols-4">
        <div className="md:col-span-4 text-base font-semibold">Create N-Night A/B Experiment</div>
        <input
          placeholder="Experiment name (e.g. Nasal strip trial)"
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          className="rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm md:col-span-2"
        />
        <input
          placeholder="factor_name"
          value={newFactor}
          onChange={(e) => setNewFactor(e.target.value)}
          className="rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm"
        />
        <div className="flex gap-2">
          <input
            type="number"
            min={2}
            max={30}
            value={targetNights}
            onChange={(e) => setTargetNights(Number(e.target.value))}
            className="w-20 rounded-md border border-slate-700 bg-slate-950 px-2 py-2 text-sm"
          />
          <button className="flex-1 rounded-md bg-sky-600 px-3 py-2 text-sm font-medium text-white hover:bg-sky-500">
            Create
          </button>
        </div>
      </form>

      <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
        <h3 className="mb-3 text-sm font-semibold">Experiments (Auto Trial vs. Baseline)</h3>
        {experiments.length === 0 ? (
          <p className="text-sm text-slate-400">No experiments yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Experiment</th>
                  <th className="py-2 pr-4">Factor</th>
                  <th className="py-2 pr-4">Trial Avg (n)</th>
                  <th className="py-2 pr-4">Baseline Avg (n)</th>
                  <th className="py-2">% Delta</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {experiments.map((ex) => (
                  <tr key={ex.id}>
                    <td className="py-2 pr-4 font-medium">{ex.name}</td>
                    <td className="py-2 pr-4 font-mono text-xs text-slate-300">{ex.factor_name}</td>
                    <td className="py-2 pr-4">
                      {ex.trial_avg_score ?? '—'} <span className="text-xs text-slate-400">(n={ex.trial_n}/{ex.target_nights})</span>
                    </td>
                    <td className="py-2 pr-4">
                      {ex.baseline_avg_score ?? '—'} <span className="text-xs text-slate-400">(n={ex.baseline_n})</span>
                    </td>
                    <td className="py-2 font-semibold">
                      {ex.delta_pct === null ? (
                        <span className="text-slate-500">Need data</span>
                      ) : (
                        <span className={ex.delta_pct < 0 ? 'text-emerald-400' : 'text-amber-400'}>
                          {ex.delta_pct > 0 ? '+' : ''}{ex.delta_pct}%
                        </span>
                      )}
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
