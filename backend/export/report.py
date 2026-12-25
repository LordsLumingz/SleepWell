"""Self-contained printable HTML/SVG Doctor Report + clip/CSV/JSON ZIP bundle.

Zero heavy PDF dependencies: physicians or users can open the HTML file in any
browser and use Print -> Save as PDF.
"""

from __future__ import annotations

import csv
import html
import io
import json
import pathlib
import tempfile
import zipfile
from datetime import datetime, timezone
from typing import Any

from backend.core.types import PAUSE_GASP_DISCLAIMER
from backend.storage.opus_store import extract_clip_wav


def _fmt_ms(ms: int) -> str:
    sec = max(0, int(ms // 1000))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _svg_bar_chart(epochs: list[dict[str, Any]], width: int = 760, height: int = 160) -> str:
    if not epochs:
        return "<p><em>No timeline epochs recorded.</em></p>"
    pad_l, pad_r, pad_t, pad_b = 36, 12, 12, 24
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    n = len(epochs)
    bar_w = max(2.0, pw / max(1, n))

    color_map = {
        "Quiet": "#cbd5e1",
        "Light": "#60a5fa",
        "Loud": "#f59e0b",
        "Heavy": "#dc2626",
    }
    bars = []
    for idx, ep in enumerate(epochs):
        ratio = max(0.0, min(1.0, float(ep.get("snore_ratio", 0.0))))
        bh = max(2.0, ratio * ph) if ratio > 0 else 1.5
        x = pad_l + idx * (pw / max(1, n))
        y = pad_t + (ph - bh)
        fill = color_map.get(ep.get("severity_bucket", "Quiet"), "#94a3b8")
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.5, bar_w - 0.5):.1f}" '
            f'height="{bh:.1f}" fill="{fill}" rx="1"/>'
        )
        if int(ep.get("pause_gasp_count", 0)) > 0:
            bars.append(
                f'<circle cx="{x + bar_w / 2:.1f}" cy="{pad_t + 6:.1f}" r="3.5" fill="#7c2d12"/>'
            )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Nightly snore timeline">'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f8fafc" rx="6"/>'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" y2="{pad_t + ph}" stroke="#64748b" stroke-width="1"/>'
        f'<text x="4" y="{pad_t + 10}" font-size="10" fill="#475569">100%</text>'
        f'<text x="12" y="{pad_t + ph}" font-size="10" fill="#475569">0%</text>'
        f'<text x="{pad_l}" y="{height - 6}" font-size="10" fill="#475569">Start</text>'
        f'<text x="{width - 36}" y="{height - 6}" font-size="10" fill="#475569">End</text>'
        + "".join(bars)
        + "</svg>"
    )


def render_doctor_report_html(
    session: dict[str, Any],
    screenings: list[dict[str, Any]],
) -> str:
    """Render a self-contained printable HTML/SVG physician prep summary."""
    title = html.escape(str(session.get("title", "Sleep Session")))
    started = html.escape(str(session.get("started_at", "")))
    epochs = session.get("epochs", [])
    events = session.get("events", [])
    pause_events = [e for e in events if e.get("event_type") == "pause_gasp"]
    factors = session.get("factors", {})
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    latest_sb = next((s for s in screenings if s["kind"] == "stop_bang"), None)
    latest_ess = next((s for s in screenings if s["kind"] == "ess"), None)

    factors_html = (
        ", ".join(f"{html.escape(k)}: {html.escape(str(v))}" for k, v in factors.items())
        if factors
        else "None logged"
    )

    pause_rows = "".join(
        f"<tr><td>{_fmt_ms(int(ev['start_ms']))}</td>"
        f"<td>{_fmt_ms(int(ev['end_ms']))}</td>"
        f"<td>{ev.get('meta', {}).get('silence_ms', 0) / 1000:.1f} s</td>"
        f"<td>{float(ev['snr_db']):.1f} dB</td>"
        f"<td>{html.escape(PAUSE_GASP_DISCLAIMER)}</td></tr>"
        for ev in pause_events
    )

    screenings_html = ""
    if latest_sb:
        screenings_html += (
            f"<div><strong>STOP-Bang:</strong> {latest_sb['total_score']}/8 "
            f"({html.escape(latest_sb['risk_band'])}) — {html.escape(latest_sb['created_at'][:10])}</div>"
        )
    if latest_ess:
        screenings_html += (
            f"<div><strong>Epworth (ESS):</strong> {latest_ess['total_score']}/24 "
            f"({html.escape(latest_ess['risk_band'])}) — {html.escape(latest_ess['created_at'][:10])}</div>"
        )
    if not screenings_html:
        screenings_html = "<div>No STOP-Bang or ESS screening logged yet.</div>"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Doctor Summary — {title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; max-width: 820px; margin: 24px auto; padding: 0 16px; line-height: 1.45; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  h2 {{ font-size: 16px; margin: 22px 0 8px; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }}
  .sub {{ color: #475569; font-size: 13px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .card {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px; background: #f8fafc; }}
  .label {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em; }}
  .value {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
  .badge {{ background: #fef3c7; border: 1px solid #f59e0b; color: #78350f; padding: 8px 10px; border-radius: 6px; font-size: 13px; margin: 12px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
  th {{ background: #f1f5f9; }}
  .footer {{ margin-top: 28px; font-size: 11px; color: #64748b; border-top: 1px solid #e2e8f0; padding-top: 8px; }}
  @media print {{ body {{ margin: 0; }} .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <h1>Snore Tracker — Physician Prep Summary</h1>
  <div class="sub">Session: <strong>{title}</strong> | Recorded: {started} | Duration: {_fmt_ms(int(session.get("duration_ms", 0)))} | Generated: {generated}</div>

  <div class="badge">
    <strong>Important:</strong> {html.escape(PAUSE_GASP_DISCLAIMER)} This report is produced by an open-source, offline consumer acoustic tool and is <em>not</em> a medical diagnosis.
  </div>

  <h2>Acoustic Overview</h2>
  <div class="grid">
    <div class="card"><div class="label">Snore Score</div><div class="value">{session.get("snore_score", 0)} ({html.escape(str(session.get("severity_bucket", "Quiet")))})</div></div>
    <div class="card"><div class="label">Snore % of Night</div><div class="value">{session.get("snore_pct", 0)}%</div></div>
    <div class="card"><div class="label">Snore Index</div><div class="value">{session.get("snore_index_per_hr", 0)} /hr</div></div>
    <div class="card"><div class="label">Median / Peak SNR</div><div class="value">{session.get("median_snr_db", 0)} / {session.get("peak_snr_db", 0)} dB</div></div>
  </div>
  <p style="font-size:13px;color:#334155;">Ambient noise floor: <strong>{session.get("noise_floor_dbfs", -60)} dBFS</strong> &middot; Confirmed/active snore events: <strong>{session.get("snore_event_count", 0)}</strong> &middot; Pause+Gasp heuristic flags: <strong>{len(pause_events)}</strong></p>

  <h2>Nightly Snore Ratio Timeline (30-sec buckets)</h2>
  {_svg_bar_chart(epochs)}
  <p style="font-size:11px;color:#64748b;">Gray: Quiet &middot; Blue: Light &middot; Amber: Loud &middot; Red: Heavy &middot; Brown dot: Pause+Gasp acoustic flag</p>

  <h2>Nightly Factors / Remedies</h2>
  <p style="font-size:13px;">{factors_html}</p>

  <h2>Screening Questionnaires</h2>
  <div style="font-size:13px;line-height:1.7;">{screenings_html}</div>

  <h2>Flagged Pause+Gasp Events</h2>
  <p style="font-size:12px;color:#475569;margin-top:0;"><em>Acoustic screening misses most hypopneas (partial airflow drops).</em></p>
  {f"<table><thead><tr><th>Start</th><th>End</th><th>Silence</th><th>Recovery SNR</th><th>Note</th></tr></thead><tbody>{pause_rows}</tbody></table>" if pause_events else "<p style='font-size:13px;'>No Pause+Gasp heuristic events flagged in this session.</p>"}

  <div class="footer">
    Generated locally by Snore MVP v0.1.1 (AGPLv3, offline, zero cloud telemetry). Open composite score formula combines duration (Snore %), intensity (median SNR dB), and density (events/hr).
  </div>
</body>
</html>
"""


def build_doctor_zip_bytes(
    session: dict[str, Any],
    screenings: list[dict[str, Any]],
    max_clips: int = 12,
) -> bytes:
    """Build ZIP containing HTML report, events CSV, session JSON, and flagged WAV clips."""
    buf = io.BytesIO()
    opus_path = pathlib.Path(str(session.get("opus_path", "")))
    events = session.get("events", [])
    report_html = render_doctor_report_html(session, screenings)

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("doctor_report.html", report_html.encode("utf-8"))
        zf.writestr(
            "session_summary.json",
            json.dumps(
                {"session": session, "screenings": screenings},
                indent=2,
            ).encode("utf-8"),
        )

        # Events CSV
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(
            ["id", "event_type", "start_ms", "end_ms", "snr_db", "peak_snr_db", "model_conf", "top_label", "disclaimer"]
        )
        for ev in events:
            disc = PAUSE_GASP_DISCLAIMER if ev.get("event_type") == "pause_gasp" else ""
            writer.writerow(
                [
                    ev["id"],
                    ev["event_type"],
                    ev["start_ms"],
                    ev["end_ms"],
                    ev["snr_db"],
                    ev["peak_snr_db"],
                    ev["model_conf"],
                    ev["top_label"],
                    disc,
                ]
            )
        zf.writestr("events.csv", csv_buf.getvalue().encode("utf-8"))

        # Export up to max_clips flagged clips (pause_gasp first, then loudest snores)
        if opus_path.exists():
            prioritized = sorted(
                events,
                key=lambda e: (0 if e["event_type"] == "pause_gasp" else 1, -float(e["peak_snr_db"])),
            )[:max_clips]
            with tempfile.TemporaryDirectory() as td:
                for idx, ev in enumerate(prioritized, start=1):
                    fname = f"clips/{idx:02d}_{ev['event_type']}_{ev['start_ms']}ms.wav"
                    out_wav = pathlib.Path(td) / f"clip_{idx}.wav"
                    try:
                        extract_clip_wav(opus_path, out_wav, int(ev["start_ms"]), int(ev["end_ms"]))
                        zf.write(out_wav, arcname=fname)
                    except RuntimeError:
                        # Skip individual clip if ffmpeg fails on truncated audio
                        continue

    return buf.getvalue()
