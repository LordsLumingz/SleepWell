"""Open, transparent hybrid scoring for snore sessions.

Combines clinical-style acoustic metrics:
  - Snore % of night
  - Snore Index (events / hr)
  - Median & Peak SNR (dB above ambient noise floor)
With an open 0-100+ composite Snore Score bucketed into:
  Quiet / Light / Loud / Heavy
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from backend.core.types import PauseGaspEvent, SessionSummary, SnoreEvent


def bucket_score(score: float) -> str:
    if score < 15.0:
        return "Quiet"
    if score < 40.0:
        return "Light"
    if score < 70.0:
        return "Loud"
    return "Heavy"


def bucket_epoch(snore_ratio: float, peak_snr_db: float) -> str:
    if snore_ratio <= 0.0:
        return "Quiet"
    if snore_ratio < 0.15 and peak_snr_db < 15.0:
        return "Light"
    if snore_ratio < 0.35 and peak_snr_db < 25.0:
        return "Loud"
    return "Heavy"


def compute_snore_score(
    snore_pct: float, median_snr_db: float, snore_index_per_hr: float
) -> float:
    """Transparent composite formula (0-100+, uncapped for severe nights).

    - Duration component: up to ~60 pts as snore % approaches 50%+
    - Intensity component: up to ~30 pts scaled from median SNR (0-30 dB)
    - Density component: up to ~20 pts scaled from log1p(events/hr)
    """
    if snore_pct <= 0.0 and snore_index_per_hr <= 0.0:
        return 0.0
    duration_pts = min(65.0, snore_pct * 1.3)
    intensity_pts = min(30.0, max(0.0, median_snr_db) * 1.1)
    density_pts = min(20.0, math.log1p(max(0.0, snore_index_per_hr)) * 3.5)
    raw = duration_pts + intensity_pts + density_pts
    return round(raw, 1)


def summarize_session(
    duration_ms: int,
    noise_floor_dbfs: float,
    snore_events: Sequence[SnoreEvent],
    pause_gasp_events: Sequence[PauseGaspEvent] = (),
) -> SessionSummary:
    """Compute hybrid SessionSummary from detected events."""
    safe_duration_ms = max(1, int(duration_ms))
    duration_hr = safe_duration_ms / 3_600_000.0

    # Merge overlapping snore intervals before computing snore time
    intervals = sorted((e.start_ms, e.end_ms) for e in snore_events if e.end_ms > e.start_ms)
    merged_ms = 0
    cur_s, cur_e = -1, -1
    for s, e in intervals:
        if s > cur_e:
            if cur_e > cur_s:
                merged_ms += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e > cur_s:
        merged_ms += cur_e - cur_s

    snore_pct = min(100.0, (merged_ms / safe_duration_ms) * 100.0)
    snore_count = len(snore_events)
    snore_index = snore_count / duration_hr if duration_hr > 0 else 0.0

    if snore_events:
        snrs = np.array([e.snr_db for e in snore_events], dtype=np.float64)
        peak_snrs = np.array([e.peak_snr_db for e in snore_events], dtype=np.float64)
        median_snr = float(np.median(snrs))
        peak_snr = float(np.max(peak_snrs))
    else:
        median_snr = 0.0
        peak_snr = 0.0

    score = compute_snore_score(snore_pct, median_snr, snore_index)

    return SessionSummary(
        duration_ms=int(duration_ms),
        noise_floor_dbfs=round(float(noise_floor_dbfs), 2),
        snore_time_ms=int(merged_ms),
        snore_pct=round(snore_pct, 2),
        snore_event_count=snore_count,
        snore_index_per_hr=round(snore_index, 1),
        median_snr_db=round(median_snr, 2),
        peak_snr_db=round(peak_snr, 2),
        pause_gasp_count=len(pause_gasp_events),
        snore_score=score,
        severity_bucket=bucket_score(score),
    )
