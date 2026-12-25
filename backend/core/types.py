"""Flat JSON-serializable dataclasses for the streaming core.

These contracts map 1:1 to future Kotlin/Swift EventChannel payloads and
Flutter drift SQLite tables.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


SAMPLE_RATE = 16_000
FRAME_MS = 100
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 1,600 samples per 100 ms frame
EPOCH_MS = 30_000  # 30-second timeline bucket (AASM standard)
YAMNET_WINDOW_SAMPLES = 15_600  # 0.975 s (also compatible with 0.96 s / 15,360 padded)

PAUSE_GASP_DISCLAIMER = "Non-diagnostic acoustic event — for clinician review."


@dataclass(slots=True)
class PipelineConfig:
    sample_rate: int = SAMPLE_RATE
    frame_ms: int = FRAME_MS
    calibration_s: float = 12.0
    noise_floor_window_frames: int = 1200  # 2 minutes at 100 ms/frame
    noise_floor_percentile: float = 10.0
    noise_floor_ema_alpha: float = 0.2
    bandpass_low_hz: float = 80.0
    bandpass_high_hz: float = 1500.0
    gate_snr_db: float = 6.0
    gate_min_duration_ms: int = 200
    gate_max_duration_ms: int = 3500
    gate_max_gap_ms: int = 200
    yamnet_window_s: float = 0.975
    yamnet_snore_threshold: float = 0.25
    pause_min_silence_ms: int = 10_000
    pause_max_silence_ms: int = 90_000
    pause_recovery_snr_db: float = 10.0
    pause_prior_snores_min: int = 2
    pause_prior_lookback_ms: int = 30_000

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000


@dataclass(slots=True)
class GateSegment:
    """Internal/diagnostic output from Stage 1 DSP gate."""

    start_ms: int
    end_ms: int
    peak_snr_db: float
    avg_snr_db: float
    peak_dbfs: float
    avg_band_dbfs: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ClassificationScores:
    snoring: float
    cough: float
    speech: float
    top_label: str
    top_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Epoch:
    """30-second timeline bucket."""

    epoch_index: int
    start_ms: int
    end_ms: int
    avg_snr_db: float
    peak_snr_db: float
    snore_ratio: float
    severity_bucket: str
    snore_count: int = 0
    pause_gasp_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SnoreEvent:
    """Detected snore acoustic event."""

    start_ms: int
    end_ms: int
    model_conf: float
    snr_db: float
    peak_snr_db: float
    event_type: str = "snore"
    top_label: str = "Snoring"
    cough_score: float = 0.0
    speech_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PauseGaspEvent:
    """Non-diagnostic >=10s silence + recovery burst heuristic event."""

    start_ms: int
    end_ms: int
    silence_ms: int
    recovery_snr_db: float
    prior_snore_count: int
    event_type: str = "pause_gasp"
    badge: str = PAUSE_GASP_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SessionSummary:
    """Hybrid clinical + composite scoring summary for a session."""

    duration_ms: int
    noise_floor_dbfs: float
    snore_time_ms: int
    snore_pct: float
    snore_event_count: int
    snore_index_per_hr: float
    median_snr_db: float
    peak_snr_db: float
    pause_gasp_count: int
    snore_score: float
    severity_bucket: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
