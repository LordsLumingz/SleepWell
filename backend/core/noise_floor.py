"""Causal adaptive ambient noise-floor tracker (dBFS).

Live mode calibrates for 10-15 s at bedtime; batch mode initializes from
the opening window. After calibration, both maintain a rolling 10th-percentile
ambient floor so steady AC/fan/purifier hum is subtracted via SNR (dB).
"""

from __future__ import annotations

from collections import deque
import math
import numpy as np


EPS = 1e-10
MIN_DBFS = -100.0
MIN_FLOOR_DBFS = -65.0  # Prevents OS/hardware noise-gated digital zero from inflating SNR


def rms_dbfs(frame: np.ndarray) -> float:
    """Compute RMS level in dBFS for a float32 PCM frame in [-1, 1]."""
    if frame.size == 0:
        return MIN_DBFS
    mean_sq = float(np.mean(np.square(frame, dtype=np.float64)))
    if mean_sq <= EPS * EPS:
        return MIN_DBFS
    db = 10.0 * math.log10(mean_sq)
    return max(MIN_DBFS, min(0.0, db))


class AdaptiveNoiseFloor:
    """Rolling percentile noise floor estimator (causal, frame-by-frame)."""

    def __init__(
        self,
        calibration_frames: int = 120,
        window_frames: int = 1200,
        percentile: float = 10.0,
        default_floor_dbfs: float = -60.0,
        min_floor_dbfs: float = MIN_FLOOR_DBFS,
        ema_alpha: float = 0.2,
    ) -> None:
        self.calibration_frames = max(1, int(calibration_frames))
        self.window_frames = max(self.calibration_frames, int(window_frames))
        self.percentile = float(percentile)
        self.min_floor_dbfs = float(min_floor_dbfs)
        self.ema_alpha = max(0.0, min(1.0, float(ema_alpha)))
        self._floor_dbfs = max(self.min_floor_dbfs, float(default_floor_dbfs))
        self._cal_samples: list[float] = []
        self._window: deque[float] = deque(maxlen=self.window_frames)
        self._frame_count = 0
        self._calibrated = False
        self._update_interval = 10  # recompute percentile every ~1 s

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def floor_dbfs(self) -> float:
        return self._floor_dbfs

    def update(self, level_dbfs: float) -> float:
        """Ingest one frame level (dBFS) and return the current noise floor."""
        val = max(MIN_DBFS, min(0.0, float(level_dbfs)))
        self._frame_count += 1
        self._window.append(val)

        if not self._calibrated:
            self._cal_samples.append(val)
            self._floor_dbfs = max(
                self.min_floor_dbfs,
                float(np.percentile(self._cal_samples, self.percentile)),
            )
            if len(self._cal_samples) >= self.calibration_frames:
                self._calibrated = True
            return self._floor_dbfs

        # After calibration, refresh rolling percentile periodically with EMA smoothing
        if self._frame_count % self._update_interval == 0:
            target_floor = max(
                self.min_floor_dbfs,
                float(np.percentile(self._window, self.percentile)),
            )
            self._floor_dbfs = (
                1.0 - self.ema_alpha
            ) * self._floor_dbfs + self.ema_alpha * target_floor
        return self._floor_dbfs

    def snr_db(self, level_dbfs: float) -> float:
        """Compute SNR (dB above current ambient noise floor)."""
        return max(0.0, float(level_dbfs) - self._floor_dbfs)

    def finalize_calibration(self) -> float:
        """Force-finalize calibration for short clips."""
        if not self._calibrated and self._cal_samples:
            self._floor_dbfs = max(
                self.min_floor_dbfs,
                float(np.percentile(self._cal_samples, self.percentile)),
            )
            self._calibrated = True
        return self._floor_dbfs
