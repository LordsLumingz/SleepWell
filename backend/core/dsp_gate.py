"""Stage 1 DSP Gate: causal 80-1500 Hz bandpass + adaptive SNR + duration gate.

Pure numpy/scipy (no librosa) using stateful second-order sections (`sosfilt`)
so the exact biquad cascade can be ported 1:1 to Kotlin/Swift.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

from backend.core.noise_floor import AdaptiveNoiseFloor, rms_dbfs
from backend.core.types import GateSegment


class DspGate:
    """Causal frame-by-frame acoustic energy gate targeting snoring band."""

    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_ms: int = 100,
        low_hz: float = 80.0,
        high_hz: float = 1500.0,
        snr_threshold_db: float = 6.0,
        min_duration_ms: int = 200,
        max_duration_ms: int = 3500,
        max_gap_ms: int = 200,
        calibration_s: float = 12.0,
        noise_floor_window_frames: int = 1200,
        noise_floor_percentile: float = 10.0,
        noise_floor_ema_alpha: float = 0.2,
        debug_trace: list[dict[str, Any]] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.snr_threshold_db = snr_threshold_db
        self.min_duration_ms = min_duration_ms
        self.max_duration_ms = max_duration_ms
        self.max_gap_ms = max_gap_ms
        self._debug_trace = debug_trace

        nyq = sample_rate / 2.0
        self._sos = butter(
            N=4,
            Wn=[low_hz / nyq, high_hz / nyq],
            btype="bandpass",
            output="sos",
        )
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

        cal_frames = max(1, int(round(calibration_s * 1000.0 / frame_ms)))
        self.noise_floor = AdaptiveNoiseFloor(
            calibration_frames=cal_frames,
            window_frames=noise_floor_window_frames,
            percentile=noise_floor_percentile,
            ema_alpha=noise_floor_ema_alpha,
        )

        # Active segment state machine (strictly causal)
        self._in_segment = False
        self._seg_start_ms = 0
        self._seg_last_active_ms = 0
        self._seg_gap_ms = 0
        self._seg_snrs: list[float] = []
        self._seg_band_dbfs: list[float] = []
        self._seg_peak_dbfs = -100.0

    def process_frame(
        self, frame: np.ndarray, start_ms: int
    ) -> tuple[float, float, float, GateSegment | None]:
        """Process one PCM frame.

        Returns:
            (band_dbfs, floor_dbfs, snr_db, completed_segment_or_none)
        """
        pcm = np.asarray(frame, dtype=np.float64)
        filtered, self._zi = sosfilt(self._sos, pcm, zi=self._zi)
        band_dbfs = rms_dbfs(filtered)
        floor_dbfs = self.noise_floor.update(band_dbfs)
        snr_db = max(0.0, band_dbfs - floor_dbfs)
        end_ms = start_ms + self.frame_ms
        is_active = snr_db >= self.snr_threshold_db

        completed: GateSegment | None = None
        if is_active:
            if not self._in_segment:
                self._in_segment = True
                self._seg_start_ms = start_ms
                self._seg_snrs = [snr_db]
                self._seg_band_dbfs = [band_dbfs]
                self._seg_peak_dbfs = band_dbfs
            else:
                self._seg_snrs.append(snr_db)
                self._seg_band_dbfs.append(band_dbfs)
                if band_dbfs > self._seg_peak_dbfs:
                    self._seg_peak_dbfs = band_dbfs
            self._seg_last_active_ms = end_ms
            self._seg_gap_ms = 0
        elif self._in_segment:
            self._seg_gap_ms += self.frame_ms
            if self._seg_gap_ms > self.max_gap_ms:
                completed = self._close_segment()

        return band_dbfs, floor_dbfs, snr_db, completed

    def flush(self) -> GateSegment | None:
        """Emit any trailing open segment at end of stream."""
        if self._in_segment:
            return self._close_segment()
        return None

    def _close_segment(self) -> GateSegment | None:
        start_ms = self._seg_start_ms
        end_ms = self._seg_last_active_ms
        snrs = self._seg_snrs
        bands = self._seg_band_dbfs
        peak_dbfs = self._seg_peak_dbfs

        self._in_segment = False
        self._seg_snrs = []
        self._seg_band_dbfs = []
        self._seg_gap_ms = 0
        self._seg_peak_dbfs = -100.0

        duration_ms = end_ms - start_ms
        if not snrs:
            return None
        if duration_ms < self.min_duration_ms:
            if self._debug_trace is not None:
                self._debug_trace.append(
                    {
                        "kind": "rejected",
                        "reason": "too_short",
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "duration_ms": duration_ms,
                        "peak_snr_db": round(float(max(snrs)), 2),
                    }
                )
            return None
        if duration_ms > self.max_duration_ms:
            if self._debug_trace is not None:
                self._debug_trace.append(
                    {
                        "kind": "rejected",
                        "reason": "too_long",
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "duration_ms": duration_ms,
                        "peak_snr_db": round(float(max(snrs)), 2),
                    }
                )
            return None

        return GateSegment(
            start_ms=start_ms,
            end_ms=end_ms,
            peak_snr_db=float(max(snrs)),
            avg_snr_db=float(sum(snrs) / len(snrs)),
            peak_dbfs=float(peak_dbfs),
            avg_band_dbfs=float(sum(bands) / len(bands)),
        )
