"""Unified causal streaming pipeline for both batch import and live capture."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from backend.core.classifier import AudioClassifier
from backend.core.dsp_gate import DspGate
from backend.core.pause_gasp import PauseGaspDetector
from backend.core.scoring import bucket_epoch, summarize_session
from backend.core.types import (
    EPOCH_MS,
    Epoch,
    GateSegment,
    PauseGaspEvent,
    PipelineConfig,
    SessionSummary,
    SnoreEvent,
)


@dataclass(slots=True)
class PipelineResult:
    summary: SessionSummary
    epochs: list[Epoch] = field(default_factory=list)
    snore_events: list[SnoreEvent] = field(default_factory=list)
    pause_gasp_events: list[PauseGaspEvent] = field(default_factory=list)
    gate_segments: list[GateSegment] = field(default_factory=list)


class StreamingPipeline:
    """Frame-by-frame causal snore detection pipeline.

    Maintains a ring buffer of recent raw float32 PCM (no future lookahead)
    so Stage 2 YAMNet runs strictly on the audio corresponding to each gated
    segment once the segment closes.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        classifier: AudioClassifier | None = None,
        debug_trace: list[dict[str, Any]] | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.classifier = classifier
        self._debug_trace = debug_trace
        self._trace_stride = max(1, int(round(1000.0 / self.config.frame_ms)))
        self._frame_count = 0
        self.gate = DspGate(
            sample_rate=self.config.sample_rate,
            frame_ms=self.config.frame_ms,
            low_hz=self.config.bandpass_low_hz,
            high_hz=self.config.bandpass_high_hz,
            snr_threshold_db=self.config.gate_snr_db,
            min_duration_ms=self.config.gate_min_duration_ms,
            max_duration_ms=self.config.gate_max_duration_ms,
            max_gap_ms=self.config.gate_max_gap_ms,
            calibration_s=self.config.calibration_s,
            noise_floor_window_frames=self.config.noise_floor_window_frames,
            noise_floor_percentile=self.config.noise_floor_percentile,
            noise_floor_ema_alpha=self.config.noise_floor_ema_alpha,
            debug_trace=self._debug_trace,
        )
        self.pause_detector = PauseGaspDetector(
            min_silence_ms=self.config.pause_min_silence_ms,
            max_silence_ms=self.config.pause_max_silence_ms,
            recovery_snr_db=self.config.pause_recovery_snr_db,
            prior_snores_min=self.config.pause_prior_snores_min,
            prior_lookback_ms=self.config.pause_prior_lookback_ms,
            debug_trace=self._debug_trace,
        )

        # Keep last 20 s of raw frames for gated YAMNet inference
        max_ring_frames = max(20, int(20_000 / self.config.frame_ms))
        self._pcm_ring: deque[tuple[int, np.ndarray]] = deque(maxlen=max_ring_frames)

        self._cursor_ms = 0
        self._snore_events: list[SnoreEvent] = []
        self._pause_gasp_events: list[PauseGaspEvent] = []
        self._gate_segments: list[GateSegment] = []

        # Per-epoch accumulators
        self._epoch_snrs: dict[int, list[float]] = {}
        self._epoch_peak_snr: dict[int, float] = {}
        self._epoch_snore_ms: dict[int, int] = {}
        self._epoch_snore_count: dict[int, int] = {}
        self._epoch_pause_count: dict[int, int] = {}

    @property
    def noise_floor_dbfs(self) -> float:
        return self.gate.noise_floor.floor_dbfs

    @property
    def calibrated(self) -> bool:
        return self.gate.noise_floor.calibrated

    def _slice_ring(self, start_ms: int, end_ms: int) -> np.ndarray:
        chunks = [
            pcm
            for f_start, pcm in self._pcm_ring
            if (f_start + self.config.frame_ms) > start_ms and f_start < end_ms
        ]
        if not chunks:
            return np.zeros(int(self.config.yamnet_window_s * self.config.sample_rate), dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def _handle_segment(self, seg: GateSegment) -> SnoreEvent | None:
        self._gate_segments.append(seg)
        if self.classifier is None:
            # Gate-only mode (useful for fast DSP diagnostics/tests)
            event = SnoreEvent(
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                model_conf=1.0,
                snr_db=round(seg.avg_snr_db, 2),
                peak_snr_db=round(seg.peak_snr_db, 2),
                event_type="snore",
                top_label="dsp_gate",
            )
            self._snore_events.append(event)
            self.pause_detector.register_snore(event)
            self._record_snore_in_epochs(event)
            return event

        audio = self._slice_ring(seg.start_ms, seg.end_ms)
        seg_dur_ms = seg.end_ms - seg.start_ms

        # Sub-window long segments so speech/silence adjacent to snoring doesn't fuse
        if seg_dur_ms > 1500 and hasattr(self.classifier, "classify_patches"):
            patches = self.classifier.classify_patches(audio)  # type: ignore[attr-defined]
            thr = self.config.yamnet_snore_threshold
            active_runs: list[list[tuple[int, int, Any]]] = []
            for p_start, p_end, sc in patches:
                if sc.snoring >= thr:
                    if active_runs and p_start <= active_runs[-1][-1][1]:
                        active_runs[-1].append((p_start, p_end, sc))
                    else:
                        active_runs.append([(p_start, p_end, sc)])
            if not active_runs:
                if self._debug_trace is not None:
                    best_sc = max((r[2] for r in patches), key=lambda s: s.snoring) if patches else None
                    self._debug_trace.append(
                        {
                            "kind": "rejected",
                            "reason": "yamnet_rejected",
                            "start_ms": seg.start_ms,
                            "end_ms": seg.end_ms,
                            "duration_ms": seg_dur_ms,
                            "peak_snr_db": round(float(seg.peak_snr_db), 2),
                            "top_label": best_sc.top_label if best_sc else "unknown",
                            "snoring_score": round(float(best_sc.snoring), 4) if best_sc else 0.0,
                        }
                    )
                return None

            last_event: SnoreEvent | None = None
            for run in active_runs:
                ev_start = seg.start_ms + run[0][0]
                ev_end = min(seg.end_ms, seg.start_ms + run[-1][1])
                if ev_end <= ev_start:
                    continue
                best_sc = max((r[2] for r in run), key=lambda s: s.snoring)
                max_cough = max(r[2].cough for r in run)
                max_speech = max(r[2].speech for r in run)
                event = SnoreEvent(
                    start_ms=ev_start,
                    end_ms=ev_end,
                    model_conf=round(best_sc.snoring, 4),
                    snr_db=round(seg.avg_snr_db, 2),
                    peak_snr_db=round(seg.peak_snr_db, 2),
                    event_type="snore",
                    top_label=best_sc.top_label,
                    cough_score=round(max_cough, 4),
                    speech_score=round(max_speech, 4),
                )
                self._snore_events.append(event)
                self.pause_detector.register_snore(event)
                self._record_snore_in_epochs(event)
                last_event = event
            return last_event

        scores = self.classifier.classify(audio)
        if scores.snoring < self.config.yamnet_snore_threshold:
            if self._debug_trace is not None:
                self._debug_trace.append(
                    {
                        "kind": "rejected",
                        "reason": "yamnet_rejected",
                        "start_ms": seg.start_ms,
                        "end_ms": seg.end_ms,
                        "duration_ms": seg_dur_ms,
                        "peak_snr_db": round(float(seg.peak_snr_db), 2),
                        "top_label": scores.top_label,
                        "snoring_score": round(float(scores.snoring), 4),
                    }
                )
            return None
        event = SnoreEvent(
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            model_conf=round(scores.snoring, 4),
            snr_db=round(seg.avg_snr_db, 2),
            peak_snr_db=round(seg.peak_snr_db, 2),
            event_type="snore",
            top_label=scores.top_label,
            cough_score=round(scores.cough, 4),
            speech_score=round(scores.speech, 4),
        )

        self._snore_events.append(event)
        self.pause_detector.register_snore(event)
        self._record_snore_in_epochs(event)
        return event

    def _record_snore_in_epochs(self, event: SnoreEvent) -> None:
        s_ep = event.start_ms // EPOCH_MS
        e_ep = max(s_ep, (event.end_ms - 1) // EPOCH_MS)
        for ep in range(s_ep, e_ep + 1):
            ep_start = ep * EPOCH_MS
            ep_end = ep_start + EPOCH_MS
            overlap = max(0, min(event.end_ms, ep_end) - max(event.start_ms, ep_start))
            self._epoch_snore_ms[ep] = self._epoch_snore_ms.get(ep, 0) + overlap
        self._epoch_snore_count[s_ep] = self._epoch_snore_count.get(s_ep, 0) + 1

    def push_frame(
        self, frame: np.ndarray
    ) -> tuple[float, float, SnoreEvent | None, PauseGaspEvent | None]:
        """Push one 16 kHz mono float32 PCM frame through the causal pipeline."""
        start_ms = self._cursor_ms
        frame_f32 = np.asarray(frame, dtype=np.float32).reshape(-1)
        frame_dur_ms = int(round(frame_f32.size * 1000.0 / self.config.sample_rate))
        end_ms = start_ms + max(1, frame_dur_ms)
        self._cursor_ms = end_ms

        self._pcm_ring.append((start_ms, frame_f32))
        band_dbfs, floor_dbfs, snr_db, seg = self.gate.process_frame(frame_f32, start_ms)
        if self._debug_trace is not None and (self._frame_count % self._trace_stride == 0):
            self._debug_trace.append(
                {
                    "kind": "frame",
                    "t_ms": start_ms,
                    "band_dbfs": round(float(band_dbfs), 2),
                    "floor_dbfs": round(float(floor_dbfs), 2),
                    "snr_db": round(float(snr_db), 2),
                }
            )
        self._frame_count += 1

        ep = start_ms // EPOCH_MS
        self._epoch_snrs.setdefault(ep, []).append(snr_db)
        if snr_db > self._epoch_peak_snr.get(ep, 0.0):
            self._epoch_peak_snr[ep] = snr_db

        snore_event: SnoreEvent | None = None
        if seg is not None:
            snore_event = self._handle_segment(seg)

        pause_event = self.pause_detector.observe_frame(start_ms, end_ms, snr_db)
        if pause_event is not None:
            self._pause_gasp_events.append(pause_event)
            p_ep = pause_event.start_ms // EPOCH_MS
            self._epoch_pause_count[p_ep] = self._epoch_pause_count.get(p_ep, 0) + 1

        return floor_dbfs, snr_db, snore_event, pause_event

    def finalize(self) -> PipelineResult:
        """Flush trailing state and build flat epochs + hybrid summary."""
        self.gate.noise_floor.finalize_calibration()
        trailing = self.gate.flush()
        if trailing is not None:
            self._handle_segment(trailing)

        num_epochs = max(1, (self._cursor_ms + EPOCH_MS - 1) // EPOCH_MS) if self._cursor_ms > 0 else 0
        epochs: list[Epoch] = []
        for ep in range(num_epochs):
            ep_start = ep * EPOCH_MS
            ep_end = min(self._cursor_ms, ep_start + EPOCH_MS)
            ep_dur = max(1, ep_end - ep_start)
            snrs = self._epoch_snrs.get(ep, [])
            avg_snr = float(sum(snrs) / len(snrs)) if snrs else 0.0
            peak_snr = float(self._epoch_peak_snr.get(ep, 0.0))
            snore_ms = self._epoch_snore_ms.get(ep, 0)
            ratio = min(1.0, snore_ms / ep_dur)
            epochs.append(
                Epoch(
                    epoch_index=ep,
                    start_ms=ep_start,
                    end_ms=ep_end,
                    avg_snr_db=round(avg_snr, 2),
                    peak_snr_db=round(peak_snr, 2),
                    snore_ratio=round(ratio, 4),
                    severity_bucket=bucket_epoch(ratio, peak_snr),
                    snore_count=self._epoch_snore_count.get(ep, 0),
                    pause_gasp_count=self._epoch_pause_count.get(ep, 0),
                )
            )

        summary = summarize_session(
            duration_ms=self._cursor_ms,
            noise_floor_dbfs=self.gate.noise_floor.floor_dbfs,
            snore_events=self._snore_events,
            pause_gasp_events=self._pause_gasp_events,
        )
        return PipelineResult(
            summary=summary,
            epochs=epochs,
            snore_events=list(self._snore_events),
            pause_gasp_events=list(self._pause_gasp_events),
            gate_segments=list(self._gate_segments),
        )

    def run(self, frames: Iterable[np.ndarray]) -> PipelineResult:
        for frame in frames:
            self.push_frame(frame)
        return self.finalize()
