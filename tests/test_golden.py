"""Golden-fixture parity tests for future Kotlin/Swift mobile port.

Locks:
  - adaptive ambient noise floor estimation (dBFS)
  - Stage 1 DSP gate segment detection
  - Pause+Gasp heuristic (>=10 s silence + recovery burst + mandatory badge)
  - Hybrid session scoring metrics & bucket classification
  - Stage 2 YAMNet TFLite contract (raw 16 kHz float32 PCM -> scores)
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from backend.core.audio_stream import iter_wav_frames
from backend.core.classifier import DEFAULT_MODEL_PATH, YamnetClassifier
from backend.core.pipeline import StreamingPipeline
from backend.core.scoring import bucket_score, compute_snore_score
from backend.core.types import (
    PAUSE_GASP_DISCLAIMER,
    ClassificationScores,
    PipelineConfig,
)
from tests.generate_fixtures import ensure_golden_fixture


class StubSnoreClassifier:
    """Deterministic test double for locked golden DSP+pause+scoring checks."""

    def classify(self, waveform: np.ndarray) -> ClassificationScores:
        rms = float(np.sqrt(np.mean(np.square(waveform)))) if waveform.size else 0.0
        conf = 0.85 if rms > 0.02 else 0.05
        return ClassificationScores(
            snoring=conf,
            cough=0.01,
            speech=0.01,
            top_label="Snoring" if conf > 0.5 else "Silence",
            top_score=conf,
        )


@pytest.fixture(scope="module")
def golden_wav() -> pathlib.Path:
    return ensure_golden_fixture()


def test_golden_dsp_gate_pause_and_scoring(golden_wav: pathlib.Path) -> None:
    cfg = PipelineConfig(
        calibration_s=12.0,
        gate_snr_db=8.0,
        gate_min_duration_ms=200,
        gate_max_gap_ms=200,
        yamnet_snore_threshold=0.25,
        pause_min_silence_ms=10_000,
        pause_recovery_snr_db=10.0,
        pause_prior_snores_min=2,
    )
    pipeline = StreamingPipeline(config=cfg, classifier=StubSnoreClassifier())
    result = pipeline.run(iter_wav_frames(golden_wav, frame_samples=cfg.frame_samples))

    # Ambient noise floor should be near synthetic room hum (-60 to -38 dBFS)
    assert -60.0 <= result.summary.noise_floor_dbfs <= -38.0

    # Expect the 3 rhythmic snore bursts + 1 recovery burst to trigger the DSP gate
    assert len(result.gate_segments) == 4

    # First 3 snore bursts start near 12.0 s, 14.5 s, 17.0 s
    starts = [e.start_ms for e in result.snore_events]
    assert abs(starts[0] - 12_000) <= 300
    assert abs(starts[1] - 14_500) <= 300
    assert abs(starts[2] - 17_000) <= 300

    # Exactly 1 non-diagnostic pause+gasp event after >=10 s silence
    assert len(result.pause_gasp_events) == 1
    pg = result.pause_gasp_events[0]
    assert pg.silence_ms >= 10_000
    assert pg.prior_snore_count >= 2
    assert pg.badge == PAUSE_GASP_DISCLAIMER

    # Hybrid scoring sanity (EPOCH_MS = 30_000 -> 35 s yields 2 epochs)
    assert result.summary.duration_ms == 35_000
    assert result.summary.snore_pct > 0.0
    assert result.summary.snore_score > 0.0
    assert result.summary.severity_bucket in {"Quiet", "Light", "Loud", "Heavy"}
    assert len(result.epochs) == 2
    assert result.epochs[0].start_ms == 0 and result.epochs[0].end_ms == 30_000
    assert result.epochs[1].start_ms == 30_000 and result.epochs[1].end_ms == 35_000


def test_dsp_gate_duration_caps_and_debug_trace() -> None:
    from backend.core.dsp_gate import DspGate
    from backend.core.types import FRAME_SAMPLES, SAMPLE_RATE

    trace: list[dict] = []
    gate = DspGate(
        sample_rate=SAMPLE_RATE,
        frame_ms=100,
        snr_threshold_db=6.0,
        min_duration_ms=200,
        max_duration_ms=3500,
        max_gap_ms=200,
        calibration_s=1.0,
        debug_trace=trace,
    )
    t = np.arange(FRAME_SAMPLES, dtype=np.float64) / SAMPLE_RATE
    quiet = (0.003 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    short_burst = (0.012 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    loud = (0.2 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)

    cursor = 0
    for _ in range(15):
        gate.process_frame(quiet, cursor)
        cursor += 100
    # 100 ms burst (+12 dB; ringdown decays below +6 dB in next frame) -> too_short
    gate.process_frame(short_burst, cursor)
    cursor += 100
    for _ in range(4):
        gate.process_frame(quiet, cursor)
        cursor += 100
    # 4000 ms burst -> too_long
    for _ in range(40):
        _, _, _, seg = gate.process_frame(loud, cursor)
        assert seg is None
        cursor += 100
    for _ in range(4):
        _, _, _, seg = gate.process_frame(quiet, cursor)
        assert seg is None
        cursor += 100

    reasons = [item["reason"] for item in trace if item.get("kind") == "rejected"]
    assert "too_short" in reasons
    assert "too_long" in reasons


def test_pause_gasp_upper_cap_and_ema_floor() -> None:
    from backend.core.noise_floor import AdaptiveNoiseFloor
    from backend.core.pause_gasp import PauseGaspDetector
    from backend.core.types import SnoreEvent

    # EMA smoothing moves partially toward target on each 1 s update
    nf = AdaptiveNoiseFloor(calibration_frames=10, window_frames=20, ema_alpha=0.2)
    for _ in range(10):
        nf.update(-50.0)
    assert nf.calibrated
    assert abs(nf.floor_dbfs - (-50.0)) < 1e-6
    for _ in range(20):
        nf.update(-30.0)
    assert -50.0 < nf.floor_dbfs < -30.0

    # Silence > 90 s is suppressed and traced
    trace: list[dict] = []
    det = PauseGaspDetector(min_silence_ms=10_000, max_silence_ms=90_000, debug_trace=trace)
    det.register_snore(SnoreEvent(1000, 1800, 0.9, 12.0, 14.0))
    det.register_snore(SnoreEvent(3000, 3800, 0.9, 12.0, 14.0))
    assert det.observe_frame(3800, 3900, 1.0) is None
    ev = det.observe_frame(95_000, 95_100, 15.0)
    assert ev is None
    assert any(r.get("reason") == "silence_too_long" for r in trace)


def test_scoring_buckets() -> None:
    assert compute_snore_score(0.0, 0.0, 0.0) == 0.0
    assert bucket_score(0.0) == "Quiet"
    assert bucket_score(25.0) == "Light"
    assert bucket_score(55.0) == "Loud"
    assert bucket_score(85.0) == "Heavy"


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="YAMNet model not downloaded")
def test_yamnet_real_model_contract() -> None:
    clf = YamnetClassifier()
    silence = np.zeros(15_600, dtype=np.float32)
    scores = clf.classify(silence)
    assert scores.snoring < 0.05
    assert scores.top_label == "Silence"
    assert 0.0 <= scores.top_score <= 1.0
