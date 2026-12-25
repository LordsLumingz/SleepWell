"""Generate deterministic 16 kHz mono 16-bit PCM golden WAV fixtures.

Scene layout (total 35 s at 16 kHz):
  - 0.0–12.0 s: steady low-level ambient hum (60 Hz + gentle filtered noise, ~-45 dBFS)
  - 12.0–13.0 s: snore-like burst #1 (120–300 Hz modulated harmonics, loud)
  - 14.5–15.5 s: snore-like burst #2
  - 17.0–18.0 s: snore-like burst #3
  - 18.0–30.0 s: 12 s quiet ambient floor (simulates breathing pause)
  - 30.0–30.8 s: sharp recovery burst / gasp
  - 30.8–35.0 s: steady ambient floor
"""

from __future__ import annotations

import pathlib
import wave

import numpy as np

from backend.core.types import SAMPLE_RATE

FIXTURES_DIR = pathlib.Path(__file__).resolve().parent / "fixtures"


def synthesize_golden_scene(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    duration_s = 35.0
    n = int(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Steady bedroom AC/fan hum (~-45 dBFS in 80-1500 Hz band)
    ambient = 0.002 * np.sin(2.0 * np.pi * 60.0 * t) + rng.normal(0.0, 0.004, size=n)

    signal = ambient.copy()

    def add_burst(start_s: float, dur_s: float, amp: float, f0: float = 135.0) -> None:
        i0 = int(start_s * SAMPLE_RATE)
        i1 = int((start_s + dur_s) * SAMPLE_RATE)
        bt = np.arange(i1 - i0, dtype=np.float64) / SAMPLE_RATE
        env = np.hanning(i1 - i0)
        wave_part = (
            0.55 * np.sin(2.0 * np.pi * f0 * bt)
            + 0.30 * np.sin(2.0 * np.pi * (2.0 * f0) * bt)
            + 0.15 * np.sin(2.0 * np.pi * (3.0 * f0) * bt)
        )
        # Add subtle rasp modulation characteristic of snoring
        rasp = 0.65 + 0.35 * np.sin(2.0 * np.pi * 18.0 * bt)
        signal[i0:i1] += amp * env * rasp * wave_part

    # Three rhythmic snore-like bursts after 12 s calibration
    add_burst(12.0, 1.0, amp=0.18, f0=125.0)
    add_burst(14.5, 1.0, amp=0.20, f0=132.0)
    add_burst(17.0, 1.0, amp=0.19, f0=128.0)

    # Recovery gasp burst after 12 s silence (18.0 -> 30.0 s)
    add_burst(30.0, 0.8, amp=0.28, f0=260.0)

    return np.clip(signal, -1.0, 1.0).astype(np.float32)


def write_pcm16_wav(path: pathlib.Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    int16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(int16.tobytes())


def ensure_golden_fixture() -> pathlib.Path:
    wav_path = FIXTURES_DIR / "golden_snore_scene.wav"
    if not wav_path.exists():
        write_pcm16_wav(wav_path, synthesize_golden_scene())
    return wav_path


if __name__ == "__main__":
    p = ensure_golden_fixture()
    print(f"Wrote {p} ({p.stat().st_size:,} bytes)")
