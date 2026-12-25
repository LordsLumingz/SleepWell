"""Fixed 16 kHz mono float32 PCM framing for batch files and live mic."""

from __future__ import annotations

import pathlib
import queue
import shutil
import subprocess
import wave
from typing import Iterator

import numpy as np

from backend.core.types import FRAME_SAMPLES, SAMPLE_RATE


def iter_wav_frames(
    wav_path: pathlib.Path | str,
    frame_samples: int = FRAME_SAMPLES,
) -> Iterator[np.ndarray]:
    """Read a 16 kHz mono 16-bit PCM WAV directly (zero external deps)."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"Expected 16 kHz mono 16-bit WAV, got "
                f"{wf.getframerate()} Hz, {wf.getnchannels()} ch, {wf.getsampwidth() * 8}-bit"
            )
        while True:
            raw = wf.readframes(frame_samples)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if samples.size < frame_samples:
                # Pad final partial frame with zeros only to keep fixed framing
                yield samples
                break
            yield samples


def iter_audio_frames_ffmpeg(
    audio_path: pathlib.Path | str,
    sample_rate: int = SAMPLE_RATE,
    frame_samples: int = FRAME_SAMPLES,
) -> Iterator[np.ndarray]:
    """Decode any audio file (WAV/M4A/MP3/Opus/FLAC) to 16 kHz mono float32 PCM."""
    path = pathlib.Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        # Fallback for 16 kHz mono PCM16 WAV when ffmpeg is unavailable
        if path.suffix.lower() == ".wav":
            yield from iter_wav_frames(path, frame_samples=frame_samples)
            return
        raise RuntimeError("ffmpeg is required on PATH to decode non-WAV audio files.")

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    bytes_per_frame = frame_samples * 4
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert proc.stdout is not None
        remainder = b""
        while True:
            chunk = proc.stdout.read(bytes_per_frame * 16)
            if not chunk:
                break
            buf = remainder + chunk
            usable = (len(buf) // bytes_per_frame) * bytes_per_frame
            for offset in range(0, usable, bytes_per_frame):
                yield np.frombuffer(
                    buf[offset : offset + bytes_per_frame], dtype=np.float32
                ).copy()
            remainder = buf[usable:]
        if remainder and len(remainder) >= 4:
            usable = (len(remainder) // 4) * 4
            yield np.frombuffer(remainder[:usable], dtype=np.float32).copy()
        ret = proc.wait()
        if ret != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"ffmpeg decode failed (exit {ret}): {err.strip()}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


class LiveMicStream:
    """Thread-safe live microphone reader yielding 16 kHz mono float32 frames."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_samples: int = FRAME_SAMPLES,
        device: int | str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.device = device
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stream = None

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            self._queue.put_nowait(mono)
        except queue.Full:
            pass

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_samples,
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()

    def read_frame(self, timeout: float = 0.5) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
