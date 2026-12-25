"""Full-night Opus archive encoder/clipper via ffmpeg/libopus.

Stores sessions at 16-24 kbps Opus (~60 MB per 8-hour night) for full-night
scrubbing over HTTP byte-range streaming.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import numpy as np

from backend.core.types import SAMPLE_RATE


DEFAULT_OPUS_BITRATE = "20k"


def encode_file_to_opus(
    src_path: pathlib.Path | str,
    dest_path: pathlib.Path | str,
    bitrate: str = DEFAULT_OPUS_BITRATE,
    sample_rate: int = SAMPLE_RATE,
) -> pathlib.Path:
    """Transcode an input audio file into mono Opus (.opus)."""
    src = pathlib.Path(src_path)
    dest = pathlib.Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg with libopus is required on PATH.")

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "libopus",
        "-b:a",
        bitrate,
        "-vbr",
        "on",
        "-compression_level",
        "6",
        "-application",
        "voip",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg opus encode failed: {proc.stderr.strip()}")
    return dest


def encode_pcm_to_opus(
    pcm: np.ndarray,
    dest_path: pathlib.Path | str,
    bitrate: str = DEFAULT_OPUS_BITRATE,
    sample_rate: int = SAMPLE_RATE,
) -> pathlib.Path:
    """Encode raw 16 kHz mono float32 PCM array directly into Opus (.opus)."""
    dest = pathlib.Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg with libopus is required on PATH.")

    pcm_f32 = np.asarray(pcm, dtype=np.float32).reshape(-1)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:a",
        "libopus",
        "-b:a",
        bitrate,
        "-vbr",
        "on",
        "-application",
        "voip",
        str(dest),
    ]
    proc = subprocess.run(cmd, input=pcm_f32.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg pcm->opus encode failed: {proc.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return dest


def extract_clip_wav(
    opus_path: pathlib.Path | str,
    dest_wav: pathlib.Path | str,
    start_ms: int,
    end_ms: int,
    pad_ms: int = 1000,
    sample_rate: int = SAMPLE_RATE,
) -> pathlib.Path:
    """Extract a short WAV clip around an event for export bundles."""
    src = pathlib.Path(opus_path)
    dest = pathlib.Path(dest_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required on PATH.")

    s_sec = max(0.0, (start_ms - pad_ms) / 1000.0)
    dur_sec = max(0.5, (end_ms - start_ms + 2 * pad_ms) / 1000.0)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{s_sec:.3f}",
        "-i",
        str(src),
        "-t",
        f"{dur_sec:.3f}",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg clip extract failed: {proc.stderr.strip()}")
    return dest
