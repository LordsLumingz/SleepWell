"""Fetch official Apache-2.0 YAMNet TFLite model and class map CSV.

Downloads:
  - models/yamnet.tflite          (dynamic/float32 input with built-in spectrogram)
  - models/yamnet_class_map.csv   (521 AudioSet classes)
"""

from __future__ import annotations

import hashlib
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

YAMNET_TFLITE_URL = "https://tfhub.dev/google/lite-model/yamnet/tflite/1?lite-format=tflite"
YAMNET_CLASS_MAP_URL = (
    "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: pathlib.Path) -> None:
    print(f"Downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "snore-mvp/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"  saved {len(data):,} bytes (sha256: {_sha256(dest)[:16]}...)")


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tflite_path = MODELS_DIR / "yamnet.tflite"
    csv_path = MODELS_DIR / "yamnet_class_map.csv"

    force = "--force" in sys.argv
    if force or not tflite_path.exists():
        _download(YAMNET_TFLITE_URL, tflite_path)
    else:
        print(f"Exists: {tflite_path} ({tflite_path.stat().st_size:,} bytes)")

    if force or not csv_path.exists():
        _download(YAMNET_CLASS_MAP_URL, csv_path)
    else:
        print(f"Exists: {csv_path} ({csv_path.stat().st_size:,} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
