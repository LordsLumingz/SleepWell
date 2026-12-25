"""snore-bench: Offline threshold sweep & Precision / Recall / F1 evaluator.

Replays labeled Opus sessions from SQLite through `backend/core/` and sweeps
Stage 1 DSP SNR thresholds and Stage 2 YAMNet snore probability thresholds.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from typing import Any, Iterator

import numpy as np
from scipy.signal import butter, sosfilt

from backend.core.audio_stream import iter_audio_frames_ffmpeg
from backend.core.classifier import DEFAULT_MODEL_PATH, YamnetClassifier
from backend.core.pipeline import StreamingPipeline
from backend.core.types import FRAME_SAMPLES, SAMPLE_RATE, PipelineConfig
from backend.storage.db import DEFAULT_DB_PATH, Database

ESC50_DEFAULT_NEGATIVES = {
    "breathing",
    "coughing",
    "door_wood_knock",
    "door_wood_creaks",
    "clock_alarm",
    "footsteps",
    "vacuum_cleaner",
}


class PhoneDegrader:
    """Causal smartphone-mic simulation: 120 Hz HPF + mild compression + optional noise bed."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        hpf_hz: float = 120.0,
        noise_snr_db: float | None = 3.0,
        seed: int = 0,
    ) -> None:
        nyq = sample_rate / 2.0
        self._sos = butter(N=4, Wn=hpf_hz / nyq, btype="highpass", output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        self._noise_sos = butter(N=2, Wn=800.0 / nyq, btype="lowpass", output="sos")
        self._noise_zi = np.zeros((self._noise_sos.shape[0], 2), dtype=np.float64)
        self.noise_snr_db = noise_snr_db
        self._rng = np.random.default_rng(seed)
        self._env = 0.0
        self._attack = float(np.exp(-1.0 / (0.01 * sample_rate)))
        self._release = float(np.exp(-1.0 / (0.15 * sample_rate)))
        self._noise_rms = 0.005  # baseline ambient fan/AC floor (~-46 dBFS)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        x = np.asarray(frame, dtype=np.float64)
        if x.size == 0:
            return frame.astype(np.float32, copy=False)

        # 1. Causal 120 Hz high-pass filter (smartphone mic low-end roll-off)
        y, self._zi = sosfilt(self._sos, x, zi=self._zi)

        # 2. Mild causal dynamic range compression (threshold -24 dBFS, ratio 2.5:1)
        frame_rms = float(np.sqrt(np.mean(np.square(y))))
        coeff = self._attack if frame_rms > self._env else self._release
        self._env = coeff * self._env + (1.0 - coeff) * frame_rms
        thr = 10.0 ** (-24.0 / 20.0)
        if self._env > thr:
            gain = (self._env / thr) ** (1.0 / 2.5 - 1.0)
            y = y * gain

        # 3. Optional additive AC/fan noise bed at target SNR (dB)
        if self.noise_snr_db is not None:
            raw_noise = self._rng.normal(0.0, 1.0, size=y.size)
            bed, self._noise_zi = sosfilt(self._noise_sos, raw_noise, zi=self._noise_zi)
            bed_rms = float(np.sqrt(np.mean(np.square(bed)))) + 1e-10
            if frame_rms > 0.01:
                # Track mild noise relative to active speech/snore level clamped to reasonable floor
                target_noise = frame_rms / (10.0 ** (self.noise_snr_db / 20.0))
                self._noise_rms = 0.9 * self._noise_rms + 0.1 * min(0.05, max(0.004, target_noise))
            y = y + bed * (self._noise_rms / bed_rms)

        return np.clip(y, -1.0, 1.0).astype(np.float32)


def _apply_degrader(
    frames: Iterator[np.ndarray],
    degrader: PhoneDegrader | None,
) -> Iterator[np.ndarray]:
    if degrader is None:
        yield from frames
        return
    for frame in frames:
        yield degrader.process_frame(frame)


def _load_audio_1d(path: pathlib.Path, frame_samples: int = FRAME_SAMPLES) -> np.ndarray:
    chunks = list(iter_audio_frames_ffmpeg(path, sample_rate=SAMPLE_RATE, frame_samples=frame_samples))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def build_synthetic_scene(
    positive_files: list[pathlib.Path],
    negative_files: list[pathlib.Path],
    lead_ambient_s: float = 15.0,
    gap_s: float = 2.5,
    seed: int = 42,
) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
    """Stitch positive/negative clips onto an ambient noise bed with 15 s lead-in."""
    rng = np.random.default_rng(seed)
    items: list[tuple[str, pathlib.Path]] = [("pos", p) for p in positive_files] + [
        ("neg", p) for p in negative_files
    ]
    rng.shuffle(items)

    gap_samples = int(gap_s * SAMPLE_RATE)
    segments: list[np.ndarray] = [np.zeros(int(lead_ambient_s * SAMPLE_RATE), dtype=np.float32)]
    cursor = segments[0].size
    positives: list[tuple[int, int]] = []
    negatives: list[tuple[int, int]] = []

    for label, path in items:
        clip = _load_audio_1d(path)
        if clip.size == 0:
            continue
        start_ms = int(round(cursor * 1000.0 / SAMPLE_RATE))
        end_ms = int(round((cursor + clip.size) * 1000.0 / SAMPLE_RATE))
        if label == "pos":
            positives.append((start_ms, end_ms))
        else:
            negatives.append((start_ms, end_ms))
        segments.append(clip)
        segments.append(np.zeros(gap_samples, dtype=np.float32))
        cursor += clip.size + gap_samples

    scene = np.concatenate(segments)
    t = np.arange(scene.size, dtype=np.float64) / SAMPLE_RATE
    ambient = 0.002 * np.sin(2.0 * np.pi * 60.0 * t) + rng.normal(0.0, 0.004, size=scene.size)
    scene = np.clip(scene.astype(np.float64) + ambient, -1.0, 1.0).astype(np.float32)
    return scene, positives, negatives


def _iter_array_frames(pcm: np.ndarray, frame_samples: int = FRAME_SAMPLES) -> Iterator[np.ndarray]:
    for idx in range(0, pcm.size, frame_samples):
        yield pcm[idx : idx + frame_samples]


def _collect_audio_files(directory: pathlib.Path) -> list[pathlib.Path]:
    exts = {".wav", ".flac", ".mp3", ".m4a", ".opus", ".ogg"}
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _collect_esc50_files(esc50_dir: pathlib.Path) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    csv_path = esc50_dir / "meta" / "esc50.csv"
    audio_dir = esc50_dir / "audio"
    if not csv_path.exists() or not audio_dir.exists():
        raise FileNotFoundError(
            f"Expected ESC-50 layout with meta/esc50.csv and audio/ under {esc50_dir}"
        )
    positives: list[pathlib.Path] = []
    negatives: list[pathlib.Path] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = str(row.get("category", "")).strip()
            fpath = audio_dir / str(row.get("filename", "")).strip()
            if not fpath.exists():
                continue
            if cat == "snoring":
                positives.append(fpath)
            elif cat in ESC50_DEFAULT_NEGATIVES:
                negatives.append(fpath)
    return positives, negatives


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def evaluate_predictions(
    predicted: list[tuple[int, int]],
    positives: list[tuple[int, int]],
    negatives: list[tuple[int, int]],
) -> dict[str, Any]:
    """Compute event-level Precision, Recall, F1 against labeled spans."""
    tp = 0
    matched_pos = set()
    fp = 0
    for ps, pe in predicted:
        hit_pos = None
        for idx, (gs, ge) in enumerate(positives):
            if _overlaps(ps, pe, gs, ge):
                hit_pos = idx
                break
        if hit_pos is not None:
            if hit_pos not in matched_pos:
                matched_pos.add(hit_pos)
                tp += 1
        elif any(_overlaps(ps, pe, ns, ne) for ns, ne in negatives):
            fp += 1
        else:
            # Unlabeled detection counts conservatively as FP when positive labels exist
            if positives:
                fp += 1
    fn = max(0, len(positives) - len(matched_pos))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_benchmark(
    db_path: pathlib.Path,
    snr_grid: list[float],
    yamnet_grid: list[float],
    use_yamnet: bool = True,
    simulate_phone: bool = False,
    phone_snr_db: float | None = 3.0,
) -> list[dict[str, Any]]:
    db = Database(db_path)
    sessions = db.list_sessions()
    labeled_sessions = []
    for s in sessions:
        full = db.get_session(s["id"])
        if full and full["labels"] and pathlib.Path(full["opus_path"]).exists():
            labeled_sessions.append(full)

    if not labeled_sessions:
        return []

    classifier = YamnetClassifier() if (use_yamnet and DEFAULT_MODEL_PATH.exists()) else None
    rows: list[dict[str, Any]] = []

    for snr_thr in snr_grid:
        for y_thr in (yamnet_grid if classifier else [0.0]):
            total_tp = total_fp = total_fn = 0
            for sess in labeled_sessions:
                cfg = PipelineConfig(
                    gate_snr_db=snr_thr,
                    yamnet_snore_threshold=y_thr,
                )
                pipe = StreamingPipeline(config=cfg, classifier=classifier)
                degrader = PhoneDegrader(noise_snr_db=phone_snr_db) if simulate_phone else None
                result = pipe.run(
                    _apply_degrader(
                        iter_audio_frames_ffmpeg(sess["opus_path"], frame_samples=cfg.frame_samples),
                        degrader,
                    )
                )
                preds = [(e.start_ms, e.end_ms) for e in result.snore_events]
                positives = [
                    (lb["start_ms"], lb["end_ms"])
                    for lb in sess["labels"]
                    if lb["tag"] == "true_snore"
                ]
                negatives = [
                    (lb["start_ms"], lb["end_ms"])
                    for lb in sess["labels"]
                    if str(lb["tag"]).startswith("false_positive")
                    or lb["tag"] == "quiet_spot_check"
                ]
                m = evaluate_predictions(preds, positives, negatives)
                total_tp += m["tp"]
                total_fp += m["fp"]
                total_fn += m["fn"]

            p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
            rows.append(
                {
                    "gate_snr_db": snr_thr,
                    "yamnet_threshold": y_thr,
                    "tp": total_tp,
                    "fp": total_fp,
                    "fn": total_fn,
                    "precision": round(p, 4),
                    "recall": round(r, 4),
                    "f1": round(f1, 4),
                }
            )
    rows.sort(key=lambda x: x["f1"], reverse=True)
    return rows


def run_external_benchmark(
    positive_files: list[pathlib.Path],
    negative_files: list[pathlib.Path],
    snr_grid: list[float],
    yamnet_grid: list[float],
    use_yamnet: bool = True,
    simulate_phone: bool = False,
    phone_snr_db: float | None = 3.0,
    lead_ambient_s: float = 15.0,
) -> list[dict[str, Any]]:
    if not positive_files and not negative_files:
        return []
    scene, positives, negatives = build_synthetic_scene(
        positive_files=positive_files,
        negative_files=negative_files,
        lead_ambient_s=lead_ambient_s,
    )
    classifier = YamnetClassifier() if (use_yamnet and DEFAULT_MODEL_PATH.exists()) else None
    rows: list[dict[str, Any]] = []
    for snr_thr in snr_grid:
        for y_thr in (yamnet_grid if classifier else [0.0]):
            cfg = PipelineConfig(
                calibration_s=min(12.0, lead_ambient_s),
                gate_snr_db=snr_thr,
                yamnet_snore_threshold=y_thr,
            )
            pipe = StreamingPipeline(config=cfg, classifier=classifier)
            degrader = PhoneDegrader(noise_snr_db=phone_snr_db) if simulate_phone else None
            result = pipe.run(
                _apply_degrader(_iter_array_frames(scene, cfg.frame_samples), degrader)
            )
            preds = [(e.start_ms, e.end_ms) for e in result.snore_events]
            m = evaluate_predictions(preds, positives, negatives)
            rows.append(
                {
                    "gate_snr_db": snr_thr,
                    "yamnet_threshold": y_thr,
                    **m,
                }
            )
    rows.sort(key=lambda x: x["f1"], reverse=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Snore MVP offline threshold benchmark")
    parser.add_argument("--db", type=pathlib.Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--snr", type=str, default="4,6,8,10,12")
    parser.add_argument("--yamnet", type=str, default="0.15,0.25,0.35,0.50")
    parser.add_argument("--no-yamnet", action="store_true")
    parser.add_argument(
        "--simulate-phone",
        action="store_true",
        help="Apply causal 120 Hz HPF, mild compression, and additive AC/fan noise bed.",
    )
    parser.add_argument(
        "--phone-snr-db",
        type=float,
        default=3.0,
        help="Target additive noise-bed SNR (dB) when --simulate-phone is enabled.",
    )
    parser.add_argument(
        "--esc50-dir",
        type=pathlib.Path,
        default=None,
        help="Local gitignored ESC-50 dataset root (contains meta/esc50.csv and audio/).",
    )
    parser.add_argument(
        "--positives-dir",
        type=pathlib.Path,
        default=None,
        help="Directory of positive snore clips to stitch onto a 15 s ambient lead-in scene.",
    )
    parser.add_argument(
        "--negatives-dir",
        type=pathlib.Path,
        default=None,
        help="Directory of negative distractor clips to stitch onto the ambient scene.",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    snr_grid = [float(x) for x in args.snr.split(",") if x.strip()]
    yamnet_grid = [float(x) for x in args.yamnet.split(",") if x.strip()]

    if args.esc50_dir is not None:
        pos_files, neg_files = _collect_esc50_files(args.esc50_dir)
        results = run_external_benchmark(
            positive_files=pos_files,
            negative_files=neg_files,
            snr_grid=snr_grid,
            yamnet_grid=yamnet_grid,
            use_yamnet=not args.no_yamnet,
            simulate_phone=args.simulate_phone,
            phone_snr_db=args.phone_snr_db,
        )
    elif args.positives_dir is not None or args.negatives_dir is not None:
        pos_files = _collect_audio_files(args.positives_dir) if args.positives_dir else []
        neg_files = _collect_audio_files(args.negatives_dir) if args.negatives_dir else []
        results = run_external_benchmark(
            positive_files=pos_files,
            negative_files=neg_files,
            snr_grid=snr_grid,
            yamnet_grid=yamnet_grid,
            use_yamnet=not args.no_yamnet,
            simulate_phone=args.simulate_phone,
            phone_snr_db=args.phone_snr_db,
        )
    else:
        results = run_benchmark(
            args.db,
            snr_grid,
            yamnet_grid,
            use_yamnet=not args.no_yamnet,
            simulate_phone=args.simulate_phone,
            phone_snr_db=args.phone_snr_db,
        )

    if not results:
        if args.esc50_dir or args.positives_dir or args.negatives_dir:
            print("No matching audio files found for external benchmark.")
        else:
            print("No labeled sessions with existing Opus files found in database.")
        return 0

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    print(f"{'SNR(dB)':>8} {'YAMNet':>8} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print("-" * 58)
    for row in results:
        print(
            f"{row['gate_snr_db']:8.1f} {row['yamnet_threshold']:8.2f} "
            f"{row['tp']:4d} {row['fp']:4d} {row['fn']:4d} "
            f"{row['precision']:7.3f} {row['recall']:7.3f} {row['f1']:7.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
