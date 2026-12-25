"""Stage 2 Classifier: YAMNet LiteRT/TFLite inference on gated audio windows.

Accepts raw 16 kHz mono float32 PCM in [-1, 1] directly (YAMNet TFLite includes
its own built-in spectrogram layer) so Python, Android LiteRT, and iOS LiteRT
all share the exact same model artifact and input contract.
"""

from __future__ import annotations

import csv
import pathlib
from typing import Protocol

import numpy as np

from backend.core.types import ClassificationScores, YAMNET_WINDOW_SAMPLES


ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "yamnet.tflite"
DEFAULT_CLASS_MAP_PATH = ROOT / "models" / "yamnet_class_map.csv"


class AudioClassifier(Protocol):
    """Protocol implemented by YamnetClassifier and deterministic test doubles."""

    def classify(self, waveform: np.ndarray) -> ClassificationScores: ...


def load_class_map(csv_path: pathlib.Path) -> list[str]:
    """Load ordered AudioSet display names from yamnet_class_map.csv."""
    names: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            names.append(row["display_name"])
    return names


def _find_label_indices(names: list[str], targets: set[str]) -> list[int]:
    lowered = {t.lower() for t in targets}
    return [i for i, n in enumerate(names) if n.lower() in lowered]


def _make_interpreter(model_path: pathlib.Path):
    """Load LiteRT Interpreter (fallback to tflite_runtime)."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore[import-not-found]
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Neither ai-edge-litert nor tflite-runtime is installed. "
                "Install with: uv pip install ai-edge-litert"
            ) from exc
    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    return interp


class YamnetClassifier:
    """Wrapper around Apache-2.0 YAMNet TFLite (in-graph spectrogram)."""

    def __init__(
        self,
        model_path: pathlib.Path | str = DEFAULT_MODEL_PATH,
        class_map_path: pathlib.Path | str = DEFAULT_CLASS_MAP_PATH,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        self.class_map_path = pathlib.Path(class_map_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YAMNet model not found at {self.model_path}. "
                "Run: python scripts/fetch_models.py"
            )
        if not self.class_map_path.exists():
            raise FileNotFoundError(
                f"YAMNet class map not found at {self.class_map_path}. "
                "Run: python scripts/fetch_models.py"
            )

        self.class_names = load_class_map(self.class_map_path)
        self._snore_idx = _find_label_indices(self.class_names, {"Snoring", "Snort"})
        self._cough_idx = _find_label_indices(
            self.class_names, {"Cough", "Throat clearing"}
        )
        self._speech_idx = _find_label_indices(
            self.class_names, {"Speech", "Conversation", "Narration, monologue"}
        )
        self._silence_idx = set(_find_label_indices(self.class_names, {"Silence"}))

        self._interpreter = _make_interpreter(self.model_path)
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()
        self._input_index = self._input_details[0]["index"]
        self._scores_index = self._output_details[0]["index"]
        self._input_shape = tuple(self._input_details[0]["shape"])

    def _prepare_waveform(self, waveform: np.ndarray) -> np.ndarray:
        pcm = np.asarray(waveform, dtype=np.float32).reshape(-1)
        pcm = np.clip(pcm, -1.0, 1.0)
        # Support both fixed-length (15600,) and dynamic-length (1,) TFLite signatures
        target_len = (
            int(self._input_shape[0])
            if len(self._input_shape) == 1 and self._input_shape[0] > 1
            else YAMNET_WINDOW_SAMPLES
        )
        if pcm.size < target_len:
            pcm = np.pad(pcm, (0, target_len - pcm.size), mode="constant")
        elif len(self._input_shape) == 1 and self._input_shape[0] > 1 and pcm.size > target_len:
            # Center-crop to fixed model window
            offset = (pcm.size - target_len) // 2
            pcm = pcm[offset : offset + target_len]
        return pcm

    def _scores_from_vector(self, patch_scores: np.ndarray) -> ClassificationScores:
        snoring = float(max((patch_scores[i] for i in self._snore_idx), default=0.0))
        cough = float(max((patch_scores[i] for i in self._cough_idx), default=0.0))
        speech = float(max((patch_scores[i] for i in self._speech_idx), default=0.0))

        # Prefer highest non-Silence label so silent sub-patches don't mask active events
        filtered = patch_scores.copy()
        for si in self._silence_idx:
            if si < filtered.size:
                filtered[si] = -1.0
        best_non_silent_i = int(np.argmax(filtered))
        if filtered[best_non_silent_i] > 0.01:
            top_i = best_non_silent_i
        else:
            top_i = int(np.argmax(patch_scores))
        top_label = (
            self.class_names[top_i] if top_i < len(self.class_names) else f"class_{top_i}"
        )
        top_score = float(patch_scores[top_i])

        return ClassificationScores(
            snoring=snoring,
            cough=cough,
            speech=speech,
            top_label=top_label,
            top_score=top_score,
        )

    def _run_raw_scores(self, waveform: np.ndarray) -> np.ndarray:
        pcm = self._prepare_waveform(waveform)
        if len(self._input_shape) == 1 and self._input_shape[0] != pcm.size:
            self._interpreter.resize_tensor_input(
                self._input_index, [pcm.size], strict=True
            )
            self._interpreter.allocate_tensors()
        self._interpreter.set_tensor(self._input_index, pcm)
        self._interpreter.invoke()
        return self._interpreter.get_tensor(self._scores_index).copy()

    def classify(self, waveform: np.ndarray) -> ClassificationScores:
        scores = self._run_raw_scores(waveform)
        if scores.ndim == 2:
            # Dynamic YAMNet outputs (num_patches, 521); max-pool across patches
            patch_scores = np.max(scores, axis=0)
        else:
            patch_scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        return self._scores_from_vector(patch_scores)

    def classify_patches(
        self, waveform: np.ndarray
    ) -> list[tuple[int, int, ClassificationScores]]:
        """Run YAMNet once and return per-patch (rel_start_ms, rel_end_ms, scores).

        YAMNet patch timing: 0.96 s window, 0.48 s hop at 16 kHz.
        """
        raw = self._run_raw_scores(waveform)
        if raw.ndim != 2:
            dur_ms = int(round(waveform.size * 1000.0 / 16_000))
            return [(0, dur_ms, self._scores_from_vector(raw.reshape(-1)))]
        total_ms = int(round(waveform.size * 1000.0 / 16_000))
        out: list[tuple[int, int, ClassificationScores]] = []
        for idx in range(raw.shape[0]):
            s_ms = idx * 480
            e_ms = min(total_ms, s_ms + 960) if total_ms > 0 else s_ms + 960
            if e_ms <= s_ms:
                continue
            out.append((s_ms, e_ms, self._scores_from_vector(raw[idx])))
        return out
