"""Non-diagnostic Pause+Gasp heuristic detector.

Flags rhythmic snoring followed by >=10 s silence and a sharp recovery burst.
Every emitted event carries the mandatory disclaimer badge:
  "Non-diagnostic acoustic event — for clinician review."
"""

from __future__ import annotations

from collections import deque
from typing import Any

from backend.core.types import PAUSE_GASP_DISCLAIMER, PauseGaspEvent, SnoreEvent


class PauseGaspDetector:
    """Tracks recent confirmed snore events to flag silence + recovery burst."""

    def __init__(
        self,
        min_silence_ms: int = 10_000,
        max_silence_ms: int = 90_000,
        recovery_snr_db: float = 10.0,
        prior_snores_min: int = 2,
        prior_lookback_ms: int = 30_000,
        quiet_snr_db: float = 4.0,
        debug_trace: list[dict[str, Any]] | None = None,
    ) -> None:
        self.min_silence_ms = min_silence_ms
        self.max_silence_ms = max_silence_ms
        self.recovery_snr_db = recovery_snr_db
        self.prior_snores_min = prior_snores_min
        self.prior_lookback_ms = prior_lookback_ms
        self.quiet_snr_db = quiet_snr_db
        self._debug_trace = debug_trace

        self._recent_snores: deque[SnoreEvent] = deque(maxlen=64)
        self._last_snore_end_ms: int | None = None
        self._last_quiet_start_ms: int | None = None
        self._triggered_for_snore_end: int | None = None

    def register_snore(self, event: SnoreEvent) -> None:
        self._recent_snores.append(event)
        self._last_snore_end_ms = event.end_ms
        self._last_quiet_start_ms = None

    def observe_frame(
        self, start_ms: int, end_ms: int, snr_db: float
    ) -> PauseGaspEvent | None:
        """Observe one frame's SNR after Stage 1 noise-floor estimation."""
        if self._last_snore_end_ms is None:
            return None

        if snr_db <= self.quiet_snr_db:
            if self._last_quiet_start_ms is None and start_ms >= self._last_snore_end_ms:
                self._last_quiet_start_ms = start_ms
            return None

        # Sharp recovery burst check
        if (
            snr_db >= self.recovery_snr_db
            and self._last_quiet_start_ms is not None
            and self._triggered_for_snore_end != self._last_snore_end_ms
        ):
            silence_ms = start_ms - self._last_quiet_start_ms
            if self.min_silence_ms <= silence_ms <= self.max_silence_ms:
                window_start = self._last_snore_end_ms - self.prior_lookback_ms
                prior_count = sum(
                    1
                    for s in self._recent_snores
                    if window_start <= s.end_ms <= self._last_snore_end_ms
                )
                if prior_count >= self.prior_snores_min:
                    self._triggered_for_snore_end = self._last_snore_end_ms
                    gap_start = self._last_quiet_start_ms
                    self._last_quiet_start_ms = None
                    return PauseGaspEvent(
                        start_ms=gap_start,
                        end_ms=end_ms,
                        silence_ms=silence_ms,
                        recovery_snr_db=float(snr_db),
                        prior_snore_count=prior_count,
                        event_type="pause_gasp",
                        badge=PAUSE_GASP_DISCLAIMER,
                    )
            elif silence_ms > self.max_silence_ms and self._debug_trace is not None:
                self._debug_trace.append(
                    {
                        "kind": "rejected",
                        "reason": "silence_too_long",
                        "start_ms": self._last_quiet_start_ms,
                        "end_ms": end_ms,
                        "silence_ms": silence_ms,
                    }
                )
        # Reset quiet tracker on non-quiet frame that didn't trigger
        if snr_db > self.quiet_snr_db:
            self._last_quiet_start_ms = None
        return None
