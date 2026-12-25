"""FastAPI server for Snore MVP v0.1.1.

Serves:
  - /api/health
  - /api/sessions (list, detail, delete, import audio file)
  - /api/sessions/{id}/audio (HTTP 206 byte-range Opus streaming)
  - /api/sessions/{id}/labels & DELETE /api/labels/{id}
  - /api/sessions/{id}/factors
  - /api/sessions/{id}/export/html & /api/sessions/{id}/export/zip
  - /api/experiments (list, create)
  - /api/screenings (list, create STOP-Bang / ESS)
  - /api/live/start, /api/live/status, /api/live/stop
  - Static React bundle from frontend/dist (if built)
"""

from __future__ import annotations

import json
import mimetypes
import os
import pathlib
import shutil
import tempfile
import threading
import time
import uuid
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.core.audio_stream import LiveMicStream, iter_audio_frames_ffmpeg
from backend.core.classifier import DEFAULT_MODEL_PATH, YamnetClassifier
from backend.core.pipeline import StreamingPipeline
from backend.core.types import PAUSE_GASP_DISCLAIMER, PipelineConfig
from backend.export.report import build_doctor_zip_bytes, render_doctor_report_html
from backend.storage.db import DEFAULT_DATA_DIR, DEFAULT_DB_PATH, Database
from backend.storage.opus_store import encode_file_to_opus, encode_pcm_to_opus


ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
AUDIO_DIR = DEFAULT_DATA_DIR / "audio"
FRONTEND_DIST = ROOT / "frontend" / "dist"


# --- DEV-ONLY DEBUG INSPECTOR (safe to delete with DevDebugPanel.tsx) ---
def _is_debug_enabled() -> bool:
    return os.getenv("SNORE_DEBUG", "").strip() == "1"


def _debug_sidecar_path(opus_path: pathlib.Path | str) -> pathlib.Path:
    p = pathlib.Path(opus_path)
    return p.with_name(f"{p.name}.debug.json")


def _write_debug_sidecar(
    opus_path: pathlib.Path,
    cfg: PipelineConfig,
    trace: list[dict[str, Any]],
) -> None:
    frames = [item for item in trace if item.get("kind") == "frame"]
    rejected = [item for item in trace if item.get("kind") == "rejected"]
    payload = {
        "version": 1,
        "gate_snr_db": cfg.gate_snr_db,
        "noise_floor_window_frames": cfg.noise_floor_window_frames,
        "noise_floor_ema_alpha": cfg.noise_floor_ema_alpha,
        "gate_max_duration_ms": cfg.gate_max_duration_ms,
        "pause_max_silence_ms": cfg.pause_max_silence_ms,
        "frames": frames,
        "rejected": rejected,
    }
    _debug_sidecar_path(opus_path).write_text(json.dumps(payload), encoding="utf-8")
# --- END DEV-ONLY DEBUG INSPECTOR ---


class LabelIn(BaseModel):
    start_ms: int
    end_ms: int
    tag: str
    event_id: str | None = None
    note: str = ""


class FactorsIn(BaseModel):
    factors: dict[str, str] = Field(default_factory=dict)


class ExperimentIn(BaseModel):
    name: str
    factor_name: str
    target_nights: int = 5
    notes: str = ""


class ScreeningIn(BaseModel):
    kind: str  # 'stop_bang' | 'ess'
    answers: dict[str, Any]


class LiveStartIn(BaseModel):
    title: str = "Overnight Capture"
    calibration_s: float = 12.0


def _score_stop_bang(answers: dict[str, Any]) -> tuple[int, str]:
    keys = ["snoring", "tired", "observed", "pressure", "bmi", "age", "neck", "gender"]
    score = sum(1 for k in keys if bool(answers.get(k)))
    if score >= 5:
        band = "High risk"
    elif score >= 3:
        band = "Intermediate risk"
    else:
        band = "Low risk"
    return score, band


def _score_ess(answers: dict[str, Any]) -> tuple[int, str]:
    score = sum(max(0, min(3, int(v))) for v in answers.values())
    if score >= 16:
        band = "Severe daytime sleepiness"
    elif score >= 11:
        band = "Moderate daytime sleepiness"
    elif score >= 8:
        band = "Mild / borderline"
    else:
        band = "Normal"
    return score, band


class _LiveRecorder:
    """Single-user local live capture coordinator."""

    def __init__(self, db: Database, get_classifier) -> None:
        self.db = db
        self.get_classifier = get_classifier
        self._lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status: dict[str, Any] = {
            "running": False,
            "calibrated": False,
            "elapsed_ms": 0,
            "noise_floor_dbfs": -60.0,
            "current_snr_db": 0.0,
            "snore_events": 0,
            "pause_gasp_events": 0,
            "error": None,
            "last_session_id": None,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def start(self, title: str, calibration_s: float) -> dict[str, Any]:
        with self._lock:
            if self._running:
                raise RuntimeError("Live capture is already running.")
            self._running = True
            self._stop_event.clear()
            self._status = {
                "running": True,
                "title": title,
                "calibration_s": calibration_s,
                "calibrated": False,
                "elapsed_ms": 0,
                "noise_floor_dbfs": -60.0,
                "current_snr_db": 0.0,
                "snore_events": 0,
                "pause_gasp_events": 0,
                "error": None,
                "last_session_id": None,
            }
        self._thread = threading.Thread(
            target=self._run_loop, args=(title, calibration_s), daemon=True
        )
        self._thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=15.0)
        return self.status()

    def _run_loop(self, title: str, calibration_s: float) -> None:
        mic = LiveMicStream()
        cfg = PipelineConfig(calibration_s=calibration_s)
        clf = self.get_classifier()
        trace: list[dict[str, Any]] | None = [] if _is_debug_enabled() else None
        pipe = StreamingPipeline(config=cfg, classifier=clf, debug_trace=trace)
        pcm_chunks: list[np.ndarray] = []
        t0 = time.monotonic()
        try:
            mic.start()
            while not self._stop_event.is_set():
                frame = mic.read_frame(timeout=0.25)
                if frame is None:
                    continue
                pcm_chunks.append(frame)
                floor_dbfs, snr_db, _, _ = pipe.push_frame(frame)
                with self._lock:
                    self._status.update(
                        {
                            "calibrated": pipe.calibrated,
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                            "noise_floor_dbfs": round(floor_dbfs, 2),
                            "current_snr_db": round(snr_db, 2),
                            "snore_events": len(pipe._snore_events),
                            "pause_gasp_events": len(pipe._pause_gasp_events),
                        }
                    )
            mic.stop()
            result = pipe.finalize()
            sid = uuid.uuid4().hex[:12]
            opus_path = AUDIO_DIR / f"{sid}.opus"
            if pcm_chunks:
                full_pcm = np.concatenate(pcm_chunks)
                encode_pcm_to_opus(full_pcm, opus_path)
            else:
                encode_pcm_to_opus(np.zeros(cfg.sample_rate, dtype=np.float32), opus_path)
            if trace is not None:
                _write_debug_sidecar(opus_path, cfg, trace)
            self.db.create_session_with_results(
                session_id=sid,
                title=title,
                source="live",
                opus_path=str(opus_path),
                summary=result.summary,
                epochs=result.epochs,
                snore_events=result.snore_events,
                pause_gasp_events=result.pause_gasp_events,
            )
            with self._lock:
                self._status["last_session_id"] = sid
        except Exception as exc:
            with self._lock:
                self._status["error"] = str(exc)
        finally:
            try:
                mic.stop()
            except Exception:
                pass
            with self._lock:
                self._running = False
                self._status["running"] = False


def create_app(db_path: pathlib.Path | str = DEFAULT_DB_PATH) -> FastAPI:
    app = FastAPI(title="Snore MVP v0.1.1", version="0.1.1")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    db = Database(db_path)

    _clf_cache: dict[str, Any] = {"instance": None, "loaded": False}

    def get_classifier():
        if not _clf_cache["loaded"]:
            _clf_cache["loaded"] = True
            if DEFAULT_MODEL_PATH.exists():
                try:
                    _clf_cache["instance"] = YamnetClassifier()
                except Exception:
                    _clf_cache["instance"] = None
        return _clf_cache["instance"]

    recorder = _LiveRecorder(db, get_classifier)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "yamnet_loaded": DEFAULT_MODEL_PATH.exists(),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "pause_gasp_disclaimer": PAUSE_GASP_DISCLAIMER,
        }

    @app.get("/api/sessions")
    def list_sessions() -> list[dict[str, Any]]:
        return db.list_sessions()

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        sess = db.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return sess

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, bool]:
        sess = db.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        opus = pathlib.Path(sess["opus_path"])
        if opus.exists():
            opus.unlink()
        debug_path = _debug_sidecar_path(opus)
        if debug_path.exists():
            debug_path.unlink()
        db.delete_session(session_id)
        return {"deleted": True}

    @app.post("/api/sessions/import")
    async def import_session(
        file: UploadFile = File(...),
        title: str = Form("Imported Recording"),
        calibration_s: float = Form(12.0),
        gate_snr_db: float = Form(6.0),
        yamnet_threshold: float = Form(0.25),
    ) -> dict[str, Any]:
        sid = uuid.uuid4().hex[:12]
        suffix = pathlib.Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.TemporaryDirectory() as td:
            tmp_in = pathlib.Path(td) / f"input{suffix}"
            with tmp_in.open("wb") as f:
                while chunk := await file.read(1024 * 1024):
                    f.write(chunk)

            opus_path = AUDIO_DIR / f"{sid}.opus"
            encode_file_to_opus(tmp_in, opus_path)

            cfg = PipelineConfig(
                calibration_s=calibration_s,
                gate_snr_db=gate_snr_db,
                yamnet_snore_threshold=yamnet_threshold,
            )
            trace: list[dict[str, Any]] | None = [] if _is_debug_enabled() else None
            pipe = StreamingPipeline(config=cfg, classifier=get_classifier(), debug_trace=trace)
            result = pipe.run(
                iter_audio_frames_ffmpeg(opus_path, frame_samples=cfg.frame_samples)
            )
            if trace is not None:
                _write_debug_sidecar(opus_path, cfg, trace)

        db.create_session_with_results(
            session_id=sid,
            title=title.strip() or (file.filename or "Imported Recording"),
            source="import",
            opus_path=str(opus_path),
            summary=result.summary,
            epochs=result.epochs,
            snore_events=result.snore_events,
            pause_gasp_events=result.pause_gasp_events,
        )
        return db.get_session(sid)  # type: ignore[return-value]

    # --- DEV-ONLY DEBUG INSPECTOR ROUTE ---
    @app.get("/api/sessions/{session_id}/debug")
    def get_session_debug(session_id: str) -> dict[str, Any]:
        sess = db.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        debug_path = _debug_sidecar_path(sess["opus_path"])
        if not debug_path.exists():
            raise HTTPException(status_code=404, detail="Debug trace not found")
        return json.loads(debug_path.read_text(encoding="utf-8"))
    # --- END DEV-ONLY DEBUG INSPECTOR ROUTE ---

    @app.get("/api/sessions/{session_id}/audio")
    def stream_session_audio(session_id: str, request: Request) -> Response:
        sess = db.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        opus_path = pathlib.Path(sess["opus_path"])
        if not opus_path.exists():
            raise HTTPException(status_code=404, detail="Audio archive not found")

        file_size = opus_path.stat().st_size
        content_type = mimetypes.guess_type(str(opus_path))[0] or "audio/ogg"
        range_header = request.headers.get("range")

        if range_header and range_header.startswith("bytes="):
            spec = range_header.replace("bytes=", "", 1).split(",")[0].strip()
            s_str, _, e_str = spec.partition("-")
            start = int(s_str) if s_str else 0
            end = int(e_str) if e_str else file_size - 1
            start = max(0, min(start, file_size - 1))
            end = max(start, min(end, file_size - 1))
            length = end - start + 1

            def _iter_range():
                with opus_path.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk

            return StreamingResponse(
                _iter_range(),
                status_code=206,
                media_type=content_type,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Content-Length": str(length),
                },
            )

        def _iter_all():
            with opus_path.open("rb") as f:
                while chunk := f.read(65536):
                    yield chunk

        return StreamingResponse(
            _iter_all(),
            media_type=content_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
            },
        )

    @app.post("/api/sessions/{session_id}/labels")
    def add_label(session_id: str, body: LabelIn) -> dict[str, Any]:
        if db.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return db.add_label(
            session_id=session_id,
            start_ms=body.start_ms,
            end_ms=body.end_ms,
            tag=body.tag,
            event_id=body.event_id,
            note=body.note,
        )

    @app.delete("/api/labels/{label_id}")
    def delete_label(label_id: str) -> dict[str, Any]:
        res = db.delete_label(label_id)
        if res is None:
            raise HTTPException(status_code=404, detail="Label not found")
        return {"deleted": True, "session_summary": res}

    @app.put("/api/sessions/{session_id}/factors")
    def set_factors(session_id: str, body: FactorsIn) -> dict[str, str]:
        if db.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return db.set_session_factors(session_id, body.factors)

    @app.get("/api/experiments")
    def list_experiments() -> list[dict[str, Any]]:
        return db.list_experiments()

    @app.post("/api/experiments")
    def create_experiment(body: ExperimentIn) -> dict[str, Any]:
        return db.create_experiment(
            name=body.name.strip(),
            factor_name=body.factor_name.strip(),
            target_nights=body.target_nights,
            notes=body.notes.strip(),
        )

    @app.get("/api/screenings")
    def list_screenings() -> list[dict[str, Any]]:
        return db.list_screenings()

    @app.post("/api/screenings")
    def create_screening(body: ScreeningIn) -> dict[str, Any]:
        if body.kind == "stop_bang":
            total, band = _score_stop_bang(body.answers)
        elif body.kind == "ess":
            total, band = _score_ess(body.answers)
        else:
            raise HTTPException(status_code=400, detail="kind must be 'stop_bang' or 'ess'")
        return db.add_screening(
            kind=body.kind, answers=body.answers, total_score=total, risk_band=band
        )

    @app.get("/api/sessions/{session_id}/export/html")
    def export_html(session_id: str) -> HTMLResponse:
        sess = db.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        html_doc = render_doctor_report_html(sess, db.list_screenings())
        return HTMLResponse(
            content=html_doc,
            headers={"Content-Disposition": f'inline; filename="doctor_report_{session_id}.html"'},
        )

    @app.get("/api/sessions/{session_id}/export/zip")
    def export_zip(session_id: str) -> Response:
        sess = db.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        data = build_doctor_zip_bytes(sess, db.list_screenings())
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="snore_doctor_bundle_{session_id}.zip"'},
        )

    @app.post("/api/live/start")
    def live_start(body: LiveStartIn) -> dict[str, Any]:
        try:
            return recorder.start(body.title, body.calibration_s)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/live/status")
    def live_status() -> dict[str, Any]:
        return recorder.status()

    @app.post("/api/live/stop")
    def live_stop() -> dict[str, Any]:
        return recorder.stop()

    if FRONTEND_DIST.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

    return app


app = create_app()


def run_server() -> None:
    uvicorn.run("backend.api.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run_server()
