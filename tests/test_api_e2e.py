"""End-to-end verification test covering DB, Opus, API, exports, and bench."""

from __future__ import annotations

import io
import pathlib
import zipfile

from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.cli.bench import evaluate_predictions
from backend.core.types import PAUSE_GASP_DISCLAIMER
from tests.generate_fixtures import ensure_golden_fixture


def test_api_end_to_end(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.delenv("SNORE_DEBUG", raising=False)
    db_path = tmp_path / "test_snore.db"
    app = create_app(db_path=db_path)
    client = TestClient(app)

    # Health check
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["ffmpeg_available"] is True

    # Import golden WAV fixture -> encodes Opus & runs pipeline
    wav_path = ensure_golden_fixture()
    with wav_path.open("rb") as f:
        res = client.post(
            "/api/sessions/import",
            files={"file": ("golden_snore_scene.wav", f, "audio/wav")},
            data={
                "title": "Golden Test Night",
                "calibration_s": "12",
                "gate_snr_db": "8",
                "yamnet_threshold": "0.0",
            },
        )
    assert res.status_code == 200, res.text
    sess = res.json()
    sid = sess["id"]
    assert sess["source"] == "import"
    assert pathlib.Path(sess["opus_path"]).exists()
    assert len(sess["epochs"]) == 2
    assert client.get(f"/api/sessions/{sid}/debug").status_code == 404

    # HTTP 206 byte-range Opus streaming
    audio_resp = client.get(
        f"/api/sessions/{sid}/audio",
        headers={"Range": "bytes=0-1023"},
    )
    assert audio_resp.status_code == 206
    assert audio_resp.headers["accept-ranges"] == "bytes"
    assert audio_resp.headers["content-range"].startswith("bytes 0-1023/")
    assert len(audio_resp.content) == 1024

    # Labeling triggers score recalculation
    if sess["events"]:
        ev = sess["events"][0]
        lb = client.post(
            f"/api/sessions/{sid}/labels",
            json={
                "event_id": ev["id"],
                "start_ms": ev["start_ms"],
                "end_ms": ev["end_ms"],
                "tag": "false_positive_noise",
            },
        )
        assert lb.status_code == 200
        assert "session_summary" in lb.json()

    # Remedy Lab: factors + experiment
    f_resp = client.put(
        f"/api/sessions/{sid}/factors",
        json={"factors": {"nasal_strip": "yes"}},
    )
    assert f_resp.status_code == 200
    exp = client.post(
        "/api/experiments",
        json={"name": "Nasal strip trial", "factor_name": "nasal_strip", "target_nights": 5},
    )
    assert exp.status_code == 200
    assert exp.json()["trial_n"] == 1

    # Screenings: STOP-Bang & ESS
    sb = client.post(
        "/api/screenings",
        json={"kind": "stop_bang", "answers": {"snoring": True, "tired": True, "age": True}},
    )
    assert sb.status_code == 200
    assert sb.json()["total_score"] == 3
    assert sb.json()["risk_band"] == "Intermediate risk"

    ess = client.post(
        "/api/screenings",
        json={"kind": "ess", "answers": {"q1": 2, "q2": 2, "q3": 1, "q4": 1, "q5": 2, "q6": 0, "q7": 2, "q8": 1}},
    )
    assert ess.status_code == 200
    assert ess.json()["total_score"] == 11

    # Printable HTML Doctor Report
    html_resp = client.get(f"/api/sessions/{sid}/export/html")
    assert html_resp.status_code == 200
    assert "<svg" in html_resp.text
    assert PAUSE_GASP_DISCLAIMER in html_resp.text
    assert "STOP-Bang:" in html_resp.text

    # ZIP bundle with HTML, JSON, CSV
    zip_resp = client.get(f"/api/sessions/{sid}/export/zip")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        names = set(zf.namelist())
        assert "doctor_report.html" in names
        assert "session_summary.json" in names
        assert "events.csv" in names

    # Cleanup generated Opus artifact
    client.delete(f"/api/sessions/{sid}")


def test_debug_sidecar_endpoint(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.setenv("SNORE_DEBUG", "1")
    db_path = tmp_path / "test_debug.db"
    app = create_app(db_path=db_path)
    client = TestClient(app)

    wav_path = ensure_golden_fixture()
    with wav_path.open("rb") as f:
        res = client.post(
            "/api/sessions/import",
            files={"file": ("golden_snore_scene.wav", f, "audio/wav")},
            data={
                "title": "Debug Trace Test",
                "calibration_s": "12",
                "gate_snr_db": "8",
                "yamnet_threshold": "0.0",
            },
        )
    assert res.status_code == 200, res.text
    sid = res.json()["id"]
    opus_path = pathlib.Path(res.json()["opus_path"])
    sidecar = opus_path.with_name(f"{opus_path.name}.debug.json")
    assert sidecar.exists()

    dbg = client.get(f"/api/sessions/{sid}/debug")
    assert dbg.status_code == 200
    payload = dbg.json()
    assert payload["noise_floor_window_frames"] == 1200
    assert payload["noise_floor_ema_alpha"] == 0.2
    assert payload["gate_max_duration_ms"] == 3500
    assert payload["pause_max_silence_ms"] == 90_000
    assert len(payload["frames"]) >= 30

    client.delete(f"/api/sessions/{sid}")
    assert not sidecar.exists()


def test_phone_degrader_causal() -> None:
    import numpy as np
    from backend.cli.bench import PhoneDegrader

    deg = PhoneDegrader(noise_snr_db=3.0, seed=1)
    frame = (0.3 * np.sin(2.0 * np.pi * 200.0 * np.arange(1600) / 16000.0)).astype(np.float32)
    out = deg.process_frame(frame)
    assert out.shape == frame.shape
    assert out.dtype == np.float32
    assert np.all(np.abs(out) <= 1.0)


def test_bench_evaluate_predictions() -> None:
    metrics = evaluate_predictions(
        predicted=[(1000, 2000), (5000, 6000)],
        positives=[(1100, 1900), (9000, 10000)],
        negatives=[(5100, 5900)],
    )
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
