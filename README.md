# Snore MVP (`v0.1.1`)

Open-source, 100% offline, local-first Snore Tracker + Remedy Lab + Physician Prep tool.

- **License:** AGPLv3 (`LICENSE`)
- **Privacy:** Zero cloud servers, zero telemetry. All audio, SQLite data, and exports stay local in `data/`.
- **Clean-room:** Built from scratch using open DSP and Apache-2.0 YAMNet.

## Architecture

```text
snore-mvp/
├── models/                      # Downloaded via scripts/fetch_models.py (gitignored)
├── backend/
│   ├── core/                    # Mobile-portable 16 kHz mono float32 streaming engine (no librosa)
│   │   ├── types.py             # Flat JSON-serializable dataclasses
│   │   ├── audio_stream.py      # 16 kHz PCM framing (live sounddevice + ffmpeg batch import)
│   │   ├── noise_floor.py       # Calibration + 2-min rolling 10th-percentile EMA floor (dBFS)
│   │   ├── dsp_gate.py          # Stage 1: 80–1500 Hz band energy + SNR + 200–3500 ms gate
│   │   ├── classifier.py        # Stage 2: YAMNet LiteRT/TFLite on gated 0.96s/0.975s windows
│   │   ├── pause_gasp.py        # Non-diagnostic 10–90 s silence + recovery burst heuristic
│   │   ├── scoring.py           # Hybrid scoring (30 s AASM epochs + 0–100+ Snore Score)
│   │   └── pipeline.py          # Unified streaming processor for live & batch
│   ├── storage/
│   │   ├── db.py                # SQLite schema (6 tables, built-in sqlite3)
│   │   └── opus_store.py        # ffmpeg/libopus 16–24 kbps encoding + byte-range streaming
│   ├── api/                     # FastAPI REST API + static frontend serving
│   ├── export/                  # Self-contained printable HTML/SVG Doctor Report + ZIP export
│   └── cli/bench.py             # snore-bench threshold sweep, phone sim & external scene eval
├── tests/                       # Golden-fixture parity tests (future Kotlin/Swift port)
└── frontend/                    # React + Vite + TypeScript + Tailwind dashboard
```

## Quick Start

```powershell
# 1. Fetch official AGPLv3 license & YAMNet model assets
python scripts/fetch_models.py

# 2. Install Python dependencies (using uv)
uv venv
uv pip install -e ".[dev]"

# 3. Run tests
uv run pytest

# 4. Build frontend & launch local dashboard
cd frontend
npm install
npm run build
cd ..
uv run snore-serve
```

## Medical Disclaimer

Pause+Gasp events are **non-diagnostic acoustic events — for clinician review.** This tool is not a medical device and does not diagnose sleep apnea or any medical condition.
