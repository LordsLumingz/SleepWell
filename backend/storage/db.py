"""SQLite storage layer (built-in sqlite3, zero ORM overhead).

Schema mirrors 1:1 to future Flutter `drift` tables in v0.2:
  1. sessions      - metadata, source (live/import), opus_path, hybrid metrics
  2. epochs        - 30-second timeline buckets (AASM standard)
  3. events        - detected snore & pause+gasp spans
  4. labels        - user ground-truth tags (drives recalculation & snore-bench)
  5. factors       - nightly remedy/lifestyle tags
     experiments   - structured N-night A/B trials comparing trial vs baseline
  6. screenings    - timestamped STOP-Bang and Epworth Sleepiness Scale (ESS)
"""

from __future__ import annotations

import json
import pathlib
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from backend.core.scoring import summarize_session
from backend.core.types import Epoch, PauseGaspEvent, SessionSummary, SnoreEvent


ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "snore.db"

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    started_at TEXT NOT NULL,
    title TEXT NOT NULL,
    source TEXT NOT NULL CHECK(source IN ('live', 'import')),
    opus_path TEXT NOT NULL,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    noise_floor_dbfs REAL NOT NULL DEFAULT -60.0,
    snore_time_ms INTEGER NOT NULL DEFAULT 0,
    snore_pct REAL NOT NULL DEFAULT 0.0,
    snore_event_count INTEGER NOT NULL DEFAULT 0,
    snore_index_per_hr REAL NOT NULL DEFAULT 0.0,
    median_snr_db REAL NOT NULL DEFAULT 0.0,
    peak_snr_db REAL NOT NULL DEFAULT 0.0,
    pause_gasp_count INTEGER NOT NULL DEFAULT 0,
    snore_score REAL NOT NULL DEFAULT 0.0,
    severity_bucket TEXT NOT NULL DEFAULT 'Quiet',
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS epochs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    epoch_index INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    avg_snr_db REAL NOT NULL,
    peak_snr_db REAL NOT NULL,
    snore_ratio REAL NOT NULL,
    severity_bucket TEXT NOT NULL,
    snore_count INTEGER NOT NULL DEFAULT 0,
    pause_gasp_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(session_id, epoch_index)
);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    model_conf REAL NOT NULL,
    snr_db REAL NOT NULL,
    peak_snr_db REAL NOT NULL DEFAULT 0.0,
    event_type TEXT NOT NULL CHECK(event_type IN ('snore', 'pause_gasp')),
    top_label TEXT NOT NULL DEFAULT '',
    meta_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_events_session_start ON events(session_id, start_ms);

CREATE TABLE IF NOT EXISTS labels (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    event_id TEXT REFERENCES events(id) ON DELETE SET NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    tag TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_labels_session ON labels(session_id);

CREATE TABLE IF NOT EXISTS factors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    factor_name TEXT NOT NULL,
    factor_value TEXT NOT NULL DEFAULT 'yes',
    UNIQUE(session_id, factor_name)
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    factor_name TEXT NOT NULL,
    target_nights INTEGER NOT NULL DEFAULT 5,
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'completed', 'paused')),
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS screenings (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('stop_bang', 'ess')),
    answers_json TEXT NOT NULL,
    total_score INTEGER NOT NULL,
    risk_band TEXT NOT NULL
);
"""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thin SQLite repository using Python's built-in sqlite3."""

    def __init__(self, db_path: pathlib.Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def create_session_with_results(
        self,
        *,
        title: str,
        source: str,
        opus_path: str,
        summary: SessionSummary,
        epochs: list[Epoch],
        snore_events: list[SnoreEvent],
        pause_gasp_events: list[PauseGaspEvent],
        started_at: str | None = None,
        session_id: str | None = None,
        notes: str = "",
    ) -> str:
        sid = session_id or uuid.uuid4().hex[:12]
        now = _utcnow()
        start = started_at or now
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, created_at, started_at, title, source, opus_path,
                    duration_ms, noise_floor_dbfs, snore_time_ms, snore_pct,
                    snore_event_count, snore_index_per_hr, median_snr_db,
                    peak_snr_db, pause_gasp_count, snore_score, severity_bucket, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    now,
                    start,
                    title,
                    source,
                    opus_path,
                    summary.duration_ms,
                    summary.noise_floor_dbfs,
                    summary.snore_time_ms,
                    summary.snore_pct,
                    summary.snore_event_count,
                    summary.snore_index_per_hr,
                    summary.median_snr_db,
                    summary.peak_snr_db,
                    summary.pause_gasp_count,
                    summary.snore_score,
                    summary.severity_bucket,
                    notes,
                ),
            )
            conn.executemany(
                """
                INSERT INTO epochs (
                    session_id, epoch_index, start_ms, end_ms, avg_snr_db,
                    peak_snr_db, snore_ratio, severity_bucket, snore_count, pause_gasp_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        sid,
                        e.epoch_index,
                        e.start_ms,
                        e.end_ms,
                        e.avg_snr_db,
                        e.peak_snr_db,
                        e.snore_ratio,
                        e.severity_bucket,
                        e.snore_count,
                        e.pause_gasp_count,
                    )
                    for e in epochs
                ],
            )
            event_rows: list[tuple[Any, ...]] = []
            for se in snore_events:
                event_rows.append(
                    (
                        uuid.uuid4().hex[:12],
                        sid,
                        se.start_ms,
                        se.end_ms,
                        se.model_conf,
                        se.snr_db,
                        se.peak_snr_db,
                        "snore",
                        se.top_label,
                        json.dumps(
                            {
                                "cough_score": se.cough_score,
                                "speech_score": se.speech_score,
                            }
                        ),
                    )
                )
            for pg in pause_gasp_events:
                event_rows.append(
                    (
                        uuid.uuid4().hex[:12],
                        sid,
                        pg.start_ms,
                        pg.end_ms,
                        1.0,
                        pg.recovery_snr_db,
                        pg.recovery_snr_db,
                        "pause_gasp",
                        "Pause+Gasp",
                        json.dumps(
                            {
                                "silence_ms": pg.silence_ms,
                                "prior_snore_count": pg.prior_snore_count,
                                "badge": pg.badge,
                            }
                        ),
                    )
                )
            conn.executemany(
                """
                INSERT INTO events (
                    id, session_id, start_ms, end_ms, model_conf, snr_db,
                    peak_snr_db, event_type, top_label, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                event_rows,
            )
        return sid

    def list_sessions(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC, created_at DESC"
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                facs = conn.execute(
                    "SELECT factor_name, factor_value FROM factors WHERE session_id = ?",
                    (d["id"],),
                ).fetchall()
                d["factors"] = {f["factor_name"]: f["factor_value"] for f in facs}
                out.append(d)
            return out

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            epochs = conn.execute(
                "SELECT * FROM epochs WHERE session_id = ? ORDER BY epoch_index",
                (session_id,),
            ).fetchall()
            events = conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY start_ms",
                (session_id,),
            ).fetchall()
            labels = conn.execute(
                "SELECT * FROM labels WHERE session_id = ? ORDER BY start_ms",
                (session_id,),
            ).fetchall()
            factors = conn.execute(
                "SELECT factor_name, factor_value FROM factors WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            data["epochs"] = [dict(e) for e in epochs]
            data["events"] = [
                {**dict(ev), "meta": json.loads(ev["meta_json"] or "{}")}
                for ev in events
            ]
            data["labels"] = [dict(lb) for lb in labels]
            data["factors"] = {f["factor_name"]: f["factor_value"] for f in factors}
            return data

    def delete_session(self, session_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def add_label(
        self,
        *,
        session_id: str,
        start_ms: int,
        end_ms: int,
        tag: str,
        event_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        lid = uuid.uuid4().hex[:12]
        now = _utcnow()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO labels (id, session_id, event_id, start_ms, end_ms, tag, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (lid, session_id, event_id, start_ms, end_ms, tag, note, now),
            )
        recalculated = self.recalculate_session_score(session_id)
        return {
            "id": lid,
            "session_id": session_id,
            "event_id": event_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "tag": tag,
            "note": note,
            "created_at": now,
            "session_summary": recalculated,
        }

    def delete_label(self, label_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT session_id FROM labels WHERE id = ?", (label_id,)
            ).fetchone()
            if row is None:
                return None
            sid = row["session_id"]
            conn.execute("DELETE FROM labels WHERE id = ?", (label_id,))
        return self.recalculate_session_score(sid)

    def recalculate_session_score(self, session_id: str) -> dict[str, Any] | None:
        """Exclude events labeled false_positive_* and update session summary."""
        with self.connect() as conn:
            sess = conn.execute(
                "SELECT duration_ms, noise_floor_dbfs FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if sess is None:
                return None
            events = conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY start_ms",
                (session_id,),
            ).fetchall()
            labels = conn.execute(
                "SELECT * FROM labels WHERE session_id = ?",
                (session_id,),
            ).fetchall()

            fp_event_ids = {
                lb["event_id"]
                for lb in labels
                if lb["event_id"] and str(lb["tag"]).startswith("false_positive")
            }
            active_snores = [
                SnoreEvent(
                    start_ms=ev["start_ms"],
                    end_ms=ev["end_ms"],
                    model_conf=ev["model_conf"],
                    snr_db=ev["snr_db"],
                    peak_snr_db=ev["peak_snr_db"],
                    event_type="snore",
                    top_label=ev["top_label"],
                )
                for ev in events
                if ev["event_type"] == "snore" and ev["id"] not in fp_event_ids
            ]
            active_pauses = [
                PauseGaspEvent(
                    start_ms=ev["start_ms"],
                    end_ms=ev["end_ms"],
                    silence_ms=max(0, ev["end_ms"] - ev["start_ms"]),
                    recovery_snr_db=ev["snr_db"],
                    prior_snore_count=0,
                )
                for ev in events
                if ev["event_type"] == "pause_gasp" and ev["id"] not in fp_event_ids
            ]
            summary = summarize_session(
                duration_ms=sess["duration_ms"],
                noise_floor_dbfs=sess["noise_floor_dbfs"],
                snore_events=active_snores,
                pause_gasp_events=active_pauses,
            )
            conn.execute(
                """
                UPDATE sessions SET
                    snore_time_ms = ?, snore_pct = ?, snore_event_count = ?,
                    snore_index_per_hr = ?, median_snr_db = ?, peak_snr_db = ?,
                    pause_gasp_count = ?, snore_score = ?, severity_bucket = ?
                WHERE id = ?
                """,
                (
                    summary.snore_time_ms,
                    summary.snore_pct,
                    summary.snore_event_count,
                    summary.snore_index_per_hr,
                    summary.median_snr_db,
                    summary.peak_snr_db,
                    summary.pause_gasp_count,
                    summary.snore_score,
                    summary.severity_bucket,
                    session_id,
                ),
            )
            return summary.to_dict()

    def set_session_factors(
        self, session_id: str, factors: dict[str, str]
    ) -> dict[str, str]:
        with self.connect() as conn:
            conn.execute("DELETE FROM factors WHERE session_id = ?", (session_id,))
            conn.executemany(
                "INSERT INTO factors (session_id, factor_name, factor_value) VALUES (?, ?, ?)",
                [(session_id, k.strip(), str(v).strip()) for k, v in factors.items() if k.strip()],
            )
        return factors

    def create_experiment(
        self,
        *,
        name: str,
        factor_name: str,
        target_nights: int = 5,
        notes: str = "",
    ) -> dict[str, Any]:
        eid = uuid.uuid4().hex[:12]
        now = _utcnow()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (id, name, factor_name, target_nights, status, notes, created_at)
                VALUES (?, ?, ?, ?, 'active', ?, ?)
                """,
                (eid, name, factor_name, target_nights, notes, now),
            )
        return self.list_experiments()[0]

    def list_experiments(self) -> list[dict[str, Any]]:
        """Return experiments with auto-computed trial vs baseline % delta & n."""
        with self.connect() as conn:
            exps = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC"
            ).fetchall()
            sessions = conn.execute("SELECT id, snore_score, snore_pct FROM sessions").fetchall()
            factor_rows = conn.execute("SELECT session_id, factor_name, factor_value FROM factors").fetchall()

        fac_by_session: dict[str, set[str]] = {}
        for fr in factor_rows:
            val = str(fr["factor_value"]).lower()
            if val not in {"no", "false", "0", ""}:
                fac_by_session.setdefault(fr["session_id"], set()).add(fr["factor_name"].lower())

        results: list[dict[str, Any]] = []
        for ex in exps:
            fname = ex["factor_name"].lower()
            trial = [s for s in sessions if fname in fac_by_session.get(s["id"], set())]
            baseline = [s for s in sessions if fname not in fac_by_session.get(s["id"], set())]
            trial_avg = (
                sum(s["snore_score"] for s in trial) / len(trial) if trial else None
            )
            base_avg = (
                sum(s["snore_score"] for s in baseline) / len(baseline) if baseline else None
            )
            delta_pct: float | None = None
            if trial_avg is not None and base_avg not in (None, 0.0):
                delta_pct = round(((trial_avg - base_avg) / base_avg) * 100.0, 1)
            results.append(
                {
                    **dict(ex),
                    "trial_n": len(trial),
                    "baseline_n": len(baseline),
                    "trial_avg_score": round(trial_avg, 1) if trial_avg is not None else None,
                    "baseline_avg_score": round(base_avg, 1) if base_avg is not None else None,
                    "delta_pct": delta_pct,
                }
            )
        return results

    def add_screening(
        self,
        *,
        kind: str,
        answers: dict[str, Any],
        total_score: int,
        risk_band: str,
    ) -> dict[str, Any]:
        scid = uuid.uuid4().hex[:12]
        now = _utcnow()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO screenings (id, created_at, kind, answers_json, total_score, risk_band)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (scid, now, kind, json.dumps(answers), int(total_score), risk_band),
            )
        return {
            "id": scid,
            "created_at": now,
            "kind": kind,
            "answers": answers,
            "total_score": int(total_score),
            "risk_band": risk_band,
        }

    def list_screenings(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM screenings ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "kind": r["kind"],
                "answers": json.loads(r["answers_json"]),
                "total_score": r["total_score"],
                "risk_band": r["risk_band"],
            }
            for r in rows
        ]
